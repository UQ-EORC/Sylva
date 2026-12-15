// Sylva: LiDAR processing for forest ecology and remote sensing research.
// Copyright (C) 2026 Tim Devereux, The University of Queensland.
// Free software under the GNU General Public License v3.0 or later;
// see the LICENSE file. There is no warranty, to the extent permitted by law.
//! Skeleton extraction and QSM assembly.

use std::collections::HashMap;
use std::io::Write;
use std::path::Path;

use rayon::prelude::*;

use crate::cluster::{connected_components, dijkstra, directed_knn_graph_bridged, Graph};
use crate::error::{Error, Result};
use crate::transform::{add, dot, scale, sub};
use crate::Point;

#[derive(Debug, Clone, PartialEq)]
/// One cylinder of a QSM: a straight tube from `start` along `axis`,
/// linked to its parent by index.
pub struct Cylinder {
    /// Start point (m), in the point cloud's frame.
    pub start: Point,
    /// Unit direction from start to end.
    pub axis: Point,
    /// Length along the axis (m).
    pub length: f64,
    /// Radius (m).
    pub radius: f64,
    /// Index of the parent cylinder in the model; negative (-1) for a root.
    pub parent: i64,
    /// Branch order: 0 for the stem, 1 for branches off it, and so on.
    pub branch_order: u32,
    /// Id of the branch (chain of cylinders) this one belongs to.
    pub branch_id: u32,
    /// Points the radius measurement rests on (circle inliers for a circle fit); 0 when the radius came from the taper prior.
    pub n_points: usize,
}

impl Cylinder {
    /// The far end of the cylinder, `start + axis * length`.
    pub fn end(&self) -> Point {
        add(&self.start, &scale(&self.axis, self.length))
    }

    /// Volume `pi r^2 length` (m3).
    pub fn volume(&self) -> f64 {
        std::f64::consts::PI * self.radius * self.radius * self.length
    }
}

#[derive(Debug, Clone, Default, PartialEq)]
/// A quantitative structure model of one tree: its cylinders, each linked to
/// its parent, as built by [`build_qsm`] or read from a cylinder table.
pub struct Qsm {
    /// The cylinders, in the order `parent` indexes them.
    pub cylinders: Vec<Cylinder>,
}

impl Qsm {
    /// Every parent index names a cylinder of this model (negative: a root).
    /// Models built from outside data are checked, since the metrics follow
    /// parents without bounds checks.
    pub fn check(&self) -> Result<()> {
        let n = self.cylinders.len() as i64;
        match self.cylinders.iter().position(|c| c.parent >= n) {
            Some(i) => Err(Error::invalid(format!("cylinder {i} has parent {} but the model has {n} cylinders", self.cylinders[i].parent))),
            None => Ok(()),
        }
    }

    /// Number of cylinders.
    pub fn len(&self) -> usize {
        self.cylinders.len()
    }

    /// Whether the model has no cylinders.
    pub fn is_empty(&self) -> bool {
        self.cylinders.is_empty()
    }

    /// Sum of all cylinder volumes (m3).
    pub fn total_volume(&self) -> f64 {
        self.cylinders.iter().map(Cylinder::volume).sum()
    }

    /// Volume of the order-0 (stem) cylinders (m3).
    pub fn stem_volume(&self) -> f64 {
        self.cylinders.iter().filter(|c| c.branch_order == 0).map(Cylinder::volume).sum()
    }

    /// Volume of every cylinder of order 1 and above (m3): total minus stem.
    pub fn branch_volume(&self) -> f64 {
        self.total_volume() - self.stem_volume()
    }

    /// Sum of all cylinder lengths (m).
    pub fn total_length(&self) -> f64 {
        self.cylinders.iter().map(|c| c.length).sum()
    }

    /// Highest branch order of any cylinder; 0 for an empty model.
    pub fn max_branch_order(&self) -> u32 {
        self.cylinders.iter().map(|c| c.branch_order).max().unwrap_or(0)
    }

    /// DBH: diameter interpolated at 1.3 m above the base along the main
    /// stem (the order-0 chain from the lowest root), falling back to the
    /// nearest stem cylinder when 1.3 m is outside it.
    pub fn dbh(&self) -> f64 {
        if self.cylinders.is_empty() {
            return f64::NAN;
        }
        let base_z = self.cylinders.iter().filter(|c| c.parent < 0).map(|c| c.start[2]).fold(f64::INFINITY, f64::min);
        let target = base_z + 1.3;
        let stem: Vec<&Cylinder> = self.cylinders.iter().filter(|c| c.branch_order == 0).collect();
        // Cylinder spanning the target height.
        for c in &stem {
            let (z0, z1) = (c.start[2].min(c.end()[2]), c.start[2].max(c.end()[2]));
            if target >= z0 && target <= z1 {
                return 2.0 * c.radius;
            }
        }
        stem.iter()
            .min_by(|a, b| {
                let da = ((a.start[2] + a.end()[2]) / 2.0 - target).abs();
                let db = ((b.start[2] + b.end()[2]) / 2.0 - target).abs();
                da.partial_cmp(&db).unwrap()
            })
            .map(|c| 2.0 * c.radius)
            .unwrap_or(f64::NAN)
    }

    /// Triangle mesh of all cylinders (`sides` facets each, with end caps).
    /// Returns `(vertices, triangles as vertex indices, cylinder index per triangle)`.
    pub fn mesh(&self, sides: usize) -> (Vec<Point>, Vec<[u32; 3]>, Vec<u32>) {
        let sides = sides.max(3);
        let mut verts: Vec<Point> = Vec::with_capacity(self.cylinders.len() * (2 * sides + 2));
        let mut tris: Vec<[u32; 3]> = Vec::with_capacity(self.cylinders.len() * 4 * sides);
        let mut owner: Vec<u32> = Vec::with_capacity(self.cylinders.len() * 4 * sides);
        for (ci, c) in self.cylinders.iter().enumerate() {
            let axis = crate::transform::normalize(&c.axis);
            let helper = least_aligned(&axis);
            let u = crate::transform::normalize(&crate::transform::cross(&axis, &helper));
            let v = crate::transform::cross(&axis, &u);
            let base = verts.len() as u32;
            let end = c.end();
            for ring in [c.start, end] {
                for k in 0..sides {
                    let a = k as f64 / sides as f64 * std::f64::consts::TAU;
                    let (sa, ca) = a.sin_cos();
                    verts.push([
                        ring[0] + c.radius * (ca * u[0] + sa * v[0]),
                        ring[1] + c.radius * (ca * u[1] + sa * v[1]),
                        ring[2] + c.radius * (ca * u[2] + sa * v[2]),
                    ]);
                }
            }
            verts.push(c.start);
            verts.push(end);
            let (c0, c1) = (base + 2 * sides as u32, base + 2 * sides as u32 + 1);
            for k in 0..sides as u32 {
                let k1 = (k + 1) % sides as u32;
                let (a0, a1, b0, b1) = (base + k, base + k1, base + sides as u32 + k, base + sides as u32 + k1);
                tris.push([a0, a1, b0]);
                tris.push([a1, b1, b0]);
                tris.push([c0, a1, a0]);
                tris.push([c1, b0, b1]);
                owner.extend([ci as u32; 4]);
            }
        }
        (verts, tris, owner)
    }

    /// Triangle mesh with one continuous tube per branch instead of one closed
    /// tube per cylinder: consecutive cylinders of a branch share a ring, so
    /// there are no caps inside a branch and the surface runs unbroken from
    /// its base to its tip. The ring frame is carried along the branch, so the
    /// facets do not twist, and a shared ring has the radius of the cylinder
    /// that starts at it.
    ///
    /// Each branch is still its own closed surface, pushed into its parent
    /// rather than welded to it: the result is one watertight component per
    /// branch. Welding them into a single solid needs a boolean union, which
    /// this does not do.
    pub fn mesh_contiguous(&self, sides: usize) -> (Vec<Point>, Vec<[u32; 3]>, Vec<u32>) {
        let sides = sides.max(3);
        let n = self.cylinders.len();
        let mut children: Vec<Vec<usize>> = vec![Vec::new(); n];
        for (i, c) in self.cylinders.iter().enumerate() {
            if c.parent >= 0 && (c.parent as usize) < n {
                children[c.parent as usize].push(i);
            }
        }
        // The child that continues the same branch, if any.
        let next: Vec<Option<usize>> = (0..n)
            .map(|i| children[i].iter().copied().find(|&j| self.cylinders[j].branch_id == self.cylinders[i].branch_id))
            .collect();
        let mut head = vec![true; n];
        for (i, nx) in next.iter().enumerate() {
            if let Some(j) = nx {
                if self.cylinders[*j].branch_id == self.cylinders[i].branch_id {
                    head[*j] = false;
                }
            }
        }
        let mut verts: Vec<Point> = Vec::new();
        let mut tris: Vec<[u32; 3]> = Vec::new();
        let mut owner: Vec<u32> = Vec::new();
        let ring = |verts: &mut Vec<Point>, centre: Point, u: Point, v: Point, r: f64| -> u32 {
            let base = verts.len() as u32;
            for k in 0..sides {
                let a = k as f64 / sides as f64 * std::f64::consts::TAU;
                let (sa, ca) = a.sin_cos();
                verts.push([
                    centre[0] + r * (ca * u[0] + sa * v[0]),
                    centre[1] + r * (ca * u[1] + sa * v[1]),
                    centre[2] + r * (ca * u[2] + sa * v[2]),
                ]);
            }
            base
        };
        for start in 0..n {
            if !head[start] {
                continue;
            }
            let mut i = start;
            let mut axis = crate::transform::normalize(&self.cylinders[i].axis);
            let helper = least_aligned(&axis);
            let mut u = crate::transform::normalize(&crate::transform::cross(&axis, &helper));
            let mut v = crate::transform::cross(&axis, &u);
            let mut base = ring(&mut verts, self.cylinders[i].start, u, v, self.cylinders[i].radius);
            // Cap the base of the branch.
            let c0 = verts.len() as u32;
            verts.push(self.cylinders[i].start);
            for k in 0..sides as u32 {
                tris.push([c0, base + (k + 1) % sides as u32, base + k]);
                owner.push(i as u32);
            }
            loop {
                let c = &self.cylinders[i];
                let new_axis = crate::transform::normalize(&c.axis);
                // Carry the frame across the joint: project u onto the new normal plane.
                let dot = crate::transform::dot(&u, &new_axis);
                let mut nu = [u[0] - dot * new_axis[0], u[1] - dot * new_axis[1], u[2] - dot * new_axis[2]];
                if crate::transform::norm(&nu) < 1e-9 {
                    let helper = least_aligned(&new_axis);
                    nu = crate::transform::cross(&new_axis, &helper);
                }
                u = crate::transform::normalize(&nu);
                v = crate::transform::cross(&new_axis, &u);
                axis = new_axis;
                let follow = next[i];
                // A shared ring has the radius of the cylinder that starts at it.
                let r_end = match follow {
                    Some(j) => self.cylinders[j].radius,
                    None => c.radius,
                };
                let top = ring(&mut verts, c.end(), u, v, r_end);
                for k in 0..sides as u32 {
                    let k1 = (k + 1) % sides as u32;
                    tris.push([base + k, base + k1, top + k]);
                    tris.push([base + k1, top + k1, top + k]);
                    owner.extend([i as u32; 2]);
                }
                match follow {
                    Some(j) => {
                        base = top;
                        i = j;
                    }
                    None => {
                        // Cap the tip.
                        let c1 = verts.len() as u32;
                        verts.push(c.end());
                        for k in 0..sides as u32 {
                            tris.push([c1, top + k, top + (k + 1) % sides as u32]);
                            owner.push(i as u32);
                        }
                        break;
                    }
                }
            }
            let _ = axis;
        }
        (verts, tris, owner)
    }

    /// `(n, 12)` row-major array: start(3), axis(3), length, radius, parent, order, branch, n_points.
    pub fn to_rows(&self) -> Vec<[f64; 12]> {
        self.cylinders
            .iter()
            .map(|c| [
                c.start[0], c.start[1], c.start[2], c.axis[0], c.axis[1], c.axis[2], c.length, c.radius,
                c.parent as f64, c.branch_order as f64, c.branch_id as f64, c.n_points as f64,
            ])
            .collect()
    }

    /// Write the cylinder table as CSV with a header, one row per cylinder, values to 6 decimals.
    pub fn write_csv(&self, path: impl AsRef<Path>) -> Result<()> {
        let mut w = std::io::BufWriter::new(std::fs::File::create(path)?);
        writeln!(w, "sx,sy,sz,ax,ay,az,length,radius,parent,branch_order,branch_id,n_points")?;
        for r in self.to_rows() {
            let s: Vec<String> = r.iter().map(|v| format!("{v:.6}")).collect();
            writeln!(w, "{}", s.join(","))?;
        }
        Ok(())
    }

    /// Write in the raycloudtools `_trees.txt` format (one tree; segments are
    /// cylinder end points with `x,y,z,radius,parent_id`).
    pub fn write_treefile(&self, path: impl AsRef<Path>) -> Result<()> {
        let mut w = std::io::BufWriter::new(std::fs::File::create(path)?);
        writeln!(w, "# Tree file written by sylva: x,y,z,radius,parent_id,section_id")?;
        writeln!(w, "x,y,z,radius,parent_id,section_id")?;
        let mut line = Vec::new();
        // Root node: start of the first cylinder without a parent.
        let root = self.cylinders.iter().position(|c| c.parent < 0).unwrap_or(0);
        if let Some(r) = self.cylinders.get(root) {
            line.push(format!("{},{},{},{},-1,0", r.start[0], r.start[1], r.start[2], r.radius));
        }
        for (i, c) in self.cylinders.iter().enumerate() {
            let e = c.end();
            let parent = if c.parent < 0 { 0 } else { c.parent + 1 };
            line.push(format!("{},{},{},{},{},{}", e[0], e[1], e[2], c.radius, parent, i + 1));
        }
        writeln!(w, "{}", line.join(", "))?;
        Ok(())
    }
}

/// What the fit of one section measured.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Section {
    /// Radius (m).
    pub radius: f64,
    /// Points the radius rests on.
    pub points: usize,
    /// Arc of the circle its points cover (degrees).
    pub arc: f64,
    /// Root mean square distance of those points from the circle (m).
    pub scatter: f64,
    /// Median distance of all the section's points from the circle, times
    /// 1.4826 (m): the scatter when the points off the ring count too.
    pub spread: f64,
}

#[derive(Debug, Clone)]
/// Settings of [`build_qsm`] and [`skeletonize`].
pub struct QsmParams {
    /// Neighbours per point in the kNN graph the skeleton is built on.
    pub k: usize,
    /// Longest graph edge (m); raise it where occlusion leaves gaps along branches.
    pub max_edge: f64,
    /// Geodesic shell width (m); sets the cylinder length.
    pub bin_length: f64,
    /// Fewest circle inliers (or inlier weight) for a section fit to count as a measurement.
    pub min_points: usize,
    /// Circle RANSAC inlier distance (m); the refit band is at least this wide.
    pub ransac_threshold: f64,
    /// No cylinder may be wider than this (set from the measured DBH).
    pub max_radius: f64,
    /// A node wider than this times the node it hangs from takes that
    /// node's radius.
    pub taper_limit: f64,
    /// Circle fits with RMSE above this are rejected (node left unmeasured).
    pub max_rmse: f64,
    /// Smoothing passes over the skeleton's node positions: each moves a
    /// node half way to the mean of its neighbours.
    pub centre_passes: usize,
    /// Radius of a twig: what a tip is given, and the least any cylinder has (m).
    pub twig_radius: f64,
    /// A floor on the contiguous arc (degrees) a section's points must cover,
    /// on top of the test of the arc against the noise (`arc_factor`). 0
    /// leaves the arc to that test.
    pub min_arc_deg: f64,
    /// Fraction of a segment's points that must be circle inliers.
    pub min_inlier_fraction: f64,
    /// Unmeasured leaf segments with fewer points than this are pruned as foliage.
    pub prune_points: usize,
    /// Segments with fewer points are not fitted directly; their
    /// radius comes from the taper model. The count holds at every point
    /// spacing: the shells widen with the spacing, so a ring wide enough to
    /// be resolved still holds as many.
    pub fit_min_points: usize,
    /// Leafy branch tips shorter than this (subtree length, m) are not
    /// reconstructed (raycloudtools `crop_length`).
    pub crop_length: f64,
    /// Refit band around the RANSAC circle as a fraction of its radius.
    pub relative_tolerance: f64,
    /// A measured radius at breast height (DBH / 2). The stem's taper is
    /// tied to it when the stem has too few sections of its own, or always
    /// with `stem_radius_cap`; 0 for none.
    pub base_radius: f64,
    /// A section is set aside when its radius lies further than this many
    /// robust standard deviations from the taper of its own axis.
    pub outlier_sigma: f64,
    /// With a `base_radius` (a measured DBH), tie the stem's taper to it and
    /// set aside every main-stem circle wider than this many times it,
    /// however well fitted: foliage sheathing a bole (epicormic regrowth) fits wide,
    /// well-supported circles, while a stem is nowhere above breast height
    /// much wider than at it. 0 disables.
    pub stem_radius_cap: f64,
    /// Children's summed cross-section area may exceed the parent's by this
    /// factor at a fork (Leonardo's rule); the excess is taken from the
    /// unmeasured children. 0 disables.
    pub pipe_slack: f64,
    /// Scale the circle band and the shell length to the cloud's own point
    /// spacing. 0 leaves the given values alone.
    pub spacing_scale: f64,
    /// Radius from a power mean of the distances to the axis, after
    /// raycloudtools (Devereux et al. 2026): `r = (mean d^q)^(1/q)`. A low power is dominated by the
    /// near points, so foliage pulls the radius down rather than up, and
    /// nothing has to lie within a band for it to work. 0 uses the circle fit.
    pub radius_power: f64,
    /// Spacing (m) at or above which the power mean takes over from the circle
    /// fit, when `radius_power` is 0 and scaling is on. Circle fits are the
    /// better of the two while the points are fine enough to fit circles to,
    /// and the worse once they are not. 0 never switches.
    pub power_above_spacing: f64,
    /// Not used: a power-mean radius is now judged by `min_snr` and
    /// `noise_ratio`, like a circle. Kept so that existing calls still work.
    pub sensor_noise: f64,
    /// Unmeasured nodes below the lowest accepted stem fit may exceed it by
    /// at most this factor (butt swell).
    pub butt_swell: f64,
    /// Weighted fits only ([`super::weighted::build_qsm_weighted`]): points
    /// with a lower weight are dropped before the graph is built.
    pub min_weight: f64,
    /// Weighted fits only: a circle whose inliers have a lower mean weight
    /// is not a measurement (the section is left to the priors).
    pub min_mean_weight: f64,
    /// A section is a measurement when its radius is at least this many
    /// times the scatter of its points about their circle: below that the
    /// ring is not resolved from the noise. The scatter is the larger of the
    /// root mean square distance of the points within the band and the
    /// spread of all the section's points (`spread_about`), and for an arc
    /// under half the circle the factor is multiplied by `arc_factor`. 0
    /// disables.
    pub min_snr: f64,
    /// A branch section is a measurement when the scatter of its points is
    /// at most this many times the median scatter on the tree's own stem,
    /// which is the scan's noise as this tree shows it. Needs four stem
    /// sections. 0 disables.
    pub noise_ratio: f64,
    /// Find the centre of a section whose own circle was not accepted from
    /// its points with the radius held at the value the axis gives it, and
    /// run the stem straight below its lowest accepted section. `false`
    /// leaves those nodes at the mean of their points.
    pub place_axes: bool,
    /// An unmeasured radius is at most this many times the width of its
    /// section's points (`section_width`), where the section holds
    /// `fit_min_points`. At 1.5 a branch seen over 100 degrees or more is
    /// never cut. 0 disables.
    pub width_slack: f64,
    /// A section on an axis with fewer than four sections is set aside when
    /// its radius is more than this many times what the length of branch it
    /// carries gives it from the nearest section kept on the way to the
    /// root. 0 disables.
    pub pipe_excess: f64,
    /// After a first fit, measure each unmeasured section that is wide
    /// enough to be resolved from the points of the cloud that lie on the
    /// ring it should be on, and fit again (`ring_sections`). A node of the
    /// skeleton holds one connected piece of a shell, and on a thin or patchy
    /// cloud the ring of a stem comes apart into several.
    pub ring_sections: bool,
    /// Measure a section that is seen all round and is not a circle by the
    /// area inside its outline (`section_outline`): a fluted or lobed trunk
    /// has no circle, and one fitted to a flank of it is wider than the
    /// trunk. The equal-area radius of a polar outline follows Arbor's
    /// Fourier section fit and Wang et al. (2017); the outline here is read
    /// as sector medians.
    pub outline_sections: bool,
}

impl Default for QsmParams {
    fn default() -> Self {
        QsmParams { k: 15, max_edge: 1.0, bin_length: 0.125, min_points: 1, ransac_threshold: 0.02, max_radius: 1.0, taper_limit: 1.1, max_rmse: 0.03, centre_passes: 4, twig_radius: 0.002, min_arc_deg: 0.0, min_inlier_fraction: 0.05, prune_points: 5, fit_min_points: 30, crop_length: 0.0, relative_tolerance: 0.08, base_radius: 0.0, outlier_sigma: 3.0, stem_radius_cap: 0.0, pipe_slack: 1.2, spacing_scale: 1.5, radius_power: 0.0, power_above_spacing: 0.025, sensor_noise: 0.02, butt_swell: 1.1, min_weight: 0.0, min_mean_weight: 0.5, min_snr: 5.0, noise_ratio: 1.4, place_axes: true, width_slack: 1.5, pipe_excess: 3.0, ring_sections: true, outline_sections: true }
    }
}

#[derive(Debug, Clone)]
/// Graph skeleton of one tree from [`skeletonize`]: connected pieces of
/// geodesic shells as segments, their centres and the parent links.
pub struct Skeleton {
    /// Per-point segment id (-1 if disconnected from the base).
    pub segment_id: Vec<i64>,
    /// Per-point geodesic distance from the base.
    pub geodesic: Vec<f64>,
    /// Segment centroids.
    pub centres: Vec<Point>,
    /// `(child, parent)` links.
    pub edges: Vec<(usize, usize)>,
}

/// Connected components of `members` in the graph: the pieces of a shell.
fn subgraph_components(graph: &Graph, members: &[usize]) -> Vec<usize> {
    let pos: HashMap<usize, usize> = members.iter().enumerate().map(|(k, &i)| (i, k)).collect();
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); members.len()];
    for (k, &i) in members.iter().enumerate() {
        for (j, _) in graph.edges(i) {
            if let Some(&kj) = pos.get(&j) {
                adj[k].push(kj);
            }
        }
    }
    let mut label = vec![usize::MAX; members.len()];
    let mut count = 0;
    let mut stack = Vec::new();
    for s in 0..members.len() {
        if label[s] != usize::MAX {
            continue;
        }
        label[s] = count;
        stack.push(s);
        while let Some(i) = stack.pop() {
            for &j in &adj[i] {
                if label[j] == usize::MAX {
                    label[j] = count;
                    stack.push(j);
                }
            }
        }
        count += 1;
    }
    label
}

/// Graph-based skeleton of a single tree: level sets of geodesic distance
/// from the base, split into connected pieces (Verroust & Lazarus 2000;
/// Xu et al. 2007).
///
/// A cluster hangs from a cluster of a lower shell that its points' shortest
/// paths come through, the nearest of them when there are several.
pub fn skeletonize(xyz: &[Point], base_xy: Option<[f64; 2]>, p: &QsmParams) -> Result<Skeleton> {
    if xyz.is_empty() {
        return Err(Error::invalid("empty cloud"));
    }
    // The graph joins its pieces wherever two come within `max_edge` of each
    // other, so a crown cut off from its trunk by an occluded stretch is
    // still part of the tree. An edge costs its length.
    let graph = directed_knn_graph_bridged(xyz, p.k, p.max_edge, 1.0, None);
    // The root is the lowest zone of the tree's main graph component; a
    // stray clump of ground remnants nearest the stem position must not
    // become the base of a 30-cylinder "tree".
    let (_, comp) = connected_components(&graph);
    let main = largest_component(&comp);
    let zmin = xyz.iter().zip(&comp).filter(|(_, &c)| c == main).map(|(q, _)| q[2]).fold(f64::INFINITY, f64::min);
    let base_xy = base_xy.unwrap_or_else(|| {
        let i = (0..xyz.len()).filter(|&i| comp[i] == main).min_by(|&a, &b| xyz[a][2].partial_cmp(&xyz[b][2]).unwrap()).unwrap();
        [xyz[i][0], xyz[i][1]]
    });
    let base = (0..xyz.len())
        .filter(|&i| comp[i] == main && xyz[i][2] <= zmin + 0.5)
        .min_by(|&a, &b| {
            let da = (xyz[a][0] - base_xy[0]).hypot(xyz[a][1] - base_xy[1]);
            let db = (xyz[b][0] - base_xy[0]).hypot(xyz[b][1] - base_xy[1]);
            da.partial_cmp(&db).unwrap()
        })
        .unwrap();
    // Grow the shells from the whole base ring, not from one point: from a
    // single surface point the first half-circumference of geodesic shells
    // are skewed patches rather than cross-sections, which inflates the butt.
    let near = |i: usize| (xyz[i][0] - xyz[base][0]).hypot(xyz[i][1] - xyz[base][1]) <= 1.0;
    let z_low = (0..xyz.len()).filter(|&i| comp[i] == main && near(i)).map(|i| xyz[i][2]).fold(f64::INFINITY, f64::min);
    let sources: Vec<usize> = (0..xyz.len()).filter(|&i| comp[i] == main && near(i) && xyz[i][2] <= z_low + p.bin_length).collect();
    let (geod, _, pred) = dijkstra(&graph, &sources);
    let max_bin = geod.iter().filter(|d| d.is_finite()).map(|d| (d / p.bin_length).floor() as usize).max().unwrap_or(0);
    let mut bins: Vec<Vec<usize>> = vec![Vec::new(); max_bin + 1];
    for (i, d) in geod.iter().enumerate() {
        if d.is_finite() {
            bins[(d / p.bin_length).floor() as usize].push(i);
        }
    }
    let mut segment_id = vec![-1i64; xyz.len()];
    let mut next = 0i64;
    for members in &bins {
        if members.is_empty() {
            continue;
        }
        // The pieces of a shell are its connected components in the graph
        // (Verroust and Lazarus 2000).
        let comp = subgraph_components(&graph, members);
        let n = comp.iter().max().unwrap() + 1;
        for (k, &i) in members.iter().enumerate() {
            segment_id[i] = next + comp[k] as i64;
        }
        next += n as i64;
    }
    let n_seg = next as usize;
    let mut members: Vec<Vec<usize>> = vec![Vec::new(); n_seg];
    for (i, &s) in segment_id.iter().enumerate() {
        if s >= 0 {
            members[s as usize].push(i);
        }
    }
    // Node centre: the mean of the cluster. A stem seen from one side has
    // its mean off the axis; the section fits move the node onto the circle
    // later ([`fit_cylinders`]).
    let centres: Vec<Point> = members
        .par_iter()
        .map(|m| {
            let n = m.len().max(1) as f64;
            let mut c = [0.0; 3];
            for &i in m {
                for k in 0..3 {
                    c[k] += xyz[i][k] / n;
                }
            }
            c
        })
        .collect();
    // Parent links.
    let seg_bin: Vec<i64> = (0..n_seg)
        .map(|s| members[s].iter().map(|&i| (geod[i] / p.bin_length).floor() as i64).min().unwrap_or(0))
        .collect();
    let mut edges: Vec<(usize, usize)> = Vec::with_capacity(n_seg);
    if n_seg > 0 {
        // Each cluster hangs from a cluster of a lower shell that its
        // points' shortest paths come through, the nearest when there are
        // several: the paths give the connection, and the nearest centre
        // keeps the trunk on its core where paths fan out over a flared
        // base. A cluster with no such path (its predecessors were cleaned
        // away) hangs from the nearest centre of a lower shell. The lowest
        // cluster is the root.
        let root = (0..n_seg).min_by(|&a, &b| (seg_bin[a], centres[a][2]).partial_cmp(&(seg_bin[b], centres[b][2])).unwrap()).unwrap();
        let mut by_bin: Vec<usize> = (0..n_seg).collect();
        by_bin.sort_by_key(|&q| seg_bin[q]);
        for q in 0..n_seg {
            if q == root {
                continue;
            }
            let mut through: Vec<usize> = Vec::new();
            for &i in &members[q] {
                let pi = pred[i];
                if pi != usize::MAX && segment_id[pi] >= 0 {
                    let t = segment_id[pi] as usize;
                    if t != q && seg_bin[t] < seg_bin[q] {
                        through.push(t);
                    }
                }
            }
            through.sort_unstable();
            through.dedup();
            let dist = |t: usize| crate::transform::norm(&sub(&centres[t], &centres[q]));
            let nearest = |it: &mut dyn Iterator<Item = usize>| it.min_by(|&x, &y| dist(x).partial_cmp(&dist(y)).unwrap().then_with(|| x.cmp(&y)));
            let parent = nearest(&mut through.iter().copied())
                .or_else(|| nearest(&mut by_bin.iter().copied().take_while(|&t| seg_bin[t] < seg_bin[q])))
                .unwrap_or(root);
            edges.push((q, parent));
        }
    }
    Ok(Skeleton { segment_id, geodesic: geod, centres, edges })
}

/// Order / branch labels and root-to-tip chains: at every node the child with
/// the largest `key` continues its parent's axis, the rest start new axes.
///
fn assign_axes(n_seg: usize, topo: &[usize], roots: &[usize], children: &[Vec<usize>], key: &[(f64, f64)]) -> (Vec<u32>, Vec<u32>, Vec<Vec<usize>>, Vec<usize>) {
    let mut order = vec![0u32; n_seg];
    let mut branch = vec![0u32; n_seg];
    let mut next_branch = 1u32;
    let mut chains: Vec<Vec<usize>> = Vec::new();
    let mut chain_of = vec![usize::MAX; n_seg];
    for &root in roots {
        chains.push(vec![root]);
        chain_of[root] = chains.len() - 1;
    }
    for &s in topo {
        let mut kids = children[s].clone();
        kids.sort_by(|&a, &b| key[b].partial_cmp(&key[a]).unwrap_or(std::cmp::Ordering::Equal));
        for (i, c) in kids.into_iter().enumerate() {
            if i == 0 {
                order[c] = order[s];
                branch[c] = branch[s];
                let ch = chain_of[s];
                chains[ch].push(c);
                chain_of[c] = ch;
            } else {
                order[c] = order[s] + 1;
                branch[c] = next_branch;
                next_branch += 1;
                chains.push(vec![c]);
                chain_of[c] = chains.len() - 1;
            }
        }
    }
    (order, branch, chains, chain_of)
}

/// The taper of one axis: `ln r = ln_k + b ln x`, with `x` the length a node
/// carries, and the robust spread `sigma` of its sections about it (in `ln r`).
#[derive(Debug, Clone, Copy)]
struct Taper {
    ln_k: f64,
    b: f64,
    sigma: f64,
}

impl Taper {
    /// Fewest sections for an axis to fit its own exponent and to judge them by it.
    const ENOUGH: usize = 4;

    /// `ln r` at `ln x`.
    fn at(&self, ln_x: f64) -> f64 {
        self.ln_k + self.b * ln_x
    }

    /// The taper through the observations `(ln x, ln r)`: with at least
    /// [`Taper::ENOUGH`] of them the exponent is the median of the slopes
    /// between pairs (Theil 1950; Sen 1968), held between a quarter and
    /// two; with fewer it is 1, a radius in proportion to the length
    /// carried. The level is the median of what is left, and `sigma` 1.4826
    /// times the median absolute residual, never under `floor`. No
    /// observations give a twig.
    fn through(obs: &[(f64, f64)], floor: f64) -> Taper {
        let median = |v: &mut Vec<f64>| -> f64 {
            v.sort_by(|a, b| a.partial_cmp(b).unwrap());
            v[v.len() / 2]
        };
        if obs.is_empty() {
            return Taper { ln_k: (1e-3f64).ln(), b: 1.0, sigma: floor };
        }
        let mut b = 1.0;
        if obs.len() >= Taper::ENOUGH {
            // Every pair up to a few hundred observations, a stride of them beyond.
            let step = obs.len().div_ceil(300);
            let pick: Vec<(f64, f64)> = obs.iter().step_by(step).copied().collect();
            let mut slopes: Vec<f64> = Vec::with_capacity(pick.len() * (pick.len() - 1) / 2);
            for (i, a) in pick.iter().enumerate() {
                for c in &pick[i + 1..] {
                    if (c.0 - a.0).abs() > 1e-6 {
                        slopes.push((c.1 - a.1) / (c.0 - a.0));
                    }
                }
            }
            if !slopes.is_empty() {
                b = median(&mut slopes).clamp(0.25, 2.0);
            }
        }
        let ln_k = median(&mut obs.iter().map(|o| o.1 - b * o.0).collect());
        let sigma = (1.4826 * median(&mut obs.iter().map(|o| (o.1 - ln_k - b * o.0).abs()).collect())).max(floor);
        Taper { ln_k, b, sigma }
    }
}

/// Assemble a cylinder model from a skeleton.
///
/// 1. Segment centres are smoothed along parent-child chains
///    (`centre_passes` passes), and each node's axis is the skeleton direction
///    through it -- not a per-segment cylinder fit, which wobbles on short
///    sections of thick stems.
/// 2. The radius at each node is a RANSAC circle fitted to the segment's
///    points projected onto the plane perpendicular to that axis, accepted
///    only with enough inliers and a small residual; otherwise the node is
///    unmeasured. A circle must also stand clear of the noise: its radius at
///    least `min_snr` times the scatter of its points about it, counting the
///    points off the ring too (`spread_about`), and more than that for an
///    arc under half the circle, by as much as the radius of such an arc is
///    more sensitive to the noise (`arc_factor`); on a branch the scatter
///    is no more than `noise_ratio` times the scatter on the tree's stem.
///    Wood is a surface, so its points lie on their circle to within the
///    scan's noise; the points of foliage, or of several twigs taken as
///    one, are spread across theirs.
/// 3. Each axis gets a robust taper of its own; sections far off it are set
///    aside, and so is a section on an axis with too few to have a taper
///    when it is several times wider than the branch it carries allows
///    (`pipe_excess`). The rest are made non-increasing by weighted
///    isotonic regression. What is unmeasured takes a cross-section area in
///    proportion to the length of branch it carries, from the nearest
///    measured node towards the root (the pipe model), and no more than the
///    width of its own points leaves room for (`width_slack`,
///    `section_width`). A child branch may not be much wider than its
///    parent.
/// 4. Positions (`place_axes`): a node with an accepted circle sits on its
///    centre; any other node wide enough to be resolved is located from its
///    points with the radius held at the value its axis gave it
///    (`centre_at_radius`), or between the placed nodes of its axis; each
///    resolved node then moves onto a line fitted through the nodes within
///    two radii of it along the axis, and the stem runs straight below its
///    lowest accepted section.
/// 5. Cylinders join consecutive nodes; unsupported leaf segments (no
///    accepted radius, few points) are pruned as foliage.
/// 6. Sections in pieces (`ring_sections`): a node holds one connected piece
///    of a shell, and where the cloud is thin or patchy the ring of a stem
///    falls into several, none of them a section. Each node that is wide
///    enough to be resolved and was not measured now has a place and a
///    radius; the points of the cloud on that ring are fitted with a circle
///    by the tests of step 2, and where one is found and agrees with the
///    ring, steps 2 to 5 are run again with it as the node's section
///    (`ring_sections`).
pub fn fit_cylinders(xyz: &[Point], skel: &Skeleton, p: &QsmParams) -> Result<Qsm> {
    fit_cylinders_with(xyz, skel, p, None)
}

/// [`fit_cylinders`], with a wood weight per point when `weights` is given:
/// each section's radius then comes from the weighted circle fit of
/// [`super::weighted::section_fit`], and an unmeasured leaf segment is pruned
/// as foliage when its summed weight is below `prune_points`.
///
/// The length against which each axis's taper is fitted, a fork sharing its
/// area by length, follows raycloudtools (Lowe and Stepanas 2021; Devereux
/// et al. 2026; `raytrees.cpp`), marked where it occurs below.
pub(crate) fn fit_cylinders_with(xyz: &[Point], skel: &Skeleton, p: &QsmParams, weights: Option<&[f64]>) -> Result<Qsm> {
    let (model, state) = fit_pass(xyz, skel, p, weights, &HashMap::new())?;
    if !p.ring_sections {
        return Ok(model);
    }
    let found = ring_sections(xyz, &state, p, weights);
    if found.is_empty() {
        return Ok(model);
    }
    Ok(fit_pass(xyz, skel, p, weights, &found)?.0)
}

/// What a fit leaves at each node of the skeleton, for [`ring_sections`].
struct NodeState {
    centre: Point,
    axis: Point,
    radius: f64,
    measured: bool,
    branch: bool,
    alive: bool,
    /// On the stem below its lowest measured section.
    foot: bool,
}

/// The nodes after a fit and the scan's noise as the stem showed it.
struct PassState {
    nodes: Vec<NodeState>,
    noise: Option<f64>,
}

/// One fit of the cylinders to a skeleton ([`fit_cylinders`]); `extra` holds
/// sections found by [`ring_sections`] after an earlier fit, which count as
/// measured.
fn fit_pass(xyz: &[Point], skel: &Skeleton, p: &QsmParams, weights: Option<&[f64]>, extra: &HashMap<usize, (Section, Point)>) -> Result<(Qsm, PassState)> {
    let n_seg = skel.centres.len();
    if n_seg == 0 {
        return Ok((Qsm::default(), PassState { nodes: Vec::new(), noise: None }));
    }
    let parent_of: HashMap<usize, usize> = skel.edges.iter().cloned().collect();
    let mut children: Vec<Vec<usize>> = vec![Vec::new(); n_seg];
    for &(c, par) in &skel.edges {
        children[par].push(c);
    }
    let mut members: Vec<Vec<usize>> = vec![Vec::new(); n_seg];
    for (i, &s) in skel.segment_id.iter().enumerate() {
        if s >= 0 {
            members[s as usize].push(i);
        }
    }
    // Topological order (roots first).
    let roots: Vec<usize> = (0..n_seg).filter(|s| !parent_of.contains_key(s)).collect();
    let mut topo: Vec<usize> = Vec::with_capacity(n_seg);
    let mut stack = roots.clone();
    while let Some(s) = stack.pop() {
        topo.push(s);
        stack.extend(children[s].iter().copied());
    }

    // 1. Smooth the centres: each pass moves a node half way to the mean of
    // its neighbours in the skeleton (its parent and its children). Roots
    // and tips stay where they are, so no axis shortens.
    let pinned: Vec<bool> = (0..n_seg).map(|s| !parent_of.contains_key(&s) || children[s].is_empty()).collect();
    let smooth = |centre: &mut Vec<Point>| {
        for _ in 0..p.centre_passes {
            let prev = centre.clone();
            for s in 0..n_seg {
                if pinned[s] {
                    continue;
                }
                let mut acc = prev[parent_of[&s]];
                for &ch in &children[s] {
                    acc = add(&acc, &prev[ch]);
                }
                let mean = scale(&acc, 1.0 / (1 + children[s].len()) as f64);
                centre[s] = scale(&add(&prev[s], &mean), 0.5);
            }
        }
    };
    let mut centre: Vec<Point> = skel.centres.clone();
    smooth(&mut centre);
    // Axis: direction from parent centre to the mean of the children (or to self).
    let axes = |centre: &[Point]| -> Vec<Point> {
        (0..n_seg)
            .map(|s| {
                let from = parent_of.get(&s).map(|&par| centre[par]).unwrap_or(centre[s]);
                let to = if children[s].is_empty() {
                    centre[s]
                } else {
                    let mut cm = [0.0; 3];
                    for &c in &children[s] {
                        cm = add(&cm, &centre[c]);
                    }
                    scale(&cm, 1.0 / children[s].len() as f64)
                };
                let d = sub(&to, &from);
                if crate::transform::norm(&d) < 1e-9 {
                    [0.0, 0.0, 1.0]
                } else {
                    crate::transform::normalize(&d)
                }
            })
            .collect()
    };
    let axis = axes(&centre);

    // The longest way from each node to a tip.
    let longest = |centre: &[Point]| -> Vec<f64> {
        let mut sub_len = vec![0.0f64; n_seg];
        for &s in topo.iter().rev() {
            let mut best = 0.0f64;
            for &c in &children[s] {
                best = best.max(sub_len[c] + crate::transform::norm(&sub(&centre[c], &centre[s])));
            }
            sub_len[s] = best;
        }
        sub_len
    };
    // Axes: at each node the child whose subtree holds the most points
    // continues the axis (ties: the longest way to a tip); the others start
    // branches one order higher. Points measure scanned surface, so the
    // thicker and longer limb is the stem, and a long thin side branch is
    // not.
    let to_tip = longest(&centre);
    let mut sub_pts = vec![0.0f64; n_seg];
    for &s in topo.iter().rev() {
        sub_pts[s] += members[s].len() as f64;
        if let Some(&q) = parent_of.get(&s) {
            sub_pts[q] += sub_pts[s];
        }
    }
    let key_pts: Vec<(f64, f64)> = (0..n_seg).map(|s| (sub_pts[s], to_tip[s])).collect();
    let (order, branch, chains, chain_of) = assign_axes(n_seg, &topo, &roots, &children, &key_pts);

    // 2. Radius per node from a perpendicular circle fit.
    let circle_params = crate::trees::stems::StemParams {
        min_radius: p.twig_radius,
        max_radius: p.max_radius,
        ransac_iterations: 120,
        ransac_tolerance: p.ransac_threshold,
        ..Default::default()
    };
    type Fit = Option<Section>;
    let mut fitted: Vec<(Fit, Option<[f64; 2]>)> = (0..n_seg)
        .into_par_iter()
        .map(|s| -> (Fit, Option<[f64; 2]>) {
            if members[s].len() < p.fit_min_points {
                return (None, None);
            }
            let (u, v) = perp_basis(&axis[s]);
            let xy: Vec<[f64; 2]> = members[s]
                .iter()
                .map(|&i| {
                    let d = sub(&xyz[i], &centre[s]);
                    [dot(&d, &u), dot(&d, &v)]
                })
                .collect();
            if let Some(w) = weights {
                let ws: Vec<f64> = members[s].iter().map(|&i| w[i]).collect();
                return super::weighted::section_fit(&xy, &ws, s as u64 + 1, p, &circle_params);
            }
            if p.radius_power > 0.0 {
                return power_mean_radius(&xy, p);
            }
            match ring_section(&xy, s as u64 + 1, p, &circle_params) {
                Some((f, c)) => (Some(f), Some(c)),
                None => (None, None),
            }
        })
        .collect();
    let mut fits: Vec<Fit> = fitted.iter().map(|f| f.0).collect();
    // The scan's noise, as this tree shows it: the scatter of the points
    // about the circles of its stem. Wood is a surface, so the points of a
    // branch lie on its circle as tightly as the stem's lie on theirs; a
    // circle through foliage, or through several twigs at once, has points
    // spread across it and is not a measurement.
    let stem_noise: Option<f64> = {
        let mut stem: Vec<f64> = (0..n_seg).filter(|&s| order[s] == 0).filter_map(|s| fits[s].map(|f| f.scatter)).collect();
        stem.sort_by(|a, b| a.partial_cmp(b).unwrap());
        if stem.len() >= Taper::ENOUGH { Some(stem[stem.len() / 2]) } else { None }
    };
    if let (true, Some(noise)) = (p.noise_ratio > 0.0, stem_noise) {
        for s in 0..n_seg {
            if order[s] > 0 && matches!(fits[s], Some(f) if f.scatter > p.noise_ratio * noise) {
                fits[s] = None;
            }
        }
    }
    // Sections of the stem that are seen all round and are not circles are
    // measured by the area inside their outline (`section_outline`): a
    // fluted or lobed trunk has no circle, and a circle fitted to a flank
    // between two lobes is wider than the trunk. The outline is a
    // measurement where the points lie on it as tightly as wood's do: a
    // radius of `min_snr` scatters, and a scatter within `noise_ratio` of
    // the stem's, as a branch's circle must have. The circle stands where it
    // describes the outline. Flutes are a trunk's: on a branch a section
    // that is seen all round and is no circle is a fork or a cluster of
    // twigs. And a stem with too few circles to give the scan's noise has
    // no outlines either: one clump of foliage taken for a section would
    // widen all the stem below it.
    if let (true, Some(noise)) = (p.outline_sections, stem_noise) {
        let noise_cap = if p.noise_ratio > 0.0 { p.noise_ratio * noise } else { f64::INFINITY };
        let outlines: Vec<(usize, Section, [f64; 2])> = (0..n_seg)
            .into_par_iter()
            .filter(|&s| order[s] == 0 && members[s].len() >= p.fit_min_points)
            .filter_map(|s| {
                let (u, v) = perp_basis(&axis[s]);
                let seen: Vec<[f64; 2]> = members[s]
                    .iter()
                    .filter(|&&i| weights.is_none_or(|w| w[i] >= super::weighted::CONFIDENT))
                    .map(|&i| {
                        let d = sub(&xyz[i], &centre[s]);
                        [dot(&d, &u), dot(&d, &v)]
                    })
                    .collect();
                let o = section_outline(&seen)?;
                let stands = matches!(fitted[s], (Some(f), Some(c)) if fits[s].is_some() && o.is_circle(c, f.radius, p));
                (o.is_surface(p) && o.scatter <= noise_cap && !stands).then(|| (s, o.section(seen.len()), o.centre))
            })
            .collect();
        for (s, f, c) in outlines {
            fits[s] = Some(f);
            fitted[s] = (Some(f), Some(c));
        }
    }
    // Move each fitted node onto the centre of its circle (the mean of a
    // stem seen from one side lies off its axis), and smooth again.
    let mut ring: Vec<Option<Point>> = vec![None; n_seg];
    for s in 0..n_seg {
        if let (Some(f), Some(c)) = (fits[s], fitted[s].1) {
            if c[0].hypot(c[1]) <= f.radius {
                let (u, v) = perp_basis(&axis[s]);
                centre[s] = add(&centre[s], &add(&scale(&u, c[0]), &scale(&v, c[1])));
                ring[s] = Some(centre[s]);
            }
        }
    }
    // Sections measured from the points on their ring after a first fit
    // (`ring_sections`) count as measured.
    for (&q, &(f, c)) in extra {
        fits[q] = Some(f);
        centre[q] = c;
        ring[q] = Some(c);
    }
    smooth(&mut centre);

    // 3. Radii along the axes.
    //
    // Each axis gets a taper of its own, r = k x^b, fitted robustly to its
    // accepted sections, where x is the longest way from the node to a tip,
    // times the share of the cross-section that its length claimed at every
    // fork on the way from the root (a fork sharing its area by length, as
    // raycloudtools does: Lowe and Stepanas 2021; Devereux et al. 2026;
    // `raytrees.cpp`). A section whose radius lies far off the taper of its
    // own axis is set aside, and below its lowest section the stem takes the
    // taper. What is not measured takes its radius from the load it carries
    // (below).
    let sub_len = longest(&centre);
    // The length a node carries. A tip carries its own shell.
    let mut share = vec![1.0f64; n_seg];
    for &s in &topo {
        let kids = &children[s];
        let total = kids.iter().map(|&c| (sub_len[c] + p.bin_length).powi(2)).sum::<f64>().sqrt();
        for &c in kids {
            share[c] = share[s] * if kids.len() > 1 && total > 0.0 { (sub_len[c] + p.bin_length) / total } else { 1.0 };
        }
    }
    let carried: Vec<f64> = (0..n_seg).map(|s| (sub_len[s] + p.bin_length) * share[s]).collect();
    // With a trusted DBH, main-stem circles far wider than it are not the
    // stem (foliage around it).
    let capped = p.stem_radius_cap > 0.0 && p.base_radius > 0.0;
    if capped {
        for s in 0..n_seg {
            if order[s] == 0 && matches!(fits[s], Some(f) if f.radius > p.stem_radius_cap * p.base_radius) {
                fits[s] = None;
            }
        }
    }
    // Leaf segments without an accepted fit and with few points are foliage
    // and get no cylinder (step 5); they carry nothing either.
    let alive = {
        let mut alive = vec![true; n_seg];
        loop {
            let mut changed = false;
            for s in 0..n_seg {
                if !alive[s] || fits[s].is_some() || parent_of.get(&s).is_none() {
                    continue;
                }
                let few = match weights {
                    None => members[s].len() < p.prune_points,
                    Some(w) => members[s].iter().map(|&i| w[i]).sum::<f64>() < p.prune_points as f64,
                };
                if few && !children[s].iter().any(|&c| alive[c]) {
                    alive[s] = false;
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
        alive
    };
    // The load of a node: the length of branch it carries, its own cylinder
    // and every one beyond it (the growth length of SimpleForest, Hackenberg
    // and Bontemps 2023, which fits a power of it to a tree's radii). Where
    // nothing is measured the cross-section area is in proportion to it,
    // from the nearest measured node: the pipe model (Shinozaki et al. 1964)
    // with the foliage a branch feeds taken as spread evenly along the wood
    // beyond it. Areas then add up at every fork, as Leonardo's rule has
    // them, and a branch thins towards its tip as the square root of what
    // is left. On trees whose radii are known the radius of unmeasured wood
    // goes as the 0.44th to 0.52nd power of the load, and between the
    // measured sections of scanned trees as its square root, where a radius
    // in proportion to length gives side branches a fifth to a half of
    // theirs.
    let mut load = vec![0.0f64; n_seg];
    for &s in topo.iter().rev() {
        if alive[s] {
            load[s] += parent_of.get(&s).map_or(p.bin_length, |&q| crate::transform::norm(&sub(&centre[s], &centre[q])));
            if let Some(&q) = parent_of.get(&s) {
                load[q] += load[s];
            }
        }
    }
    for l in &mut load {
        *l = l.max(0.5 * p.bin_length);
    }
    let pipe = |from: usize, q: usize| (load[q] / load[from]).sqrt().min(1.0);
    // A section on an axis with too few sections to have a taper of its own
    // is judged by the pipe model: more than `pipe_excess` times the radius
    // that its load gives it from the nearest accepted section on the way
    // to the root, it is set aside. Foliage that sleeves a twig makes a ring
    // like a branch's, and nothing in the ring tells them apart; what the
    // twig carries does. Top down, so that a section is compared with one
    // that has itself been kept.
    if p.pipe_excess > 0.0 {
        let on_axis: Vec<usize> = chains.iter().map(|c| c.iter().filter(|&&q| fits[q].is_some()).count()).collect();
        let mut kept_above: Vec<Option<usize>> = vec![None; n_seg];
        for &s in &topo {
            let above = parent_of.get(&s).and_then(|&q| if fits[q].is_some() { Some(q) } else { kept_above[q] });
            kept_above[s] = above;
            if order[s] > 0 && on_axis[chain_of[s]] < Taper::ENOUGH {
                if let (Some(f), Some(a)) = (fits[s], above) {
                    if f.radius > p.pipe_excess * fits[a].map_or(f64::INFINITY, |g| g.radius) * pipe(a, s) {
                        fits[s] = None;
                    }
                }
            }
        }
    }
    // What the points of a section leave room for: `width_slack` times
    // their width (`section_width`). A branch is not wider than its points,
    // whatever it carries, unless less than about a quarter of the way round
    // it is seen. A section too thin on points to be fitted says nothing.
    let noise = stem_noise.unwrap_or(p.ransac_threshold);
    let room: Vec<f64> = if p.width_slack > 0.0 {
        (0..n_seg)
            .into_par_iter()
            .map(|s| {
                let m = &members[s];
                let held = match weights {
                    None => m.len() as f64,
                    Some(w) => m.iter().map(|&i| w[i]).sum::<f64>(),
                };
                if held < p.fit_min_points as f64 {
                    return f64::INFINITY;
                }
                let (u, v) = perp_basis(&axis[s]);
                let xy: Vec<[f64; 2]> = m
                    .iter()
                    .map(|&i| {
                        let d = sub(&xyz[i], &centre[s]);
                        [dot(&d, &u), dot(&d, &v)]
                    })
                    .collect();
                let ws: Option<Vec<f64>> = weights.map(|w| m.iter().map(|&i| w[i]).collect());
                p.width_slack * section_width(&xy, ws.as_deref(), noise)
            })
            .collect()
    } else {
        vec![f64::INFINITY; n_seg]
    };
    let mut radius: Vec<f64> = vec![f64::NAN; n_seg];
    let mut weight: Vec<f64> = vec![0.0; n_seg];
    // Segments whose own circle was set aside: their cylinders report no
    // points, so they do not count as measured.
    let mut set_aside: Vec<bool> = vec![false; n_seg];
    let mut tapers: Vec<Option<Taper>> = vec![None; chains.len()];
    let mut by_order: Vec<usize> = (0..chains.len()).collect();
    by_order.sort_by_key(|&c| order[chains[c][0]]);
    // The tree's own taper, for an axis that has neither sections nor a parent with any.
    let overall = Taper::through(&fits.iter().enumerate().filter_map(|(s, f)| f.map(|f| (carried[s].ln(), f.radius.ln()))).collect::<Vec<_>>(), p.relative_tolerance);
    for &ci in &by_order {
        let chain = &chains[ci];
        let stem = order[chain[0]] == 0;
        let obs: Vec<(usize, f64, f64)> = chain.iter().filter_map(|&q| fits[q].map(|f| (q, carried[q].ln(), f.radius.ln()))).collect();
        let pairs: Vec<(f64, f64)> = obs.iter().map(|o| (o.1, o.2)).collect();
        let mut taper = if pairs.is_empty() { None } else { Some(Taper::through(&pairs, p.relative_tolerance)) };
        // A measured DBH ties the stem's taper down where the stem has few
        // sections of its own, or always when it is trusted (`capped`).
        if stem && p.base_radius > 0.0 && (capped || pairs.len() < Taper::ENOUGH) {
            let z0 = centre[chain[0]][2];
            let q = *chain.iter().min_by(|&&a, &&b| (centre[a][2] - z0 - 1.3).abs().partial_cmp(&(centre[b][2] - z0 - 1.3).abs()).unwrap()).unwrap();
            let b = taper.map(|t| t.b).unwrap_or(1.0);
            taper = Some(Taper { ln_k: p.base_radius.ln() - b * carried[q].ln(), b, sigma: taper.map(|t| t.sigma).unwrap_or(p.relative_tolerance) });
        }
        // No section on this axis: the taper of the axis it hangs from.
        let taper = taper.or_else(|| parent_of.get(&chain[0]).and_then(|par| tapers[chain_of[*par]])).unwrap_or(overall);
        tapers[ci] = Some(taper);
        for &(q, x, y) in &obs {
            let Section { radius: r, points: n, arc, .. } = fits[q].unwrap();
            if pairs.len() >= Taper::ENOUGH && (y - taper.at(x)).abs() > p.outlier_sigma * taper.sigma {
                set_aside[q] = true;
            } else {
                radius[q] = r;
                weight[q] = n as f64 * (arc / 360.0).clamp(0.1, 1.0);
            }
        }
        // Between its accepted sections the axis is made non-increasing and
        // its gaps are interpolated; below the lowest it keeps that radius,
        // or on the stem the taper's, up to `butt_swell` times it. Beyond the
        // last section, and on an axis with none, the cross-section area is
        // in proportion to the load, from the last measured node or from the
        // node the axis hangs from, and no radius is more than the points of
        // its section leave room for.
        let model = |q: usize| taper.at(carried[q].ln()).exp().max(p.twig_radius);
        let along = |radius: &[f64], from: usize, q: usize| (radius[from] * pipe(from, q)).min(room[q]).max(p.twig_radius);
        match chain.iter().rposition(|&q| weight[q] > 0.0) {
            Some(k_last) => {
                let k_first = chain.iter().position(|&q| weight[q] > 0.0).unwrap();
                isotonic_fill(&chain[..=k_last], &mut radius, &weight, p.twig_radius);
                if stem {
                    let low = radius[chain[k_first]];
                    for &q in &chain[..k_first] {
                        radius[q] = model(q).clamp(low, low * p.butt_swell.max(1.0));
                    }
                }
                let last = chain[k_last];
                for k in k_last + 1..chain.len() {
                    radius[chain[k]] = along(&radius, last, chain[k]).min(radius[chain[k - 1]]);
                }
            }
            None => {
                let from = parent_of.get(&chain[0]).copied().filter(|&par| radius[par].is_finite());
                for (k, &q) in chain.iter().enumerate() {
                    let r = match from {
                        Some(par) => along(&radius, par, q),
                        None => model(q),
                    };
                    radius[q] = if k == 0 { r } else { r.min(radius[chain[k - 1]]) };
                }
            }
        }
    }
    // A child is never much wider than what it hangs from.
    for &s in &topo {
        if let Some(&par) = parent_of.get(&s) {
            if !(radius[s] <= p.taper_limit * radius[par]) {
                radius[s] = radius[par];
            }
        }
    }
    // Leonardo's rule at forks (as in raycloudtools, Devereux et al. 2026): the
    // children's cross-section area may not exceed the parent's by more
    // than `pipe_slack`. The excess is taken from the unmeasured children
    // that start an axis of their own; a measured child keeps its radius,
    // and so does the child that continues its parent's axis, whose radius
    // is that axis's own.
    if p.pipe_slack > 0.0 {
        for &s in &topo {
            let kids: Vec<usize> = children[s].iter().copied().filter(|&c| radius[c].is_finite()).collect();
            if kids.len() < 2 {
                continue;
            }
            let parent_area = radius[s] * radius[s];
            let total: f64 = kids.iter().map(|&c| radius[c] * radius[c]).sum();
            if total <= p.pipe_slack * parent_area {
                continue;
            }
            let kept = |c: usize| fits[c].is_some() || chain_of[c] == chain_of[s];
            let kept_area: f64 = kids.iter().filter(|&&c| kept(c)).map(|&c| radius[c] * radius[c]).sum();
            let side: Vec<usize> = kids.iter().copied().filter(|&c| !kept(c)).collect();
            let side_area: f64 = side.iter().map(|&c| radius[c] * radius[c]).sum();
            let budget = (p.pipe_slack * parent_area - kept_area).max(0.0);
            if side_area > budget && side_area > 0.0 {
                let f = (budget / side_area).sqrt();
                for &c in &side {
                    radius[c] = (radius[c] * f).max(p.twig_radius);
                }
            }
        }
    }
    for r in &mut radius {
        if !r.is_finite() {
            *r = p.twig_radius;
        }
        *r = r.clamp(p.twig_radius, p.max_radius);
    }
    // 3b. Positions.
    //
    // The mean of a node's points is not the centre of its section: of a
    // ring seen from one side it lies up to a radius towards the scanner.
    // A node keeps the centre of its own circle where that was accepted.
    // Any other node wide enough to be resolved has a radius by now, from
    // its axis, and a ring of known radius needs far less of an arc to be
    // located than one whose radius is also unknown: its centre is found
    // from the points with the radius held (`centre_at_radius`), and taken
    // when the arc of the points on that circle bulges clear of the band
    // they are counted in. A resolved node with neither lies on the line
    // between the nearest placed nodes of its axis, no further from the
    // mean of its points than its radius, which is as far as the centre of
    // a ring can be from the mean of points on it. Below its lowest accepted
    // section the stem is the line through the sections above, each node at
    // its own height: the shells there follow root flare and what is left
    // of the ground, not the stem.
    if p.place_axes {
        let noise = stem_noise.unwrap_or(p.ransac_threshold);
        let resolved = |s: usize| radius[s] >= p.min_snr * noise;
        let own: Vec<bool> = (0..n_seg).map(|s| ring[s].is_some() && !set_aside[s]).collect();
        let mut placed: Vec<Option<Point>> = (0..n_seg).map(|s| if own[s] { ring[s] } else { None }).collect();
        for s in 0..n_seg {
            if let Some(c) = placed[s] {
                centre[s] = c;
            }
        }
        // The stem below its lowest accepted section.
        let mut below = vec![false; n_seg];
        let mut feet: Vec<(usize, usize)> = Vec::new();
        for &root in &roots {
            let ci = chain_of[root];
            if let Some(k0) = chains[ci].iter().position(|&s| own[s]) {
                if k0 > 0 && resolved(chains[ci][k0]) {
                    for &s in &chains[ci][..k0] {
                        below[s] = true;
                    }
                    feet.push((ci, k0));
                }
            }
        }
        // Twice over: the plane a section is seen in is the one across its
        // axis, and the axes are only right once the nodes have been placed.
        // The second time the nodes with circles of their own are located
        // again as well, their radius held, in the plane across the axis as
        // it then runs: near the butt the first axes lean towards wherever
        // the skeleton started.
        let mut fixed: Vec<bool> = vec![false; n_seg];
        for pass in 0..2 {
            let axis = axes(&centre);
            let held: Vec<Option<Point>> = (0..n_seg)
                .into_par_iter()
                .map(|s| {
                    if (own[s] && pass == 0) || below[s] || !resolved(s) || members[s].len() < p.fit_min_points {
                        return None;
                    }
                    let (u, v) = perp_basis(&axis[s]);
                    let o = skel.centres[s];
                    let xy: Vec<[f64; 2]> = members[s]
                        .iter()
                        .map(|&i| {
                            let d = sub(&xyz[i], &o);
                            [dot(&d, &u), dot(&d, &v)]
                        })
                        .collect();
                    let r = radius[s];
                    let band = p.ransac_threshold.max(p.relative_tolerance * r);
                    let (c, arc) = centre_at_radius(&xy, r, band, s as u64 + 1)?;
                    let bulge = r * (1.0 - (arc.to_radians() / 2.0).cos());
                    if c[0].hypot(c[1]) > r || bulge < 2.0 * band {
                        return None;
                    }
                    Some(add(&o, &add(&scale(&u, c[0]), &scale(&v, c[1]))))
                })
                .collect();
            for s in 0..n_seg {
                if let Some(c) = held[s] {
                    placed[s] = Some(c);
                    centre[s] = c;
                }
            }

            fixed = placed.iter().map(|c| c.is_some()).collect();
            // Between placed nodes of an axis.
            for chain in &chains {
                let mut last: Option<(isize, Point)> = parent_of.get(&chain[0]).and_then(|&q| placed[q].map(|c| (-1, c)));
                for (k, &s) in chain.iter().enumerate() {
                    let Some(c) = placed[s] else { continue };
                    if let Some((k0, c0)) = last {
                        let gap = k as isize - k0;
                        for j in k0 + 1..k as isize {
                            let q = chain[j as usize];
                            if !resolved(q) || below[q] {
                                continue;
                            }
                            let t = (j - k0) as f64 / gap as f64;
                            let target = add(&scale(&c0, 1.0 - t), &scale(&c, t));
                            let d = sub(&target, &skel.centres[q]);
                            let far = crate::transform::norm(&d);
                            centre[q] = if far <= radius[q] { target } else { add(&skel.centres[q], &scale(&d, radius[q] / far)) };
                            fixed[q] = true;
                        }
                    }
                    last = Some((k as isize, c));
                }
            }
                // Along an axis: a local line through the located nodes within
            // `AXIS_SPAN` radii either way, and two nodes at the least. An axis
            // does not bend within its own width, and the centres of
            // neighbouring sections err independently.
            {
                let prev = centre.clone();
                let located = fixed.clone();
                for chain in &chains {
                    for (k, &s) in chain.iter().enumerate() {
                        if !resolved(s) || below[s] {
                            continue;
                        }
                        let h = (AXIS_SPAN * radius[s] / p.bin_length).max(2.0);
                        let lo = (k as f64 - h).ceil().max(0.0) as usize;
                        let hi = ((k as f64 + h).floor() as usize).min(chain.len() - 1);
                        let (mut sw, mut st, mut stt, mut n) = (0.0f64, 0.0f64, 0.0f64, 0usize);
                        let (mut sx, mut stx) = ([0.0f64; 3], [0.0f64; 3]);
                        for j in lo..=hi {
                            let q = chain[j];
                            if !located[q] || below[q] {
                                continue;
                            }
                            let t = j as f64 - k as f64;
                            let w = (1.0 - (t.abs() / (h + 1.0)).powi(3)).powi(3);
                            sw += w;
                            st += w * t;
                            stt += w * t * t;
                            for a in 0..3 {
                                sx[a] += w * prev[q][a];
                                stx[a] += w * t * prev[q][a];
                            }
                            n += 1;
                        }
                        if n < 3 {
                            continue;
                        }
                        let det = sw * stt - st * st;
                        let mut target = [0.0; 3];
                        for a in 0..3 {
                            target[a] = if det > 1e-9 * sw * sw { (stt * sx[a] - st * stx[a]) / det } else { sx[a] / sw };
                        }
                        if placed[s].is_none() {
                            let d = sub(&target, &skel.centres[s]);
                            let far = crate::transform::norm(&d);
                            if far > radius[s] {
                                target = add(&skel.centres[s], &scale(&d, radius[s] / far));
                            }
                        }
                        centre[s] = target;
                        fixed[s] = true;
                    }
                }
            }
            for &(ci, k0) in &feet {
                let chain = &chains[ci];
                let top = centre[chain[k0]];
                let reach = (4.0 * radius[chain[k0]]).max(1.0);
                let mut above: Vec<Point> = Vec::new();
                let mut run = 0.0;
                for k in k0..chain.len() {
                    if k > k0 {
                        run += crate::transform::norm(&sub(&centre[chain[k]], &centre[chain[k - 1]]));
                    }
                    if run > reach {
                        break;
                    }
                    if own[chain[k]] {
                        above.push(centre[chain[k]]);
                    }
                }
                let dir = line_through(&above).unwrap_or([0.0, 0.0, 1.0]);
                if dir[2] < 0.5 {
                    continue;
                }
                let mut t_last = 0.0f64;
                for k in (0..k0).rev() {
                    let s = chain[k];
                    let t = ((centre[s][2] - top[2]) / dir[2]).min(t_last);
                    centre[s] = add(&top, &scale(&dir, t));
                    fixed[s] = true;
                    t_last = t;
                }
            }
        }
        // What is left, the nodes too thin to be resolved, is smoothed as before.
        for _ in 0..p.centre_passes {
            let prev = centre.clone();
            for s in 0..n_seg {
                if pinned[s] || fixed[s] {
                    continue;
                }
                let mut acc = prev[parent_of[&s]];
                for &ch in &children[s] {
                    acc = add(&acc, &prev[ch]);
                }
                let mean = scale(&acc, 1.0 / (1 + children[s].len()) as f64);
                centre[s] = scale(&add(&prev[s], &mean), 0.5);
            }
        }
    }
    let axis = axes(&centre);
    // 4. Unsupported foliage is pruned: the leaf segments without an accepted
    // fit and with few points, found above.
    let mut alive = alive;

    // Crop leafy tips: remove segments whose remaining subtree (in bins) is
    // shorter than crop_length, unless they are on a root chain's start.
    if p.crop_length > 0.0 {
        let mut sub_len = vec![0.0f64; n_seg];
        for &s in topo.iter().rev() {
            let mut best = 0.0f64;
            for &c in &children[s] {
                if alive[c] {
                    best = best.max(sub_len[c] + crate::transform::norm(&sub(&centre[c], &centre[s])));
                }
            }
            sub_len[s] = best;
        }
        for &s in &topo {
            if alive[s] && parent_of.contains_key(&s) && sub_len[s] < p.crop_length && fits[s].is_none() {
                alive[s] = false;
            }
        }
    }

    // Cylinders from parent centre to own centre (roots: half a bin below).
    let mut cyls: Vec<Option<Cylinder>> = vec![None; n_seg];
    for &s in &topo {
        if !alive[s] {
            continue;
        }
        let start = match parent_of.get(&s) {
            Some(&par) => centre[par],
            // A root starts half a shell below its centre, on the line of
            // its own axis: the nodes that hang from it sideways (root
            // flare, the remains of the ground) do not turn the butt.
            None => {
                let along = chains[chain_of[s]].get(1).map(|&next| sub(&centre[next], &centre[s])).filter(|d| crate::transform::norm(d) > 1e-9);
                let dir = along.map(|d| crate::transform::normalize(&d)).unwrap_or(axis[s]);
                sub(&centre[s], &scale(&dir, p.bin_length * 0.5))
            }
        };
        let d = sub(&centre[s], &start);
        let length = crate::transform::norm(&d);
        if length < 1e-6 {
            continue;
        }
        cyls[s] = Some(Cylinder {
            start,
            axis: scale(&d, 1.0 / length),
            length,
            radius: radius[s],
            parent: parent_of.get(&s).map(|&q| q as i64).unwrap_or(-1),
            branch_order: order[s],
            branch_id: branch[s],
            n_points: if set_aside[s] { 0 } else { fits[s].map(|f| f.points).unwrap_or(0) },
        });
    }
    // Nearest live ancestor as parent, then compact.
    let keep: Vec<usize> = (0..n_seg).filter(|&s| cyls[s].is_some()).collect();
    let remap: HashMap<usize, i64> = keep.iter().enumerate().map(|(new, &old)| (old, new as i64)).collect();
    let cylinders = keep
        .iter()
        .map(|&s| {
            let mut c = cyls[s].clone().unwrap();
            let mut a = parent_of.get(&s).copied();
            while let Some(q) = a {
                if cyls[q].is_some() {
                    break;
                }
                a = parent_of.get(&q).copied();
            }
            c.parent = a.and_then(|q| remap.get(&q).copied()).unwrap_or(-1);
            c
        })
        .collect();
    // The foot of the stem: its nodes below the lowest measured section,
    // where it flares and the circles are those of root spurs and flanges.
    let mut foot = vec![false; n_seg];
    for chain in &chains {
        if order[chain[0]] == 0 {
            let first = chain.iter().position(|&q| fits[q].is_some() && !set_aside[q]).unwrap_or(chain.len());
            for &q in &chain[..first] {
                foot[q] = true;
            }
        }
    }
    let nodes = (0..n_seg)
        .map(|s| NodeState { centre: centre[s], axis: axis[s], radius: radius[s], measured: fits[s].is_some() && !set_aside[s], branch: order[s] > 0, alive: cyls[s].is_some(), foot: foot[s] })
        .collect();
    Ok((Qsm { cylinders }, PassState { nodes, noise: stem_noise }))
}

/// The outline of a section seen all round ([`section_outline`]).
struct Outline {
    /// Centroid of the area inside the outline, in the section's frame.
    centre: [f64; 2],
    /// Distance of the outline from the centre in each sector.
    radii: Vec<f64>,
    /// Radius of the circle whose area is that inside the outline.
    radius: f64,
    /// Scatter of the points about the outline (robust standard deviation).
    scatter: f64,
}

impl Outline {
    /// Wood is a surface: its points lie on the outline, each ray from the
    /// centre crossing it once. The points of foliage, of a fork or of two
    /// stems fill what they surround, and their scatter about any outline
    /// is a good part of its radius (`min_snr`, as for a circle).
    fn is_surface(&self, p: &QsmParams) -> bool {
        self.radius >= p.min_snr * self.scatter
    }

    /// Whether the circle of radius `r` about `c` describes the outline: at
    /// least half of it lies within the band the circle was fitted in.
    fn is_circle(&self, c: [f64; 2], r: f64, p: &QsmParams) -> bool {
        let band = p.ransac_threshold.max(p.relative_tolerance * r);
        let k = self.radii.len();
        let within = (0..k)
            .filter(|&i| {
                let a = std::f64::consts::TAU * (i as f64 + 0.5) / k as f64;
                let (x, y) = (self.centre[0] + self.radii[i] * a.cos() - c[0], self.centre[1] + self.radii[i] * a.sin() - c[1]);
                (x.hypot(y) - r).abs() <= band
            })
            .count();
        2 * within >= k
    }

    /// The outline as a measured section of `points` points.
    fn section(&self, points: usize) -> Section {
        Section { radius: self.radius, points, arc: 360.0, scatter: self.scatter, spread: self.scatter }
    }
}

/// Points per sector that an outline is read from, on average.
const OUTLINE_POINTS: usize = 6;

/// The fewest and the most sectors of an outline: 15 degrees, the widest gap
/// an arc is carried across, and 2 degrees.
const OUTLINE_SECTORS: (usize, usize) = (24, 180);

/// The outline of a section that is seen all round, from its points `xy` in
/// the section's plane.
///
/// A fluted or lobed trunk has no circle: a least-squares circle through all
/// of its section is close to its mean radius, but a robust fit takes a
/// flank between two lobes for an arc of a wider stem, or finds nothing.
/// Its area is what a cylinder model needs, and the points give it without
/// a model of the shape. About the centre the plane is cut into sectors
/// (2 degrees, wider where the points are few: six points to a sector, 15
/// degrees at most, so a section of fewer than 144 points has no outline);
/// the outline's distance in a sector is the median
/// distance of its points, and where a sector is empty, that of its
/// neighbours, interpolated. The area inside is `1/2 sum r^2 dtheta`, the
/// centre moves to its centroid, and the sectors are read again until it
/// rests. The section is seen all round when no run of empty sectors spans
/// more than the 15 degrees an arc is carried across; otherwise there is no
/// outline. The scatter is that of the points about the outline between
/// sector centres.
///
/// The outline is single-valued in direction, so it holds for sections
/// that are star-shaped about their centroid, as flutes and lobes are; a
/// notch too narrow to be seen into reads as filled.
///
/// The radius of the circle with the area inside a polar outline of the
/// section, about the outline's centroid, is what Arbor's Fourier section
/// fit returns for buttressed stems (J.-R. Roussel, r-lidar;
/// `src/fitting/fitting_fourier.cpp`), after the Fourier-series sections of
/// Wang et al. (2017); TreeQSM models the lower stem from boundary curves
/// of its sections (Raumonen et al. 2013). Those fit a series or a curve.
/// Here the outline is the median of each sector's points, with no model
/// of the shape, and it counts by the noise tests of the circles
/// (`Outline::is_surface`, `Outline::is_circle`).
fn section_outline(xy: &[[f64; 2]]) -> Option<Outline> {
    let n = xy.len();
    if n < OUTLINE_POINTS * OUTLINE_SECTORS.0 {
        return None;
    }
    let k = (n / OUTLINE_POINTS).min(OUTLINE_SECTORS.1);
    let width = std::f64::consts::TAU / k as f64;
    let mut centre = [xy.iter().map(|q| q[0]).sum::<f64>() / n as f64, xy.iter().map(|q| q[1]).sum::<f64>() / n as f64];
    let polar = |c: &[f64; 2]| -> Vec<(usize, f64, f64)> {
        xy.iter()
            .map(|q| {
                let (x, y) = (q[0] - c[0], q[1] - c[1]);
                let a = y.atan2(x).rem_euclid(std::f64::consts::TAU);
                (((a / width) as usize).min(k - 1), a, x.hypot(y))
            })
            .collect()
    };
    for pass in 0..8 {
        let pts = polar(&centre);
        let mut bins: Vec<Vec<f64>> = vec![Vec::new(); k];
        for &(b, _, rho) in &pts {
            bins[b].push(rho);
        }
        let mut radii: Vec<Option<f64>> = bins
            .iter_mut()
            .map(|b| {
                if b.is_empty() {
                    return None;
                }
                b.sort_by(|x, y| x.partial_cmp(y).unwrap());
                Some(b[b.len() / 2])
            })
            .collect();
        // Seen all round: no gap wider than an arc is carried across.
        let first = radii.iter().position(|r| r.is_some())?;
        let (mut run, mut longest) = (0usize, 0usize);
        for j in 1..=k {
            if radii[(first + j) % k].is_none() {
                run += 1;
                longest = longest.max(run);
            } else {
                run = 0;
            }
        }
        if longest as f64 * width.to_degrees() > crate::trees::stems::ARC_GAP {
            return None;
        }
        // Empty sectors take the outline between their neighbours.
        for j in 0..k {
            if radii[j].is_none() {
                let (mut lo, mut hi) = (1, 1);
                while radii[(j + k - lo) % k].is_none() {
                    lo += 1;
                }
                while radii[(j + hi) % k].is_none() {
                    hi += 1;
                }
                let (a, b) = (radii[(j + k - lo) % k].unwrap(), radii[(j + hi) % k].unwrap());
                radii[j] = Some(a + (b - a) * lo as f64 / (lo + hi) as f64);
            }
        }
        let radii: Vec<f64> = radii.into_iter().map(|r| r.unwrap()).collect();
        let area = 0.5 * radii.iter().map(|r| r * r).sum::<f64>() * width;
        if !(area > 0.0) {
            return None;
        }
        let radius = (area / std::f64::consts::PI).sqrt();
        let mut shift = [0.0, 0.0];
        for (j, r) in radii.iter().enumerate() {
            let a = width * (j as f64 + 0.5);
            shift[0] += r.powi(3) * a.cos();
            shift[1] += r.powi(3) * a.sin();
        }
        let shift = [shift[0] * width / (3.0 * area), shift[1] * width / (3.0 * area)];
        if shift[0].hypot(shift[1]) > 1e-3 * radius && pass < 7 {
            centre = [centre[0] + shift[0], centre[1] + shift[1]];
            continue;
        }
        // Scatter of the points about the outline, read between the
        // centres of the sectors.
        let mut res: Vec<f64> = pts
            .iter()
            .map(|&(_, a, rho)| {
                let t = a / width - 0.5;
                let j = t.floor();
                let (j0, f) = ((j as isize).rem_euclid(k as isize) as usize, t - j);
                (rho - (radii[j0] + (radii[(j0 + 1) % k] - radii[j0]) * f)).abs()
            })
            .collect();
        res.sort_by(|x, y| x.partial_cmp(y).unwrap());
        return Some(Outline { centre, radii, radius, scatter: 1.4826 * res[res.len() / 2] });
    }
    None
}

/// How far from its expected ring, in radii, a point may lie and still be
/// looked at for a section measured from the points on that ring.
const RING_WINDOW: f64 = 0.25;

/// Sections measured from the points on their ring.
///
/// A node of the skeleton holds one connected piece of a shell, and on a
/// thin or patchy cloud the ring of a stem comes apart into several: none of
/// the pieces is a section, and a stem that is seen all round goes
/// unmeasured in stripes. After a first fit every such node has a place and
/// a radius, from its neighbours, and with them the ring it should lie on.
/// The points of the cloud within the node's slab and within a quarter of
/// that radius of the ring are its section, whichever piece they fell in.
/// The circle through them is a measurement by the same tests as any other,
/// if it also agrees with the ring it was looked for on: its centre within
/// half a radius of the node, and its radius within the band a circle is
/// fitted in (`relative_tolerance`) or within the noise, since a section
/// that is made wider widens all the axis below it. With weights the circle
/// is the weighted one ([`super::weighted::section_fit`]). The foot of the
/// stem, below its lowest measured section, is left as it is: it flares, and
/// the rings to be found there are those of root spurs and flanges.
fn ring_sections(xyz: &[Point], state: &PassState, p: &QsmParams, weights: Option<&[f64]>) -> HashMap<usize, (Section, Point)> {
    let circle_params = crate::trees::stems::StemParams { min_radius: p.twig_radius, max_radius: p.max_radius, ransac_iterations: 120, ransac_tolerance: p.ransac_threshold, ..Default::default() };
    let noise = state.noise.unwrap_or(p.ransac_threshold);
    let noise_cap = match (p.noise_ratio > 0.0, state.noise) {
        (true, Some(n)) => p.noise_ratio * n,
        _ => f64::INFINITY,
    };
    let tree = crate::util::spatial::KdTree::new(xyz);
    let half = 0.5 * p.bin_length;
    // The circle through the points of a ring, also where the first fit took
    // the power mean of a section's points.
    let circles = QsmParams { radius_power: 0.0, ..p.clone() };
    state
        .nodes
        .par_iter()
        .enumerate()
        .filter_map(|(q, n)| {
            // Only what is wide enough to be resolved, and was not.
            if n.measured || n.foot || !n.alive || !(n.radius >= p.min_snr * noise) {
                return None;
            }
            let (c, r) = (n.centre, n.radius);
            let keep = (RING_WINDOW * r).max(p.ransac_threshold);
            let (u, v) = perp_basis(&n.axis);
            let (ids, xy): (Vec<usize>, Vec<[f64; 2]>) = tree
                .within(&c, (r + keep).hypot(half))
                .into_iter()
                .filter_map(|(i, _)| {
                    let d = sub(&xyz[i], &c);
                    if dot(&d, &n.axis).abs() > half {
                        return None;
                    }
                    let (x, y) = (dot(&d, &u), dot(&d, &v));
                    ((x.hypot(y) - r).abs() <= keep).then_some((i, [x, y]))
                })
                .unzip();
            if xy.len() < p.fit_min_points {
                return None;
            }
            let (f, off) = match weights {
                Some(w) => {
                    let ws: Vec<f64> = ids.iter().map(|&i| w[i]).collect();
                    match super::weighted::section_fit(&xy, &ws, q as u64 + 1, &circles, &circle_params) {
                        (Some(f), Some(off)) => (f, off),
                        _ => return None,
                    }
                }
                None => ring_section(&xy, q as u64 + 1, p, &circle_params)?,
            };
            // The ring is known to within the fitting band; the circle, to
            // within the noise.
            let agrees = off[0].hypot(off[1]) <= 0.5 * r && (f.radius - r).abs() <= (p.relative_tolerance * r).max(noise);
            (agrees && (!n.branch || f.scatter <= noise_cap)).then(|| (q, (f, add(&c, &add(&scale(&u, off[0]), &scale(&v, off[1]))))))
        })
        .collect()
}

/// The circle of a section and its centre in the section's frame, when it is
/// a measurement: a RANSAC circle refitted on the points within its band,
/// with enough of them, a small residual, and a radius clear of the noise
/// for the arc it covers (as in step 2 of [`fit_cylinders`]).
fn ring_section(xy: &[[f64; 2]], seed: u64, p: &QsmParams, circle_params: &crate::trees::stems::StemParams) -> Option<(Section, [f64; 2])> {
    let mut rng = crate::filters::Rng::new(seed);
    let (cx0, cy0, r0, _) = crate::trees::stems::ransac_circle(xy, circle_params, &mut rng)?;
    let band = p.ransac_threshold.max(p.relative_tolerance * r0);
    let inl: Vec<[f64; 2]> = xy.iter().filter(|q| ((q[0] - cx0).hypot(q[1] - cy0) - r0).abs() <= band).cloned().collect();
    let (cx, cy, r) = crate::trees::stems::fit_circle_refined(&inl).unwrap_or((cx0, cy0, r0));
    let inl: Vec<[f64; 2]> = xy.iter().filter(|q| ((q[0] - cx).hypot(q[1] - cy) - r).abs() <= band).cloned().collect();
    if inl.len() < p.min_points {
        return None;
    }
    let rmse = (inl.iter().map(|q| ((q[0] - cx).hypot(q[1] - cy) - r).powi(2)).sum::<f64>() / inl.len() as f64).sqrt();
    let arc = crate::trees::stems::angular_extent(&inl, cx, cy);
    let frac = inl.len() as f64 / xy.len() as f64;
    let spread = spread_about(xy, cx, cy, r);
    let ok = arc >= p.min_arc_deg && rmse <= p.max_rmse.max(band) && frac >= p.min_inlier_fraction && r >= p.min_snr * rmse.max(spread) * arc_factor(arc);
    ok.then_some((Section { radius: r, points: inl.len(), arc, scatter: rmse, spread }, [cx, cy]))
}

/// Half-length, in radii, of the stretch of an axis that a local line is
/// fitted through: an axis does not bend within its own width.
const AXIS_SPAN: f64 = 2.0;

/// The radius that the width of a section's points allows: `sqrt(2 (v - noise²))`
/// with `v` their largest variance across the axis, never under `noise`.
///
/// Points spread evenly on a ring of radius `r` have a variance of `r² / 2`
/// along any line through it, and on the half of a ring that one scan
/// position sees, the same along the line across the view. So the width is
/// the radius of a branch seen from one side or from all round, up to 10 %
/// more for an arc between the two, and less only for an arc under half the
/// circle: 0.77 of it for 120 degrees, 0.60 for 90. It takes no fit, and
/// holds at a radius of twice the noise, where no circle is resolved. Leaves
/// and twigs caught in the section only widen it, so it bounds the radius
/// from above and does not measure it. `w` weights the points.
pub(crate) fn section_width(xy: &[[f64; 2]], w: Option<&[f64]>, noise: f64) -> f64 {
    let wt = |i: usize| w.map_or(1.0, |w| w[i]);
    let n: f64 = (0..xy.len()).map(wt).sum();
    if !(n > 0.0) {
        return f64::INFINITY;
    }
    let (mut mx, mut my) = (0.0, 0.0);
    for (i, q) in xy.iter().enumerate() {
        mx += wt(i) * q[0];
        my += wt(i) * q[1];
    }
    let (mx, my) = (mx / n, my / n);
    let (mut sxx, mut sxy, mut syy) = (0.0, 0.0, 0.0);
    for (i, q) in xy.iter().enumerate() {
        let (dx, dy) = (q[0] - mx, q[1] - my);
        sxx += wt(i) * dx * dx;
        sxy += wt(i) * dx * dy;
        syy += wt(i) * dy * dy;
    }
    let (half_trace, det) = ((sxx + syy) / (2.0 * n), (sxx * syy - sxy * sxy) / (n * n));
    let widest = half_trace + (half_trace * half_trace - det).max(0.0).sqrt();
    (2.0 * (widest - noise * noise)).max(0.0).sqrt().max(noise)
}

/// The scatter of all of a section's points about a circle: 1.4826 times
/// the median of their distances from it, which is the standard deviation
/// for points that lie on the ring with normal noise and far more where
/// the ring holds less than half of them. The root mean square over the
/// points within the band cannot see the points outside it.
pub(crate) fn spread_about(xy: &[[f64; 2]], cx: f64, cy: f64, r: f64) -> f64 {
    if xy.is_empty() {
        return f64::INFINITY;
    }
    let mut off: Vec<f64> = xy.iter().map(|q| ((q[0] - cx).hypot(q[1] - cy) - r).abs()).collect();
    let mid = off.len() / 2;
    off.select_nth_unstable_by(mid, |a, b| a.partial_cmp(b).unwrap());
    1.4826 * off[mid]
}

/// How much further above the noise a radius has to stand when its points
/// cover an arc of `arc` degrees and not half the circle.
///
/// A circle through an arc is known by the arc's chord `c` and its rise `s`
/// above the chord: `r = c² / 8s + s / 2`. The chord is long and well
/// determined, the rise is where the noise acts, and an error `e` in it
/// moves the radius by `e c² / 8s²`, which for an arc of angle `a` is
/// `e (1 + cos(a/2)) / (2 (1 - cos(a/2)))`: half the error for a half
/// circle, 1.1 times it for 135 degrees, 2.9 times for 90, 7 times for 60.
/// The factor is that ratio relative to the half circle, and 1 for a longer
/// arc.
pub(crate) fn arc_factor(arc: f64) -> f64 {
    if arc >= 180.0 {
        return 1.0;
    }
    let c = (arc.to_radians() / 2.0).cos();
    (1.0 + c) / (1.0 - c).max(1e-9)
}

/// The centre of a circle of radius `r` through the points `xy`, and the arc
/// (degrees) its points cover: the centre with the most points within `band`
/// of the circle among those through two points drawn at random (a chord of a
/// circle of known radius leaves two centres), refined by least squares on
/// the points within the band with the radius held. With the radius known
/// the centre has two unknowns, not three, and the trade between a wide
/// circle far away and a narrow one close by, which makes a short arc useless
/// to a free circle, is gone.
fn centre_at_radius(xy: &[[f64; 2]], r: f64, band: f64, seed: u64) -> Option<([f64; 2], f64)> {
    let n = xy.len();
    if n < 3 || !(r > 0.0) {
        return None;
    }
    let mut rng = crate::filters::Rng::new(seed);
    let within = |c: &[f64; 2]| xy.iter().filter(|q| ((q[0] - c[0]).hypot(q[1] - c[1]) - r).abs() <= band).count();
    let mut best: Option<([f64; 2], usize)> = None;
    for _ in 0..200 {
        let (a, b) = (xy[rng.below(n)], xy[rng.below(n)]);
        let (dx, dy) = (b[0] - a[0], b[1] - a[1]);
        let d = dx.hypot(dy);
        if d <= band || d >= 2.0 * r {
            continue;
        }
        let h = (r * r - d * d / 4.0).sqrt();
        for side in [1.0, -1.0] {
            let c = [(a[0] + b[0]) / 2.0 - side * h * dy / d, (a[1] + b[1]) / 2.0 + side * h * dx / d];
            let k = within(&c);
            if best.map_or(true, |b| k > b.1) {
                best = Some((c, k));
            }
        }
    }
    let (mut c, _) = best?;
    for _ in 0..8 {
        let (mut a11, mut a12, mut a22, mut b1, mut b2, mut m) = (0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64, 0usize);
        for q in xy {
            let (ux, uy) = (q[0] - c[0], q[1] - c[1]);
            let d = ux.hypot(uy);
            if d < 1e-9 || (d - r).abs() > band {
                continue;
            }
            let (ux, uy) = (ux / d, uy / d);
            a11 += ux * ux;
            a12 += ux * uy;
            a22 += uy * uy;
            b1 += (d - r) * ux;
            b2 += (d - r) * uy;
            m += 1;
        }
        if m < 3 {
            return None;
        }
        let damp = 1e-3 * (a11 + a22);
        let (a11, a22) = (a11 + damp, a22 + damp);
        let det = a11 * a22 - a12 * a12;
        if det.abs() < 1e-12 {
            break;
        }
        let step = [(a22 * b1 - a12 * b2) / det, (a11 * b2 - a12 * b1) / det];
        c = [c[0] + step[0], c[1] + step[1]];
        if step[0].hypot(step[1]) < 1e-5 {
            break;
        }
    }
    let on: Vec<[f64; 2]> = xy.iter().filter(|q| ((q[0] - c[0]).hypot(q[1] - c[1]) - r).abs() <= band).cloned().collect();
    if on.len() < 3 {
        return None;
    }
    Some((c, crate::trees::stems::angular_extent(&on, c[0], c[1])))
}

/// Unit direction of the least-squares line through `pts`, pointing from
/// the first towards the last; `None` for fewer than two.
fn line_through(pts: &[Point]) -> Option<Point> {
    if pts.len() < 2 {
        return None;
    }
    let n = pts.len() as f64;
    let mut mean = [0.0; 3];
    for q in pts {
        mean = add(&mean, &scale(q, 1.0 / n));
    }
    let mut cov = nalgebra::Matrix3::<f64>::zeros();
    for q in pts {
        let d = sub(q, &mean);
        let v = nalgebra::Vector3::new(d[0], d[1], d[2]);
        cov += v * v.transpose();
    }
    let eig = cov.symmetric_eigen();
    let k = (0..3).max_by(|&a, &b| eig.eigenvalues[a].partial_cmp(&eig.eigenvalues[b]).unwrap())?;
    let v = eig.eigenvectors.column(k);
    let dir = [v[0], v[1], v[2]];
    let along = sub(&pts[pts.len() - 1], &pts[0]);
    let dir = if dot(&dir, &along) < 0.0 { scale(&dir, -1.0) } else { dir };
    if crate::transform::norm(&dir) < 1e-9 { None } else { Some(crate::transform::normalize(&dir)) }
}

/// Label of the component with the most members.
pub(crate) fn largest_component(comp: &[usize]) -> usize {
    let mut size: Vec<usize> = Vec::new();
    for &c in comp {
        if c >= size.len() {
            size.resize(c + 1, 0);
        }
        size[c] += 1;
    }
    (0..size.len()).max_by_key(|&c| size[c]).unwrap_or(0)
}

fn perp_basis(axis: &Point) -> (Point, Point) {
    let helper = least_aligned(&axis);
    let u = crate::transform::normalize(&crate::transform::cross(axis, &helper));
    let v = crate::transform::cross(axis, &u);
    (u, v)
}

/// The coordinate axis furthest from `axis`, to build a frame around it.
pub(crate) fn least_aligned(axis: &Point) -> Point {
    let a = [axis[0].abs(), axis[1].abs(), axis[2].abs()];
    let k = if a[0] <= a[1] && a[0] <= a[2] { 0 } else if a[1] <= a[2] { 1 } else { 2 };
    let mut e = [0.0; 3];
    e[k] = 1.0;
    e
}

/// Non-increasing weighted isotonic regression along `chain` (base first);
/// NaN radii are interpolated between measured neighbours and the tip end
/// falls to `twig_radius` when nothing is measured beyond it.
fn isotonic_fill(chain: &[usize], radius: &mut [f64], weight: &[f64], twig_radius: f64) {
    let measured: Vec<(usize, f64, f64)> = chain
        .iter()
        .enumerate()
        .filter(|(_, &s)| radius[s].is_finite() && weight[s] > 0.0)
        .map(|(k, &s)| (k, radius[s], weight[s]))
        .collect();
    if measured.is_empty() {
        return; // filled from the parent later by the taper pass
    }
    // Pool-adjacent-violators for a non-increasing sequence.
    let mut blocks: Vec<(f64, f64, usize, usize)> = Vec::new(); // (weighted mean, weight, k_start, k_end)
    for &(k, r, w) in &measured {
        blocks.push((r, w, k, k));
        while blocks.len() >= 2 {
            let n = blocks.len();
            let (r1, w1, k1, _) = blocks[n - 2];
            let (r2, w2, _, k2b) = blocks[n - 1];
            if r2 <= r1 {
                break;
            }
            let w = w1 + w2;
            let r = (r1 * w1 + r2 * w2) / w;
            blocks.truncate(n - 2);
            blocks.push((r, w, k1, k2b));
        }
    }
    let mut fitted = vec![f64::NAN; chain.len()];
    for (r, _, ka, kb) in &blocks {
        for k in *ka..=*kb {
            if weight[chain[k]] > 0.0 {
                fitted[k] = *r;
            }
        }
    }
    // Interpolate gaps; extrapolate flat at the base, towards apex at the tip.
    let first = fitted.iter().position(|v| v.is_finite()).unwrap();
    let last = fitted.iter().rposition(|v| v.is_finite()).unwrap();
    for k in 0..first {
        fitted[k] = fitted[first];
    }
    let mut k = first;
    while k < last {
        let mut j = k + 1;
        while !fitted[j].is_finite() {
            j += 1;
        }
        for m in k + 1..j {
            let t = (m - k) as f64 / (j - k) as f64;
            fitted[m] = fitted[k] * (1.0 - t) + fitted[j] * t;
        }
        k = j;
    }
    let tail = chain.len() - 1 - last;
    for (i, k) in (last + 1..chain.len()).enumerate() {
        let t = (i + 1) as f64 / (tail + 1) as f64;
        fitted[k] = fitted[last] * (1.0 - t) + twig_radius * t;
    }
    for (k, &s) in chain.iter().enumerate() {
        radius[s] = fitted[k];
    }
}

/// Radius of a cross-section from a power mean of the distances to its axis,
/// after raycloudtools (`raytrees.cpp`, `power = 0.25`; Devereux et al. 2026).
///
/// `r = (mean d^q)^(1/q)` with `q` well below 1 is dominated by the nearest
/// points, so a shell that caught foliage or a neighbour reads slightly small
/// rather than wildly large: the opposite failure to a circle fit, which is
/// dragged outward by the same points and, on a sparse shell, is free to pick
/// any wide circle at all. Nothing has to lie within a band, so it degrades
/// gently as the cloud thins.
///
/// The distances are taken from the centre of the least-squares circle
/// through the points (Kåsa 1976, refined), as raycloudtools moves a section
/// onto an algebraic circle's centre before its mean, and the section is a
/// measurement
/// only when that circle passes the test of a circle fit: its radius at
/// least `min_snr` times the scatter of the points about it, the points off
/// the ring counted and a short arc asked for more. Without such a circle
/// there is no centre to measure from, and the section is left unmeasured.
pub(super) fn power_mean_radius(xy: &[[f64; 2]], p: &QsmParams) -> (Option<Section>, Option<[f64; 2]>) {
    if xy.len() < 3 {
        return (None, None);
    }
    // The power mean of the distances from `c`, without the far tail: a
    // shell that caught a branch or a leaf cluster has points far off the
    // axis, and even a low power mean is moved by enough of them
    // (raycloudtools drops distant points too, by a rule of its own).
    let about = |c: [f64; 2]| -> Option<(f64, Vec<[f64; 2]>)> {
        let all: Vec<f64> = xy.iter().map(|q| (q[0] - c[0]).hypot(q[1] - c[1])).collect();
        let mut sorted = all.clone();
        sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let med = sorted[sorted.len() / 2];
        let kept: Vec<[f64; 2]> = xy.iter().zip(&all).filter(|(_, &x)| med <= 0.0 || x <= 2.0 * med).map(|(q, _)| *q).collect();
        if kept.len() < 3 {
            return None;
        }
        let q = p.radius_power;
        let mean = kept.iter().map(|k| (k[0] - c[0]).hypot(k[1] - c[1]).max(1e-6).powf(q)).sum::<f64>() / kept.len() as f64;
        let r = mean.powf(1.0 / q);
        if r.is_finite() && r >= p.twig_radius && r <= p.max_radius { Some((r, kept)) } else { None }
    };
    // `xy` is in the section's own frame, the mean of its points at the
    // origin. Seen from one side that mean lies on the surface, not on the
    // axis: the centre is that of the least-squares circle through the
    // points (Kåsa 1976, refined) where the circle is itself a measurement,
    // by the same test of radius against noise and arc as a circle fit.
    let Some((_, near)) = about([0.0, 0.0]) else { return (None, None) };
    if let Some((cx, cy, rc)) = crate::trees::stems::fit_circle_refined(&near) {
        let scatter = (near.iter().map(|q| ((q[0] - cx).hypot(q[1] - cy) - rc).powi(2)).sum::<f64>() / near.len() as f64).sqrt();
        let spread = spread_about(xy, cx, cy, rc);
        let arc = crate::trees::stems::angular_extent(&near, cx, cy);
        if rc <= p.max_radius && cx.hypot(cy) <= rc && arc >= p.min_arc_deg && rc >= p.min_snr * scatter.max(spread) * arc_factor(arc) {
            if let Some((r, kept)) = about([cx, cy]) {
                return (Some(Section { radius: r, points: kept.len(), arc, scatter, spread }), Some([cx, cy]));
            }
        }
    }
    (None, None)
}

/// The parameters that are tied to how far apart the points are, rescaled to
/// this cloud.
///
/// A circle band of 2 cm and shells of 12.5 cm suit a centimetre cloud. Thin it
/// to 5 cm and no point lies within the band of an honest circle, so the fit
/// falls to whatever wide circle catches strays, and the shells hold fewer
/// points than `fit_min_points`, so most sections are never measured at all.
/// Both failures are silent and both inflate. Here the band and the shell
/// length are set from the cloud's own median spacing, neither ever tighter
/// than asked for. The count is left alone: a shell four spacings long holds
/// `fit_min_points` on any ring wide enough to be resolved, and a section
/// with fewer shows no surface.
pub fn scaled_to_spacing(xyz: &[Point], p: &QsmParams) -> QsmParams {
    let mut out = p.clone();
    if p.spacing_scale <= 0.0 || xyz.len() < 100 {
        return out;
    }
    let spacing = crate::leaves::median_spacing(xyz);
    if !(spacing > 0.0) {
        return out;
    }
    out.ransac_threshold = p.ransac_threshold.max(p.spacing_scale * spacing);
    out.max_rmse = p.max_rmse.max(out.ransac_threshold);
    // A shell must be a few points deep, and its circumference a few points
    // round, before a radius means anything.
    out.bin_length = p.bin_length.max(4.0 * spacing);
    // Past a few centimetres a circle has too little to bite on, and the
    // robust mean is both less biased and far less prone to a runaway.
    if out.radius_power <= 0.0 && p.power_above_spacing > 0.0 && spacing >= p.power_above_spacing {
        out.radius_power = 0.25;
    }
    out
}

/// [`skeletonize`] then [`fit_cylinders`].
pub fn build_qsm(xyz: &[Point], base_xy: Option<[f64; 2]>, p: &QsmParams) -> Result<Qsm> {
    let task = crate::util::progress::start("building a QSM", 2);
    let p = &scaled_to_spacing(xyz, p);
    let skel = skeletonize(xyz, base_xy, p)?;
    task.inc(1); // skeleton
    let qsm = fit_cylinders(xyz, &skel, p);
    task.inc(1); // cylinders
    qsm
}

#[allow(dead_code)]
fn _unused(g: &Graph) -> usize {
    connected_components(g).0
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::util::nprandom::Generator;

    /// Points of a vertical stem of radius 0.1 m, 6 m tall, with 4 mm noise.
    fn stem(rng: &mut Generator, n: usize) -> Vec<Point> {
        (0..n)
            .map(|_| {
                let t = rng.random() * std::f64::consts::TAU;
                let r = 0.1 + 0.008 * (rng.random() - 0.5);
                [r * t.cos(), r * t.sin(), rng.random() * 6.0]
            })
            .collect()
    }

    /// Points filling a horizontal tube of radius 0.08 m from the stem at
    /// 3 m out to x = 1.6 m: foliage, which has no surface.
    fn clump(rng: &mut Generator, n: usize) -> Vec<Point> {
        (0..n)
            .map(|_| {
                let t = rng.random() * std::f64::consts::TAU;
                let r = 0.08 * rng.random().sqrt();
                [0.1 + 1.5 * rng.random(), r * t.cos(), 3.0 + r * t.sin()]
            })
            .collect()
    }

    /// Points on the part of a vertical tube of radius `r` about the z axis
    /// that faces +x within `half_arc` degrees, `height` tall, 4 mm of noise.
    fn seen_from_one_side(rng: &mut Generator, n: usize, r: f64, half_arc: f64, height: f64) -> Vec<Point> {
        (0..n)
            .map(|_| {
                let t = (2.0 * rng.random() - 1.0) * half_arc.to_radians();
                let d = r + 0.008 * (rng.random() - 0.5);
                [d * t.cos(), d * t.sin(), rng.random() * height]
            })
            .collect()
    }

    #[test]
    fn a_shorter_arc_needs_a_radius_further_above_the_noise() {
        assert_eq!(arc_factor(360.0), 1.0);
        assert_eq!(arc_factor(180.0), 1.0);
        assert!((arc_factor(90.0) - 5.828).abs() < 0.01);
        assert!(arc_factor(60.0) > arc_factor(90.0) && arc_factor(90.0) > arc_factor(135.0));
        // A limb of 20 cm radius seen over 130 degrees is measured from that
        // arc; a floor of half a circle refuses it, and the model then has
        // to guess.
        let mut rng = Generator::new(7);
        let pts = seen_from_one_side(&mut rng, 30000, 0.2, 65.0, 6.0);
        let p = QsmParams::default();
        let q = build_qsm(&pts, Some([0.2, 0.0]), &p).unwrap();
        let measured: Vec<&Cylinder> = q.cylinders.iter().filter(|c| c.n_points > 0).collect();
        assert!(measured.len() > 20, "{} sections measured", measured.len());
        assert!(measured.iter().all(|c| (c.radius - 0.2).abs() < 0.03), "{:?}", measured.iter().map(|c| c.radius).fold(0.0f64, f64::max));
        let floor = build_qsm(&pts, Some([0.2, 0.0]), &QsmParams { min_arc_deg: 180.0, ..p }).unwrap();
        assert_eq!(floor.cylinders.iter().filter(|c| c.n_points > 0).count(), 0);
    }

    #[test]
    fn the_spread_counts_the_points_off_the_ring() {
        let mut rng = Generator::new(5);
        let mut xy: Vec<[f64; 2]> = (0..300)
            .map(|_| {
                let t = rng.random() * std::f64::consts::TAU;
                let r = 0.1 + 0.008 * (rng.random() - 0.5);
                [r * t.cos(), r * t.sin()]
            })
            .collect();
        assert!(spread_about(&xy, 0.0, 0.0, 0.1) < 0.005);
        // Twice as many points again, anywhere in the section.
        xy.extend((0..600).map(|_| {
            let t = rng.random() * std::f64::consts::TAU;
            let r = 0.2 * rng.random().sqrt();
            [r * t.cos(), r * t.sin()]
        }));
        assert!(spread_about(&xy, 0.0, 0.0, 0.1) > 0.03);
    }

    #[test]
    fn a_ring_of_known_radius_is_located_from_a_short_arc() {
        let mut rng = Generator::new(3);
        // 100 degrees of a ring of radius 0.3 m centred on (1, 2).
        let xy: Vec<[f64; 2]> = seen_from_one_side(&mut rng, 400, 0.3, 50.0, 1.0).iter().map(|q| [q[0] + 1.0, q[1] + 2.0]).collect();
        let mean = [xy.iter().map(|q| q[0]).sum::<f64>() / 400.0, xy.iter().map(|q| q[1]).sum::<f64>() / 400.0];
        assert!((mean[0] - 1.0).hypot(mean[1] - 2.0) > 0.25);
        let (c, arc) = centre_at_radius(&xy, 0.3, 0.02, 1).unwrap();
        assert!((c[0] - 1.0).hypot(c[1] - 2.0) < 0.01, "{c:?}");
        assert!(arc > 80.0 && arc < 110.0, "{arc}");
        // A radius a tenth too small still lands within a tenth of the radius.
        let (c, _) = centre_at_radius(&xy, 0.27, 0.02, 1).unwrap();
        assert!((c[0] - 1.0).hypot(c[1] - 2.0) < 0.04, "{c:?}");
    }

    #[test]
    fn the_axis_of_a_stem_seen_from_one_side_lies_on_its_centre() {
        let mut rng = Generator::new(9);
        // 130 degrees of a stem of radius 0.3 m: the mean of the points is
        // 0.27 m from the axis.
        let pts = seen_from_one_side(&mut rng, 40000, 0.3, 65.0, 8.0);
        let off = |q: &Qsm| q.cylinders.iter().filter(|c| c.branch_order == 0 && c.start[2] > 1.0 && c.start[2] < 7.0).map(|c| c.start[0].hypot(c.start[1])).fold(0.0f64, f64::max);
        let p = QsmParams::default();
        let placed = build_qsm(&pts, Some([0.3, 0.0]), &p).unwrap();
        assert!(off(&placed) < 0.03, "{}", off(&placed));
        // Without a measurement and without the centring the axis runs along
        // the stem surface.
        let left = build_qsm(&pts, Some([0.3, 0.0]), &QsmParams { min_arc_deg: 180.0, place_axes: false, ..p }).unwrap();
        assert!(off(&left) > 0.2, "{}", off(&left));
    }

    #[test]
    fn the_stem_runs_straight_below_its_lowest_section() {
        let mut rng = Generator::new(13);
        let mut pts = stem(&mut rng, 30000);
        // What is left of the ground on one side of the base, out to 1.2 m.
        pts.extend((0..6000).map(|_| {
            let t = (rng.random() - 0.5) * 2.0;
            let d = 0.1 + 1.1 * rng.random();
            [d * t.cos(), d * t.sin(), 0.03 * rng.random()]
        }));
        // The lowest point nearest to where the stem is said to stand is on
        // the ground, a metre away.
        let p = QsmParams::default();
        let foot = |q: &Qsm| q.cylinders.iter().filter(|c| c.branch_order == 0 && c.start[2] < 1.0).map(|c| c.start[0].hypot(c.start[1])).fold(0.0f64, f64::max);
        let placed = build_qsm(&pts, Some([1.0, 0.0]), &p).unwrap();
        assert!(foot(&placed) < 0.05, "{}", foot(&placed));
        let left = build_qsm(&pts, Some([1.0, 0.0]), &QsmParams { place_axes: false, ..p }).unwrap();
        assert!(foot(&left) > 0.3, "{}", foot(&left));
    }

    #[test]
    fn a_ring_is_a_measurement_and_a_filled_section_is_not() {
        let mut rng = Generator::new(11);
        let p = QsmParams { radius_power: 0.25, ..Default::default() };
        let ring: Vec<[f64; 2]> = (0..200)
            .map(|_| {
                let t = rng.random() * std::f64::consts::TAU;
                let r = 0.1 + 0.008 * (rng.random() - 0.5);
                [r * t.cos(), r * t.sin()]
            })
            .collect();
        let f = power_mean_radius(&ring, &p).0.unwrap();
        assert!((f.radius - 0.1).abs() < 0.005 && f.scatter < 0.004, "{f:?}");
        // The same ring seen from one side, about its centroid: the points
        // still lie on one circle.
        let half: Vec<[f64; 2]> = ring.iter().filter(|q| q[0] > 0.0).map(|q| [q[0] - 0.064, q[1]]).collect();
        assert!(power_mean_radius(&half, &p).0.unwrap().scatter < 0.004);
        // Points spread across the section lie on no circle.
        let filled: Vec<[f64; 2]> = (0..200)
            .map(|_| {
                let t = rng.random() * std::f64::consts::TAU;
                let r = 0.1 * rng.random().sqrt();
                [r * t.cos(), r * t.sin()]
            })
            .collect();
        assert!(power_mean_radius(&filled, &p).0.is_none());
        assert!(power_mean_radius(&filled, &QsmParams { min_snr: 0.0, ..p.clone() }).0.is_some());
    }

    #[test]
    fn foliage_on_a_branch_is_not_measured() {
        let mut rng = Generator::new(4);
        let mut pts = stem(&mut rng, 20000);
        pts.extend(clump(&mut rng, 6000));
        let on_branch = |q: &Qsm| q.cylinders.iter().filter(|c| c.branch_order > 0 && c.n_points > 0).count();
        let on_stem = |q: &Qsm| q.cylinders.iter().filter(|c| c.branch_order == 0 && c.n_points > 0).count();
        let p = QsmParams { spacing_scale: 0.0, ..Default::default() };
        let model = build_qsm(&pts, Some([0.0, 0.0]), &p).unwrap();
        assert!(on_stem(&model) > 30, "{}", on_stem(&model));
        assert_eq!(on_branch(&model), 0);
        // Without the rules the clump's circles count, and the branch is as
        // thick as the clump.
        let loose = build_qsm(&pts, Some([0.0, 0.0]), &QsmParams { min_snr: 0.0, noise_ratio: 0.0, pipe_excess: 0.0, ..p.clone() }).unwrap();
        assert!(on_branch(&loose) > 0);
        assert!(loose.branch_volume() > 2.0 * model.branch_volume(), "{} {}", loose.branch_volume(), model.branch_volume());
    }

    /// Points on the outline `r0 (1 + depth cos(lobes theta))` between heights `z0` and `z1`, with 3 mm of noise.
    fn lobed(rng: &mut Generator, n: usize, r0: f64, lobes: f64, depth: f64, z0: f64, z1: f64) -> Vec<Point> {
        (0..n)
            .map(|_| {
                let t = rng.random() * std::f64::consts::TAU;
                let r = r0 * (1.0 + depth * (lobes * t).cos()) + 0.006 * (rng.random() - 0.5);
                [r * t.cos(), r * t.sin(), z0 + rng.random() * (z1 - z0)]
            })
            .collect()
    }

    #[test]
    fn the_outline_of_a_lobed_section_holds_its_area() {
        let mut rng = Generator::new(5);
        let p = QsmParams::default();
        let flat = |pts: Vec<Point>| -> Vec<[f64; 2]> { pts.iter().map(|q| [q[0], q[1]]).collect() };
        // Three lobes of 30 %: the area is that of a circle of r0 sqrt(1 + depth^2 / 2).
        let xy = flat(lobed(&mut rng, 3000, 0.4, 3.0, 0.3, 0.0, 0.1));
        let o = section_outline(&xy).unwrap();
        assert!((o.radius / (0.4 * (1.0f64 + 0.045).sqrt()) - 1.0).abs() < 0.01, "{}", o.radius);
        assert!(o.centre[0].hypot(o.centre[1]) < 0.01);
        assert!(o.scatter < 0.006 && o.is_surface(&p));
        // No circle describes it, not the one of its mean radius nor one through a flank.
        assert!(!o.is_circle([0.0, 0.0], 0.4, &p));
        assert!(!o.is_circle([0.15, 0.0], 0.6, &p));
        // A round section is described by its circle, and has the same area.
        let round = flat(lobed(&mut rng, 3000, 0.4, 3.0, 0.0, 0.0, 0.1));
        let o = section_outline(&round).unwrap();
        assert!((o.radius / 0.4 - 1.0).abs() < 0.005 && o.is_circle([0.0, 0.0], 0.4, &p));
        // Seen from one side there is no outline, nor from too few points.
        let half: Vec<[f64; 2]> = xy.iter().filter(|q| q[0] > 0.0).cloned().collect();
        assert!(section_outline(&half).is_none());
        assert!(section_outline(&xy[..100]).is_none());
        // Points that fill what they surround are not a surface.
        let filled: Vec<[f64; 2]> = (0..3000)
            .map(|_| {
                let (t, r) = (rng.random() * std::f64::consts::TAU, 0.4 * rng.random().sqrt());
                [r * t.cos(), r * t.sin()]
            })
            .collect();
        assert!(!section_outline(&filled).unwrap().is_surface(&p));
    }

    #[test]
    fn a_fluted_stem_is_measured_by_its_outline() {
        // A stem of 8 m, three-lobed (25 %) to 5 m and round above, 30 cm in mean radius.
        let mut rng = Generator::new(9);
        let mut pts = lobed(&mut rng, 60000, 0.3, 3.0, 0.25, 0.0, 5.0);
        pts.extend(lobed(&mut rng, 36000, 0.3, 3.0, 0.0, 5.0, 8.0));
        let p = QsmParams { spacing_scale: 0.0, ..Default::default() };
        let truth = 0.3 * (1.0f64 + 0.25 * 0.25 / 2.0).sqrt();
        let fluted = |q: &Qsm| -> Vec<Cylinder> { q.cylinders.iter().filter(|c| c.branch_order == 0 && c.start[2] > 0.5 && c.start[2] < 4.5).cloned().collect() };
        let model = fluted(&build_qsm(&pts, Some([0.0, 0.0]), &p).unwrap());
        assert!(model.iter().all(|c| c.n_points > 0 && (c.radius / truth - 1.0).abs() < 0.02), "{:?}", model.iter().map(|c| c.radius).collect::<Vec<_>>());
        // Without the outline few of those sections pass as circles.
        let plain = fluted(&build_qsm(&pts, Some([0.0, 0.0]), &QsmParams { outline_sections: false, ..p.clone() }).unwrap());
        let measured = plain.iter().filter(|c| c.n_points > 0).count();
        assert!(2 * measured < plain.len(), "{measured} of {}", plain.len());
        // A round stem is fitted the same either way.
        let round = lobed(&mut rng, 80000, 0.3, 3.0, 0.0, 0.0, 8.0);
        assert_eq!(build_qsm(&round, Some([0.0, 0.0]), &p).unwrap(), build_qsm(&round, Some([0.0, 0.0]), &QsmParams { outline_sections: false, ..p.clone() }).unwrap());
    }

    #[test]
    fn a_section_in_pieces_is_measured_from_the_points_on_its_ring() {
        // Between 2.5 and 3.5 m the stem is seen in strips of 30 degrees with
        // 14 degrees (2.4 cm) between them: further than the graph reaches,
        // so each shell there is in pieces and no piece is a section.
        let mut rng = Generator::new(23);
        let pts: Vec<Point> = stem(&mut rng, 80000).into_iter().filter(|q| !(q[2] > 2.5 && q[2] < 3.5) || q[1].atan2(q[0]).to_degrees().rem_euclid(44.0) < 30.0).collect();
        let p = QsmParams { spacing_scale: 0.0, ..Default::default() };
        let there = |q: &Qsm| -> Vec<Cylinder> { q.cylinders.iter().filter(|c| c.branch_order == 0 && c.start[2] > 2.5 && c.start[2] < 3.4).cloned().collect() };
        let plain = there(&build_qsm(&pts, Some([0.0, 0.0]), &QsmParams { ring_sections: false, ..p.clone() }).unwrap());
        let model = there(&build_qsm(&pts, Some([0.0, 0.0]), &p).unwrap());
        let measured = |c: &[Cylinder]| c.iter().filter(|c| c.n_points > 0).count();
        assert!(2 * measured(&plain) < plain.len(), "{} of {}", measured(&plain), plain.len());
        assert_eq!(measured(&model), model.len());
        assert!(model.iter().all(|c| (c.radius - 0.1).abs() < 0.004));
        // Where every section was measured there is nothing to look for.
        let whole = stem(&mut rng, 80000);
        assert_eq!(build_qsm(&whole, Some([0.0, 0.0]), &p).unwrap(), build_qsm(&whole, Some([0.0, 0.0]), &QsmParams { ring_sections: false, ..p.clone() }).unwrap());
    }

    #[test]
    fn unmeasured_wood_takes_its_area_from_the_length_it_carries_and_no_more_than_its_points_show() {
        // A stem of 6 m and, from 3 m up it, a twig 1 cm across running 1.5 m
        // out, its points with no ring to them: not measured. The twig carries 1.5 m of the
        // 4.5 m beyond the fork, so the pipe model gives it a third of the
        // stem's cross-section, 5.8 cm of radius; its points show 5 mm.
        let mut rng = Generator::new(17);
        let mut pts = stem(&mut rng, 20000);
        for _ in 0..8000 {
            let t = rng.random() * std::f64::consts::TAU;
            let r = 0.005 * rng.random().sqrt();
            pts.push([0.1 + 1.5 * rng.random(), r * t.cos(), 3.0 + r * t.sin()]);
        }
        let at_fork = |q: &Qsm| q.cylinders.iter().filter(|c| c.branch_order > 0 && c.n_points == 0).map(|c| c.radius).fold(0.0, f64::max);
        let p = QsmParams { spacing_scale: 0.0, ..Default::default() };
        let by_load = build_qsm(&pts, Some([0.0, 0.0]), &QsmParams { width_slack: 0.0, ..p.clone() }).unwrap();
        assert!((at_fork(&by_load) - 0.058).abs() < 0.012, "{}", at_fork(&by_load));
        let model = build_qsm(&pts, Some([0.0, 0.0]), &p).unwrap();
        assert!(at_fork(&model) < 0.012, "{}", at_fork(&model));
    }

    #[test]
    fn a_sleeve_of_foliage_on_a_twig_is_set_aside() {
        // A twig of 1 cm leaves the stem at 1 m, and for 30 cm of its length
        // a ring of points 15 cm out surrounds it: a ring as clean as a
        // branch's, on an axis with no other section to judge it by.
        let mut rng = Generator::new(21);
        let mut pts = stem(&mut rng, 20000);
        // The stem goes on to 16 m: the twig carries little beside it.
        for _ in 0..30000 {
            let t = rng.random() * std::f64::consts::TAU;
            let r = 0.1 + 0.008 * (rng.random() - 0.5);
            pts.push([r * t.cos(), r * t.sin(), 6.0 + 10.0 * rng.random()]);
        }
        for _ in 0..1500 {
            let t = rng.random() * std::f64::consts::TAU;
            pts.push([0.1 + 0.8 * rng.random(), 0.01 * t.cos(), 1.0 + 0.01 * t.sin()]);
        }
        for _ in 0..4000 {
            let t = rng.random() * std::f64::consts::TAU;
            let r = 0.15 + 0.004 * (rng.random() - 0.5);
            pts.push([0.45 + 0.3 * rng.random(), r * t.cos(), 1.0 + r * t.sin()]);
        }
        // Petioles: a few points between the twig and the ring join the two.
        for _ in 0..600 {
            let t = rng.random() * std::f64::consts::TAU;
            let r = 0.15 * rng.random();
            pts.push([0.45 + 0.3 * rng.random(), r * t.cos(), 1.0 + r * t.sin()]);
        }
        let widest = |q: &Qsm| q.cylinders.iter().filter(|c| c.branch_order > 0).map(|c| c.radius).fold(0.0, f64::max);
        let p = QsmParams { spacing_scale: 0.0, ..Default::default() };
        let model = build_qsm(&pts, Some([0.0, 0.0]), &p).unwrap();
        let trusting = build_qsm(&pts, Some([0.0, 0.0]), &QsmParams { pipe_excess: 0.0, ..p }).unwrap();
        // (no branch is wider than the stem it hangs from)
        assert!(widest(&trusting) > 0.09, "{}", widest(&trusting));
        assert!(widest(&model) < 0.06, "{}", widest(&model));
    }

    #[test]
    fn the_width_of_a_section_is_its_radius_from_one_side_or_all_round() {
        let mut rng = Generator::new(8);
        let (r, noise) = (0.03, 0.005);
        let arc = |rng: &mut Generator, span: f64| -> Vec<[f64; 2]> {
            (0..2000)
                .map(|_| {
                    let t = (rng.random() - 0.5) * span.to_radians();
                    let d = r + noise * (rng.random() - 0.5) * 12f64.sqrt();
                    [d * t.cos(), d * t.sin()]
                })
                .collect()
        };
        for span in [180.0, 360.0] {
            let w = section_width(&arc(&mut rng, span), None, noise);
            assert!((w / r - 1.0).abs() < 0.05, "{span}: {w}");
        }
        // Between the two it reads up to a tenth wide, and a short arc reads narrow.
        let w = section_width(&arc(&mut rng, 270.0), None, noise);
        assert!(w > r && w < 1.12 * r, "{w}");
        let w = section_width(&arc(&mut rng, 90.0), None, noise);
        assert!((w / r - 0.60).abs() < 0.05, "{w}");
        // Points no wider than the noise have no width beyond it.
        let dust: Vec<[f64; 2]> = (0..500).map(|_| [noise * (rng.random() - 0.5) * 12f64.sqrt(), noise * (rng.random() - 0.5) * 12f64.sqrt()]).collect();
        assert!(section_width(&dust, None, noise) <= 1.2 * noise);
        // Weights that drop the far half of the points leave the near half's width.
        let both: Vec<[f64; 2]> = arc(&mut rng, 360.0).into_iter().chain((0..2000).map(|_| [0.5 + 0.2 * rng.random(), 0.0])).collect();
        let w: Vec<f64> = (0..both.len()).map(|i| if i < 2000 { 1.0 } else { 0.0 }).collect();
        assert!((section_width(&both, Some(&w), noise) / r - 1.0).abs() < 0.05);
    }

    #[test]
    fn the_point_count_of_a_section_does_not_fall_with_the_spacing() {
        let mut rng = Generator::new(2);
        let pts: Vec<Point> = stem(&mut rng, 400);
        let p = QsmParams::default();
        let scaled = scaled_to_spacing(&pts, &p);
        assert!(scaled.bin_length > p.bin_length && scaled.ransac_threshold > p.ransac_threshold);
        assert_eq!(scaled.fit_min_points, p.fit_min_points);
    }
}
