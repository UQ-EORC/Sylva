// Sylva: LiDAR processing for forest ecology and remote sensing research.
// Copyright (C) 2026 Tim Devereux, The University of Queensland.
// Free software under the GNU General Public License v3.0 or later;
// see the LICENSE file. There is no warranty, to the extent permitted by law.
//! Correcting a tree segmentation by hand, one tree at a time.
//!
//! The trees are reviewed in turn. The tree under review is shown with the
//! trees whose points come near it and the unassigned points around it;
//! points chosen with a lasso or by a click on a connected patch are added
//! to it, handed to a neighbour, split off as a new tree, unassigned or
//! dismissed as noise, and the tree is then marked done. Every change can be
//! undone. The labels are the layer's `tree_id` attribute, so everything
//! computed afterwards uses the corrected trees.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use rayon::prelude::*;
use sylva_rs::trees::Tree;
use sylva_rs::util::spatial::KdTree;
use sylva_rs::Point;

use crate::camera::{project, Mat4};

/// The label of points that belong to no tree.
pub const UNASSIGNED: i32 = 0;
/// The label of points dismissed as noise: not a tree, and not to be offered again as one.
pub const NOISE: i32 = -1;

/// The gaps the cluster tool steps through, in multiples of the point spacing.
pub const GAP_STEPS: [f64; 9] = [1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 16.0];

/// One change to the labels: the points it touched and what they were before.
#[derive(Debug, Clone, PartialEq)]
pub struct Edit {
    pub indices: Vec<u32>,
    pub before: Vec<i32>,
    pub after: i32,
}

/// The changes made, for undoing and redoing them.
#[derive(Debug, Clone, Default)]
pub struct History {
    done: Vec<Edit>,
    undone: Vec<Edit>,
}

impl History {
    pub fn push(&mut self, edit: Edit) {
        self.done.push(edit);
        self.undone.clear();
    }

    pub fn can_undo(&self) -> bool {
        !self.done.is_empty()
    }

    pub fn can_redo(&self) -> bool {
        !self.undone.is_empty()
    }

    /// Changes made and not undone.
    pub fn len(&self) -> usize {
        self.done.len()
    }

    /// Take back the last change; false if there is none.
    pub fn undo(&mut self, labels: &mut [i32]) -> bool {
        let Some(edit) = self.done.pop() else { return false };
        for (&i, &b) in edit.indices.iter().zip(&edit.before) {
            labels[i as usize] = b;
        }
        self.undone.push(edit);
        true
    }

    /// Make the last undone change again; false if there is none.
    pub fn redo(&mut self, labels: &mut [i32]) -> bool {
        let Some(edit) = self.undone.pop() else { return false };
        for &i in &edit.indices {
            labels[i as usize] = edit.after;
        }
        self.done.push(edit);
        true
    }
}

/// Is `p` inside the polygon (even-odd rule)? Fewer than three corners enclose nothing.
pub fn point_in_polygon(p: [f32; 2], polygon: &[[f32; 2]]) -> bool {
    if polygon.len() < 3 {
        return false;
    }
    let mut inside = false;
    let mut j = polygon.len() - 1;
    for i in 0..polygon.len() {
        let (a, b) = (polygon[i], polygon[j]);
        if (a[1] > p[1]) != (b[1] > p[1]) && p[0] < (b[0] - a[0]) * (p[1] - a[1]) / (b[1] - a[1]) + a[0] {
            inside = !inside;
        }
        j = i;
    }
    inside
}

/// The points whose position on screen falls inside `polygon` (pixels of a
/// view `size` wide and high), whatever their depth. Points that `shown`
/// marks false are not on display and are not taken; with `only`, nor are
/// the points of any other label.
#[allow(clippy::too_many_arguments)]
pub fn lasso(xyz: &[Point], labels: &[i32], origin: [f64; 3], view_proj: &Mat4, size: [f32; 2], polygon: &[[f32; 2]], shown: Option<&[bool]>, only: Option<i32>) -> Vec<u32> {
    if polygon.len() < 3 {
        return Vec::new();
    }
    let (mut lo, mut hi) = ([f32::INFINITY; 2], [f32::NEG_INFINITY; 2]);
    for c in polygon {
        for k in 0..2 {
            lo[k] = lo[k].min(c[k]);
            hi[k] = hi[k].max(c[k]);
        }
    }
    (0..xyz.len() as u32)
        .into_par_iter()
        .filter(|&i| {
            if shown.is_some_and(|s| !s[i as usize]) || only.is_some_and(|t| labels[i as usize] != t) {
                return false;
            }
            let p = xyz[i as usize];
            let c = project(view_proj, [(p[0] - origin[0]) as f32, (p[1] - origin[1]) as f32, (p[2] - origin[2]) as f32]);
            if c[3] <= 0.0 {
                return false;
            }
            let px = [(c[0] / c[3] * 0.5 + 0.5) * size[0], (0.5 - c[1] / c[3] * 0.5) * size[1]];
            px[0] >= lo[0] && px[0] <= hi[0] && px[1] >= lo[1] && px[1] <= hi[1] && point_in_polygon(px, polygon)
        })
        .collect()
}

/// Give `indices` the label `id`; None when nothing changes.
pub fn assign(labels: &mut [i32], indices: &[u32], id: i32) -> Option<Edit> {
    let changed: Vec<u32> = indices.iter().copied().filter(|&i| labels[i as usize] != id).collect();
    if changed.is_empty() {
        return None;
    }
    let before = changed.iter().map(|&i| labels[i as usize]).collect();
    for &i in &changed {
        labels[i as usize] = id;
    }
    Some(Edit { indices: changed, before, after: id })
}

/// The first label no tree has.
pub fn next_id(labels: &[i32]) -> i32 {
    labels.iter().copied().max().unwrap_or(0).max(0) + 1
}

/// The typical distance from a point to its nearest neighbour (m), from a
/// sample of the cloud: the unit of the cluster tool's gap.
pub fn point_spacing(xyz: &[Point]) -> f64 {
    if xyz.len() < 2 {
        return 0.01;
    }
    // A sample of the cloud, searched within a larger one thinned by the same
    // stride would overstate the spacing, so the tree holds a contiguous
    // block of space instead: every point within a box round a sample point.
    let step = (xyz.len() / 2000).max(1);
    let seeds: Vec<Point> = xyz.iter().step_by(step).copied().filter(|p| p.iter().all(|v| v.is_finite())).collect();
    let tree = KdTree::new(xyz);
    let mut d: Vec<f64> = seeds.par_iter().filter_map(|p| tree.knn(p, 2).get(1).map(|n| n.1)).filter(|d| *d > 0.0).collect();
    if d.is_empty() {
        return 0.01;
    }
    median(&mut d).max(1e-4)
}

/// The points of `points` joined to `seed` by steps no longer than `eps`.
fn connected(points: &[Point], seed: usize, eps: f64) -> Vec<usize> {
    let cell = |p: &Point| [(p[0] / eps).floor() as i64, (p[1] / eps).floor() as i64, (p[2] / eps).floor() as i64];
    let mut grid: HashMap<[i64; 3], Vec<u32>> = HashMap::new();
    for (i, p) in points.iter().enumerate() {
        if i != seed && p.iter().all(|v| v.is_finite()) {
            grid.entry(cell(p)).or_default().push(i as u32);
        }
    }
    let (mut out, mut queue) = (vec![seed], vec![seed]);
    let eps2 = eps * eps;
    while let Some(i) = queue.pop() {
        let (p, c) = (points[i], cell(&points[i]));
        for dx in -1..=1 {
            for dy in -1..=1 {
                for dz in -1..=1 {
                    let Some(bucket) = grid.get_mut(&[c[0] + dx, c[1] + dy, c[2] + dz]) else { continue };
                    // Points reached leave the grid, so each is visited once.
                    let mut k = 0;
                    while k < bucket.len() {
                        let q = points[bucket[k] as usize];
                        if (q[0] - p[0]).powi(2) + (q[1] - p[1]).powi(2) + (q[2] - p[2]).powi(2) <= eps2 {
                            let j = bucket.swap_remove(k) as usize;
                            out.push(j);
                            queue.push(j);
                        } else {
                            k += 1;
                        }
                    }
                }
            }
        }
    }
    out
}

/// The patch of the seed's own tree that is physically joined to it: the
/// points with the seed's label, on display, reached from it by steps no
/// longer than `eps`.
///
/// For a gap of many point spacings the search runs over one point per
/// voxel of a third of the gap and each point follows its voxel. Points of
/// one such voxel lie within the gap of one another, so nothing is joined
/// that should not be; a link between two voxels whose kept points are
/// farther apart than the gap can be missed, which the next looser step
/// recovers.
pub fn connected_patch(xyz: &[Point], labels: &[i32], shown: Option<&[bool]>, seed: u32, eps: f64) -> Vec<u32> {
    let label = labels[seed as usize];
    let same: Vec<u32> = (0..xyz.len() as u32).into_par_iter().filter(|&i| labels[i as usize] == label && shown.is_none_or(|s| s[i as usize])).collect();
    let Ok(local) = same.binary_search(&seed) else { return vec![seed] };
    let points: Vec<Point> = same.iter().map(|&i| xyz[i as usize]).collect();
    if same.len() <= 20_000 {
        let mut out: Vec<u32> = connected(&points, local, eps).into_iter().map(|k| same[k]).collect();
        out.sort_unstable();
        return out;
    }
    let size = eps / 3.0;
    let key = |p: &Point| [(p[0] / size).floor() as i64, (p[1] / size).floor() as i64, (p[2] / size).floor() as i64];
    let mut voxel_of: HashMap<[i64; 3], u32> = HashMap::new();
    let mut kept: Vec<Point> = Vec::new();
    let voxel: Vec<u32> = points
        .iter()
        .map(|p| {
            *voxel_of.entry(key(p)).or_insert_with(|| {
                kept.push(*p);
                kept.len() as u32 - 1
            })
        })
        .collect();
    if kept.len() as f64 > 0.9 * points.len() as f64 {
        // Nearly a voxel a point: the voxels save nothing, and the exact search is exact.
        let mut out: Vec<u32> = connected(&points, local, eps).into_iter().map(|k| same[k]).collect();
        out.sort_unstable();
        return out;
    }
    // The seed's voxel is searched from the point kept for it.
    let mut reached = vec![false; kept.len()];
    for v in connected(&kept, voxel[local] as usize, eps) {
        reached[v] = true;
    }
    (0..same.len()).filter(|&k| reached[voxel[k] as usize]).map(|k| same[k]).collect()
}

/// A slab of the scene: the points whose coordinate on `axis` lies in `lo..=hi`.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Slab {
    pub axis: usize,
    pub lo: f64,
    pub hi: f64,
}

/// The review of a segmentation: which tree is being looked at, what is on
/// display with it, and which trees are finished.
#[derive(Debug, Clone, Default)]
pub struct Review {
    /// The tree under review; 0 when the layer has no tree.
    pub current: i32,
    /// The trees whose points come within `reach` of the current one, with
    /// how close they come (m), nearest first.
    pub neighbours: Vec<(i32, f64)>,
    /// How near a tree must come to the current one to be shown with it (m).
    pub reach: f64,
    /// Trees looked at and found right, or put right.
    pub done: BTreeSet<i32>,
    /// Trees left out of the view, and so out of reach of the lasso.
    pub hidden: BTreeSet<i32>,
    /// Trees drawn faintly; still selectable.
    pub faded: BTreeSet<i32>,
    /// Show the unassigned and noise points around the current tree.
    pub show_rest: bool,
    /// Show every tree of the plot rather than the current one and its neighbours.
    pub whole_plot: bool,
    /// The cross section, and whether it is applied.
    pub slab: Slab,
    pub slab_on: bool,
    /// The points kept by an outline drawn in the view, and whether it is applied.
    pub outline: Option<Vec<bool>>,
    pub outline_on: bool,
    /// Which points are on display, by index into the cloud.
    pub shown: Vec<bool>,
    /// The points of every tree.
    pub members: BTreeMap<i32, Vec<u32>>,
    /// The corners of every tree.
    pub boxes: BTreeMap<i32, (Point, Point)>,
    /// Typical distance between neighbouring points (m).
    pub spacing: f64,
    /// Which of [`GAP_STEPS`] the cluster tool bridges.
    pub gap_step: usize,
    /// The point last clicked with the cluster tool and the selection it was added to.
    pub cluster: Option<(u32, Vec<u32>)>,
}

/// Most points of a tree compared when measuring how near two trees come.
const SAMPLE: usize = 3000;

fn sample(idx: &[u32]) -> impl Iterator<Item = u32> + '_ {
    idx.iter().step_by(idx.len().div_ceil(SAMPLE).max(1)).copied()
}

impl Review {
    pub fn new(xyz: &[Point], labels: &[i32]) -> Review {
        let mut review = Review { reach: 1.0, show_rest: true, spacing: point_spacing(xyz), ..Default::default() };
        review.index(xyz, labels);
        review
    }

    /// The gap the cluster tool bridges (m).
    pub fn gap(&self) -> f64 {
        GAP_STEPS[self.gap_step.min(GAP_STEPS.len() - 1)] * self.spacing
    }

    /// The trees in the order they are reviewed.
    pub fn queue(&self) -> Vec<i32> {
        self.members.keys().copied().collect()
    }

    /// Bring the points and corners of every tree up to date with the labels.
    pub fn index(&mut self, xyz: &[Point], labels: &[i32]) {
        self.members.clear();
        for (i, &l) in labels.iter().enumerate() {
            if l > 0 {
                self.members.entry(l).or_default().push(i as u32);
            }
        }
        self.boxes = self.members.iter().map(|(&id, idx)| (id, corners(xyz, idx))).collect();
        self.done.retain(|t| self.members.contains_key(t));
        self.hidden.retain(|t| self.members.contains_key(t));
        self.faded.retain(|t| self.members.contains_key(t));
    }

    /// The trees whose points come within `reach` of tree `id`, nearest
    /// first. Boxes only rule trees out: in a closed canopy the box of a
    /// tall tree spans its whole crown and touches many it never reaches,
    /// so each candidate is confirmed by the distance between samples of
    /// the two trees' points.
    pub fn neighbours_of(&self, xyz: &[Point], id: i32) -> Vec<(i32, f64)> {
        let (Some(mine), Some(&(lo, hi))) = (self.members.get(&id), self.boxes.get(&id)) else { return Vec::new() };
        let reach = self.reach;
        let near: Vec<i32> = self.boxes.iter().filter(|(&t, (a, b))| t != id && (0..3).all(|k| a[k] <= hi[k] + reach && b[k] >= lo[k] - reach)).map(|(&t, _)| t).collect();
        if near.is_empty() {
            return Vec::new();
        }
        let points: Vec<Point> = sample(mine).map(|i| xyz[i as usize]).collect();
        let tree = KdTree::new(&points);
        let mut out: Vec<(i32, f64)> = near
            .par_iter()
            .filter_map(|&t| {
                let d = sample(&self.members[&t]).filter_map(|i| tree.nearest(&xyz[i as usize]).map(|n| n.1)).fold(f64::INFINITY, f64::min);
                (d <= reach).then_some((t, d))
            })
            .collect();
        out.sort_by(|a, b| a.1.total_cmp(&b.1).then(a.0.cmp(&b.0)));
        out
    }

    /// Make tree `id` the one under review: its neighbours are found, and
    /// the sections and the trees hidden or faded for the last one are let go.
    pub fn set_current(&mut self, xyz: &[Point], labels: &[i32], id: i32) {
        self.current = if self.members.contains_key(&id) { id } else { 0 };
        self.neighbours = self.neighbours_of(xyz, self.current);
        self.hidden.clear();
        self.faded.clear();
        self.slab_on = false;
        self.outline = None;
        self.outline_on = false;
        self.cluster = None;
        self.gap_step = 0;
        if let Some((lo, hi)) = self.extent() {
            self.slab = Slab { axis: self.slab.axis, lo: lo[self.slab.axis], hi: hi[self.slab.axis] };
        }
        self.show(xyz, labels);
    }

    /// After the labels changed: the trees, the neighbours and what is on display.
    pub fn relabelled(&mut self, xyz: &[Point], labels: &[i32]) {
        self.index(xyz, labels);
        if !self.members.contains_key(&self.current) {
            self.current = 0;
        }
        self.neighbours = self.neighbours_of(xyz, self.current);
        self.show(xyz, labels);
    }

    /// The corners of what is loaded: the current tree and its neighbours,
    /// or every tree when there is no current one.
    pub fn extent(&self) -> Option<(Point, Point)> {
        let loaded: Vec<&(Point, Point)> = if self.current > 0 && !self.whole_plot {
            std::iter::once(self.current).chain(self.neighbours.iter().map(|n| n.0)).filter_map(|t| self.boxes.get(&t)).collect()
        } else {
            self.boxes.values().collect()
        };
        let mut it = loaded.into_iter();
        let (mut lo, mut hi) = *it.next()?;
        for (a, b) in it {
            for k in 0..3 {
                lo[k] = lo[k].min(a[k]);
                hi[k] = hi[k].max(b[k]);
            }
        }
        Some((lo, hi))
    }

    /// Whether tree `id` is loaded with the current one.
    pub fn loaded(&self, id: i32) -> bool {
        self.whole_plot || self.current <= 0 || id == self.current || self.neighbours.iter().any(|n| n.0 == id)
    }

    /// Work out which points are on display. A tree is shown when it is
    /// loaded and not hidden; unassigned and noise points when they are
    /// asked for and lie within reach of the loaded trees; and all of them
    /// only inside the sections that are applied.
    pub fn show(&mut self, xyz: &[Point], labels: &[i32]) {
        let around = if self.current > 0 && !self.whole_plot { self.extent().map(|(lo, hi)| (lo.map(|v| v - self.reach), hi.map(|v| v + self.reach))) } else { None };
        let visible: BTreeSet<i32> = self.members.keys().copied().filter(|&t| self.loaded(t) && !self.hidden.contains(&t)).collect();
        let slab = self.slab_on.then_some(self.slab);
        let outline = if self.outline_on { self.outline.as_deref().filter(|o| o.len() == labels.len()) } else { None };
        let (show_rest, none) = (self.show_rest, self.members.is_empty());
        self.shown = (0..labels.len())
            .into_par_iter()
            .map(|i| {
                let (l, p) = (labels[i], &xyz[i]);
                let label_ok = if l > 0 { visible.contains(&l) } else { show_rest && (none || around.is_none_or(|(lo, hi)| (0..3).all(|k| p[k] >= lo[k] && p[k] <= hi[k]))) };
                label_ok && slab.is_none_or(|s| p[s.axis] >= s.lo && p[s.axis] <= s.hi) && outline.is_none_or(|o| o[i])
            })
            .collect();
    }

    /// The tree to look at once the current one is done: the nearest
    /// neighbour not yet done, so that the review moves through the plot
    /// from tree to tree, and failing that the next one in the queue.
    pub fn next_unfinished(&self) -> Option<i32> {
        let open = |t: &i32| *t != self.current && !self.done.contains(t);
        self.neighbours.iter().map(|n| n.0).find(|t| open(t)).or_else(|| {
            let queue = self.queue();
            let at = queue.iter().position(|t| *t == self.current).map_or(0, |k| k + 1);
            queue[at..].iter().chain(&queue[..at.min(queue.len())]).copied().find(|t| open(t))
        })
    }

    /// The tree `step` places along the queue from the current one, wrapping round.
    pub fn step(&self, step: isize) -> Option<i32> {
        let queue = self.queue();
        if queue.is_empty() {
            return None;
        }
        let n = queue.len() as isize;
        let at = queue.iter().position(|t| *t == self.current).map_or(if step > 0 { -1 } else { 0 }, |k| k as isize);
        Some(queue[(at + step).rem_euclid(n) as usize])
    }
}

fn corners(xyz: &[Point], idx: &[u32]) -> (Point, Point) {
    let (mut lo, mut hi) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
    for &i in idx {
        let p = xyz[i as usize];
        for k in 0..3 {
            if p[k].is_finite() {
                lo[k] = lo[k].min(p[k]);
                hi[k] = hi[k].max(p[k]);
            }
        }
    }
    (lo, hi)
}

fn median(v: &mut [f64]) -> f64 {
    if v.is_empty() {
        return f64::NAN;
    }
    v.sort_unstable_by(f64::total_cmp);
    v[v.len() / 2]
}

/// The tree records after the labels changed: a tree that lost all its
/// points is dropped, a tree that kept some keeps its stem record, and a
/// new tree gets one from its points near breast height (a circle fitted
/// there where the points allow it, else their middle and no diameter).
/// Heights and point counts are taken afresh for every tree.
pub fn refresh_trees(xyz: &[Point], heights: Option<&[f64]>, labels: &[i32], old: &[Tree]) -> Vec<Tree> {
    let mut members: std::collections::BTreeMap<i32, Vec<u32>> = std::collections::BTreeMap::new();
    for (i, &l) in labels.iter().enumerate() {
        if l > 0 {
            members.entry(l).or_default().push(i as u32);
        }
    }
    let floor = xyz.iter().map(|p| p[2]).filter(|z| z.is_finite()).fold(f64::INFINITY, f64::min);
    let height_of = |i: u32| heights.map_or(xyz[i as usize][2] - floor, |h| h[i as usize]);
    let mut trees: Vec<Tree> = members
        .iter()
        .map(|(&id, idx)| {
            if let Some(t) = old.iter().find(|t| t.tree_id == id as i64) {
                return t.clone();
            }
            // Points around breast height; failing that, the lowest tenth of the tree.
            let mut band: Vec<u32> = idx.iter().copied().filter(|&i| (1.0..=1.6).contains(&height_of(i))).collect();
            if band.len() < 5 {
                let mut hs: Vec<f64> = idx.iter().map(|&i| height_of(i)).filter(|h| h.is_finite()).collect();
                hs.sort_unstable_by(f64::total_cmp);
                let cut = hs.get(hs.len() / 10).copied().unwrap_or(f64::INFINITY);
                band = idx.iter().copied().filter(|&i| height_of(i) <= cut).collect();
            }
            let xy: Vec<[f64; 2]> = band.iter().map(|&i| [xyz[i as usize][0], xyz[i as usize][1]]).collect();
            let (mut x, mut y, mut dbh, mut rmse) = (median(&mut xy.iter().map(|p| p[0]).collect::<Vec<_>>()), median(&mut xy.iter().map(|p| p[1]).collect::<Vec<_>>()), f64::NAN, f64::NAN);
            if xy.len() >= 10 {
                if let Ok((cx, cy, r, e)) = sylva_rs::trees::fit_circle(&xy) {
                    if (0.01..=1.5).contains(&r) && e < 0.05 && (cx - x).hypot(cy - y) < 1.0 {
                        (x, y, dbh, rmse) = (cx, cy, 2.0 * r, e);
                    }
                }
            }
            Tree { tree_id: id as i64, x, y, dbh, height: f64::NAN, n_points: idx.len(), inlier_fraction: f64::NAN, n_slices: 0, rmse, lean_deg: f64::NAN, quality: 0.0 }
        })
        .collect();
    let wide: Vec<i64> = labels.iter().map(|&l| if l > 0 { l as i64 } else { -1 }).collect();
    let h: Vec<f64> = (0..xyz.len() as u32).map(height_of).collect();
    sylva_rs::trees::tree_heights(&h, &wide, &mut trees, 100.0);
    trees
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::camera::Camera;

    #[test]
    fn polygons_enclose_what_they_should() {
        let square = [[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]];
        assert!(point_in_polygon([5.0, 5.0], &square));
        assert!(!point_in_polygon([15.0, 5.0], &square) && !point_in_polygon([5.0, -1.0], &square));
        // A notch cut into the right side leaves its inside out.
        let notched = [[0.0, 0.0], [10.0, 0.0], [10.0, 4.0], [4.0, 5.0], [10.0, 6.0], [10.0, 10.0], [0.0, 10.0]];
        assert!(!point_in_polygon([8.0, 5.0], &notched) && point_in_polygon([2.0, 5.0], &notched));
        assert!(!point_in_polygon([1.0, 1.0], &square[..2]));
    }

    #[test]
    fn edits_are_undone_and_redone() {
        let mut labels = vec![1, 1, 2, 2, 0, 0];
        let mut history = History::default();
        assert!(assign(&mut labels, &[0, 1], 1).is_none(), "nothing changes");
        history.push(assign(&mut labels, &[1, 2, 4], 3).unwrap());
        assert_eq!(labels, [1, 3, 3, 2, 3, 0]);
        history.push(assign(&mut labels, &[1, 2, 4], 2).unwrap());
        assert_eq!(labels, [1, 2, 2, 2, 2, 0]);
        assert_eq!(next_id(&labels), 3);
        assert_eq!(next_id(&[NOISE, UNASSIGNED]), 1, "noise is not a tree");
        assert!(history.undo(&mut labels) && history.undo(&mut labels) && !history.undo(&mut labels));
        assert_eq!(labels, [1, 1, 2, 2, 0, 0]);
        assert!(history.redo(&mut labels));
        assert_eq!(labels, [1, 3, 3, 2, 3, 0]);
        // A new change after an undo forgets what was undone.
        history.push(assign(&mut labels, &[5], 9).unwrap());
        assert!(!history.can_redo() && history.len() == 2);
        assert_eq!(next_id(&[]), 1);
    }

    #[test]
    fn a_lasso_takes_the_points_under_it() {
        // Two columns of points, 4 m apart, and a camera looking from the south.
        let xyz: Vec<Point> = (0..40).map(|i| [if i < 20 { 0.0 } else { 4.0 }, 0.0, (i % 20) as f64 * 0.5]).collect();
        let labels: Vec<i32> = (0..40).map(|i| if i < 20 { 1 } else { 0 }).collect();
        let mut cam = Camera::default();
        cam.side(270.0);
        cam.fit([0.0, 0.0, 0.0], [4.0, 0.0, 10.0]);
        let size = [800.0, 600.0];
        let vp = cam.view(size[0] / size[1]).view_proj;
        let (left, _) = cam.to_screen([0.0, 0.0, 5.0], size).unwrap();
        let around_left = [[left[0] - 30.0, 0.0], [left[0] + 30.0, 0.0], [left[0] + 30.0, 600.0], [left[0] - 30.0, 600.0]];
        let hit = lasso(&xyz, &labels, [0.0; 3], &vp, size, &around_left, None, None);
        assert_eq!(hit, (0..20).collect::<Vec<u32>>());
        assert!(lasso(&xyz, &labels, [0.0; 3], &vp, size, &around_left, None, Some(0)).is_empty());
        let everything = [[0.0, 0.0], [800.0, 0.0], [800.0, 600.0], [0.0, 600.0]];
        assert_eq!(lasso(&xyz, &labels, [0.0; 3], &vp, size, &everything, None, Some(0)).len(), 20);
        assert_eq!(lasso(&xyz, &labels, [0.0; 3], &vp, size, &everything, None, Some(1)).len(), 20);
        let shown: Vec<bool> = labels.iter().map(|l| *l == 1).collect();
        assert_eq!(lasso(&xyz, &labels, [0.0; 3], &vp, size, &everything, Some(&shown), None), (0..20).collect::<Vec<u32>>(), "only what is on display");
    }

    /// Three stems in a row 2 m apart, each a column of points 5 cm apart,
    /// the middle one with a branch reaching 0.3 m short of the third, and a
    /// scatter of unassigned points on the ground.
    fn row_of_trees() -> (Vec<Point>, Vec<i32>) {
        let (mut xyz, mut labels) = (Vec::new(), Vec::new());
        for tree in 0..3 {
            for k in 0..200 {
                xyz.push([tree as f64 * 2.0, 0.0, k as f64 * 0.05]);
                labels.push(tree + 1);
            }
        }
        for k in 0..=34 {
            xyz.push([2.0 + k as f64 * 0.05, 0.0, 6.0]);
            labels.push(2);
        }
        for k in 0..100 {
            xyz.push([-1.0 + k as f64 * 0.06, 0.5, 0.0]);
            labels.push(UNASSIGNED);
        }
        (xyz, labels)
    }

    #[test]
    fn a_click_takes_the_connected_patch() {
        let (mut xyz, mut labels) = row_of_trees();
        assert!((point_spacing(&xyz) - 0.05).abs() < 0.011, "{}", point_spacing(&xyz));
        // A second piece of tree 1, 0.3 m above the first.
        for k in 0..50 {
            xyz.push([0.0, 0.0, 10.25 + k as f64 * 0.05]);
            labels.push(1);
        }
        let stem = connected_patch(&xyz, &labels, None, 10, 0.051);
        assert_eq!(stem, (0..200).collect::<Vec<u32>>(), "the gap of 0.3 m is not bridged, and other trees are left alone");
        assert_eq!(connected_patch(&xyz, &labels, None, 10, 0.4).len(), 250, "a looser gap takes the piece above too");
        let shown: Vec<bool> = xyz.iter().map(|p| p[2] < 5.0).collect();
        assert_eq!(connected_patch(&xyz, &labels, Some(&shown), 10, 0.4).len(), 100, "only what is on display");
        assert_eq!(connected_patch(&xyz, &labels, Some(&shown), 150, 0.4), [150], "a hidden point joins nothing");

        // Past 20 000 points the search runs over voxels: two slabs of a
        // dense tree 0.5 m apart stay apart at a gap of 0.3 m and join at 0.6 m.
        let mut dense = Vec::new();
        for slab in 0..2 {
            for i in 0..110 {
                for j in 0..110 {
                    dense.push([i as f64 * 0.02, j as f64 * 0.02, slab as f64 * 0.5]);
                }
            }
        }
        let one = vec![1; dense.len()];
        assert_eq!(connected_patch(&dense, &one, None, 0, 0.3).len(), 110 * 110);
        assert_eq!(connected_patch(&dense, &one, None, 0, 0.6).len(), 2 * 110 * 110);
    }

    #[test]
    fn a_tree_is_reviewed_with_its_neighbours() {
        let (xyz, labels) = row_of_trees();
        let mut review = Review::new(&xyz, &labels);
        assert_eq!(review.queue(), [1, 2, 3]);
        review.set_current(&xyz, &labels, 2);
        // The branch of tree 2 comes within 0.3 m of tree 3; tree 1 is 2 m away.
        assert_eq!(review.neighbours.iter().map(|n| n.0).collect::<Vec<_>>(), [3]);
        assert!((review.neighbours[0].1 - 0.3).abs() < 0.03, "{:?}", review.neighbours);
        let on = |r: &Review, label: i32| labels.iter().zip(&r.shown).filter(|(l, s)| **l == label && **s).count();
        assert_eq!((on(&review, 1), on(&review, 2), on(&review, 3)), (0, 235, 200));
        assert!(on(&review, 0) > 0 && on(&review, 0) < 100, "the unassigned points near the loaded trees");
        review.show_rest = false;
        review.hidden.insert(3);
        review.show(&xyz, &labels);
        assert_eq!((on(&review, 0), on(&review, 3)), (0, 0));
        review.hidden.clear();
        review.slab = Slab { axis: 2, lo: 5.52, hi: 6.48 };
        review.slab_on = true;
        review.show(&xyz, &labels);
        assert_eq!(on(&review, 2), 35 + 19, "the branch and the stem where it leaves it");
        review.reach = 2.5;
        review.set_current(&xyz, &labels, 2);
        assert_eq!(review.neighbours.iter().map(|n| n.0).collect::<Vec<_>>(), [3, 1], "nearest first");
        assert!(!review.slab_on, "a new tree starts with the whole of it");

        // Done trees are passed over: the nearest neighbour first, then the queue.
        assert_eq!(review.next_unfinished(), Some(3));
        review.done.insert(3);
        assert_eq!(review.next_unfinished(), Some(1));
        review.done.extend([1, 2]);
        assert_eq!(review.next_unfinished(), None);
        assert_eq!((review.step(1), review.step(-1)), (Some(3), Some(1)));

        // Tree 2 loses all its points: it leaves the queue and the review has no current tree.
        let mut labels = labels;
        let all: Vec<u32> = review.members[&2].clone();
        assign(&mut labels, &all, NOISE).unwrap();
        review.relabelled(&xyz, &labels);
        assert_eq!((review.current, review.queue()), (0, vec![1, 3]));
        assert!(!review.done.contains(&2));
    }

    #[test]
    fn trees_follow_the_labels() {
        // A ring of points round (5, 5) from the ground to 10 m, and a tree record for label 1 elsewhere.
        let mut xyz: Vec<Point> = Vec::new();
        for k in 0..400 {
            let a = k as f64 * 0.37;
            xyz.push([5.0 + 0.2 * a.cos(), 5.0 + 0.2 * a.sin(), k as f64 * 0.025]);
        }
        let heights: Vec<f64> = xyz.iter().map(|p| p[2]).collect();
        let old = vec![Tree { tree_id: 1, x: 0.0, y: 0.0, dbh: 0.3, height: 5.0, n_points: 10, inlier_fraction: 1.0, n_slices: 5, rmse: 0.0, lean_deg: 0.0, quality: 1.0 }];
        // Every point belongs to the new tree 2: tree 1 has none left.
        let trees = refresh_trees(&xyz, Some(&heights), &vec![2; 400], &old);
        assert_eq!(trees.len(), 1);
        let t = &trees[0];
        assert_eq!((t.tree_id, t.n_points), (2, 400));
        assert!((t.x - 5.0).abs() < 0.02 && (t.y - 5.0).abs() < 0.02, "{t:?}");
        assert!((t.dbh - 0.4).abs() < 0.02 && (t.height - 9.975).abs() < 1e-9, "{t:?}");
        // Half the points back to tree 1: it keeps its stem record and takes its height afresh.
        let labels: Vec<i32> = (0..400).map(|i| if i < 200 { 1 } else { 2 }).collect();
        let trees = refresh_trees(&xyz, Some(&heights), &labels, &old);
        assert_eq!(trees.iter().map(|t| t.tree_id).collect::<Vec<_>>(), [1, 2]);
        assert_eq!((trees[0].x, trees[0].dbh, trees[0].n_points), (0.0, 0.3, 200));
        assert!((trees[0].height - 4.975).abs() < 1e-9);
        assert!(refresh_trees(&xyz, None, &vec![0; 400], &old).is_empty());
    }
}
