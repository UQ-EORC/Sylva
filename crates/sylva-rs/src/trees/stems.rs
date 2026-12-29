// Sylva: LiDAR processing for forest ecology and remote sensing research.
// Copyright (C) 2026 Tim Devereux, The University of Queensland.
// Free software under the GNU General Public License v3.0 or later;
// see the LICENSE file. There is no warranty, to the extent permitted by law.
//! Multi-slice stem detection.
//!
//! Bottom-up: the stem band (1–5 m above ground)
//! is cut into horizontal layers; each layer is clustered in 2-D and circles
//! are fitted by RANSAC (Fischler & Bolles 1981) with an angular-coverage check; circles are linked
//! across layers into stem chains, which must span at least `min_slices`
//! layers and lean less than `max_lean_deg`. A branch, a shrub or a foliage
//! clump rarely produces consistent circles in three or more layers, which
//! is what makes this robust where a single thick slice is not.

use std::collections::HashMap;

use rayon::prelude::*;

use crate::filters::Rng;
use crate::trees::Tree;
use crate::Point;

/// Settings of [`detect_stems`]: the stem band and its layers, the 2-D clustering, the RANSAC circle fits
/// and how circles are linked into stems. The coregistration-mode flags reproduce the stem maps of the coregistration pipeline.
#[derive(Debug, Clone)]
pub struct StemParams {
    /// Bottom of the stem search band (m above ground).
    pub slice_min: f64,
    /// Top of the band.
    pub slice_max: f64,
    /// Height of each layer.
    pub slice_thickness: f64,
    /// Vertical spacing between layer centres.
    pub slice_step: f64,
    /// Height at which positions and DBH are reported.
    pub reference_height: f64,
    /// Smallest circle radius accepted (m), for a layer's circle and for half the DBH.
    pub min_radius: f64,
    /// Largest circle radius accepted (m), for a layer's circle and for half the DBH.
    pub max_radius: f64,
    /// 2-D grid cell for connected-component clustering (about half the smallest stem radius).
    pub cluster_cell: f64,
    /// Clusters with fewer points than this are dropped (count).
    pub min_cluster_points: usize,
    /// Clusters wider than this cannot be a single stem.
    pub max_cluster_extent: f64,
    /// Three-point circle hypotheses drawn per RANSAC fit (count).
    pub ransac_iterations: usize,
    /// Inlier band around a hypothesised circle (m).
    pub ransac_tolerance: f64,
    /// Split merged clusters (stem + neighbour) into up to this many circles.
    pub max_circles_per_cluster: usize,
    /// Fewest inliers a circle may have (count); a cluster with fewer points left is not fitted.
    pub min_circle_inliers: usize,
    /// Fraction of the circumference that must be observed (a single scan sees ~0.5).
    pub min_coverage: f64,
    /// Longest contiguous arc (degrees) the inliers must cover; 0 disables.
    /// The arc runs from point to point while neighbours are within 15
    /// degrees of each other, or within the wider gap a sparsely sampled
    /// circle's point count explains (at most 35 degrees). A high value
    /// rejects short arcs on merged multi-scan plots, and with them the
    /// stems seen from one side only.
    pub min_arc_deg: f64,
    /// Largest RMS radial residual of its inliers a circle may have (m).
    pub max_circle_rmse: f64,
    /// Max lateral offset between consecutive layers.
    pub link_radius: f64,
    /// Max relative radius change between layers.
    pub link_radius_ratio: f64,
    /// Fewest layers a chain of linked circles must span to count as a stem (count).
    pub min_slices: usize,
    /// Largest lean of the fitted stem axis from vertical (degrees).
    pub max_lean_deg: f64,
    /// Absolute radius tolerance for linking (so 5 cm saplings can still link).
    pub link_radius_abs: f64,
    /// Keep only stem-like band points before slicing: locally planar surface
    /// patches with a near-horizontal normal (stem surface), which removes foliage and
    /// horizontal branches that bridge neighbouring stems into one cluster.
    pub prefilter: bool,
    /// Neighbours per point for the prefilter's local PCA (count).
    pub prefilter_k: usize,
    /// Max |normal_z| for a point to count as stem surface.
    pub prefilter_max_nz: f64,
    /// Max surface variation `l1 / (l1 + l2 + l3)` (0 = perfect plane).
    pub prefilter_max_variation: f64,
    /// Seed of the RANSAC random stream: one stream from it with `shared_rng`, otherwise `seed + layer` per layer.
    pub seed: u64,
    /// RANSAC adaptive stop granularity: the stop is checked before every
    /// block of this many hypotheses (coregistration mode scores 32 at a time); 0 checks
    /// before every hypothesis.
    pub ransac_block: usize,
    /// Draw all `ransac_iterations` triples up front, keep only the distinct,
    /// non-collinear ones whose circle radius is in range, and count only
    /// those as tried (coregistration mode). Otherwise triples are drawn one at a time
    /// and every distinct triple counts as tried.
    pub ransac_presample: bool,
    /// Re-cluster clusters wider than `max_cluster_extent` with half the cell
    /// and keep the stem-sized pieces; false skips them (coregistration mode).
    pub recluster_wide: bool,
    /// Grid each layer from its own xy minimum and order clusters (and the
    /// points in them) as `scipy.ndimage.label` does: by first cell in
    /// row-major (y, x) order, points by index (coregistration mode). Otherwise an
    /// absolute `floor(p / cell)` grid in (x, y) order.
    pub cluster_grid_at_slice_min: bool,
    /// Include points at exactly `slice_max + thickness / 2` in the band (coregistration mode).
    pub band_top_inclusive: bool,
    /// One random stream shared by all layers in order (coregistration mode: the
    /// layers are clustered in parallel and fitted one after the other);
    /// otherwise each layer gets `seed + layer` and layers run in parallel.
    pub shared_rng: bool,
    /// The DBH taper is a least-squares line whose squared residuals are
    /// weighted by `n_inliers^power`. 1.0 (the default) weights each slice by
    /// its inlier count, as `np.polyfit(w=sqrt(n))` does (polyfit weights the
    /// unsquared residuals).
    pub taper_weight_power: f64,
    /// Clouds with fewer points find no stems (coregistration mode: 100).
    pub min_total_points: usize,
    /// Give every cluster its own random stream, seeded from `seed`, the
    /// layer height and the cluster's first grid cell, instead of one stream
    /// running through all the clusters of a layer. A stem's circles then
    /// depend only on the points around it, so that a cloud processed in
    /// tiles finds the same stems as the whole cloud.
    pub cluster_seeds: bool,
    /// Largest share of the points at a stem's circles that may lie inside
    /// them (0-1); 1 (the default) turns the test off. A laser does not see
    /// into a solid stem, so the points of a layer at a real stem lie on its
    /// circle and few lie within it, while a circle fitted through a shrub or
    /// a clump of foliage has points all the way across. The share is counted
    /// per circle ([`CircleFit::interior`]) on every point of the layer,
    /// before the prefilter, and a stem is judged by the median over its
    /// circles, so that one layer crossed by a branch does not fail it. A
    /// circle that is full of points is not a stem's outline, but it may be
    /// the only candidate standing on a real tree (a wide circle through its
    /// low branches), which is why the test is off unless asked for.
    pub max_interior: f64,
}

impl Default for StemParams {
    fn default() -> Self {
        StemParams {
            slice_min: 1.0,
            slice_max: 5.0,
            slice_thickness: 0.3,
            slice_step: 0.25,
            reference_height: 1.3,
            min_radius: 0.015,
            max_radius: 0.75,
            cluster_cell: 0.06,
            min_cluster_points: 12,
            max_cluster_extent: 2.0,
            ransac_iterations: 120,
            ransac_tolerance: 0.02,
            max_circles_per_cluster: 3,
            min_circle_inliers: 10,
            min_coverage: 0.12,
            min_arc_deg: 0.0,
            max_circle_rmse: 0.02,
            link_radius: 0.2,
            link_radius_ratio: 0.45,
            min_slices: 3,
            max_lean_deg: 25.0,
            link_radius_abs: 0.02,
            prefilter: true,
            prefilter_k: 16,
            prefilter_max_nz: 0.6,
            prefilter_max_variation: 0.15,
            seed: 0,
            ransac_block: 0,
            ransac_presample: false,
            recluster_wide: true,
            cluster_grid_at_slice_min: false,
            band_top_inclusive: false,
            shared_rng: false,
            taper_weight_power: 1.0,
            min_total_points: 0,
            cluster_seeds: false,
            max_interior: 1.0,
        }
    }
}

impl StemParams {
    /// The detector settings used for coregistration stem maps (the
    /// coregistration mode): 0.4 m slice spacing, radii from 2.5 to 60 cm, no
    /// prefilter, over-wide clusters skipped, RANSAC triples presampled and
    /// scored in blocks of 32, each layer gridded from its own minimum, and
    /// one random stream shared by all layers in order.
    pub fn coreg() -> Self {
        StemParams {
            slice_min: 1.0,
            slice_max: 5.0,
            slice_thickness: 0.3,
            slice_step: 0.4,
            reference_height: 1.3,
            min_radius: 0.025,
            max_radius: 0.60,
            cluster_cell: 0.06,
            min_cluster_points: 12,
            max_cluster_extent: 2.0,
            ransac_iterations: 120,
            ransac_tolerance: 0.02,
            max_circles_per_cluster: 3,
            min_circle_inliers: 10,
            min_coverage: 0.12,
            min_arc_deg: 0.0,
            max_circle_rmse: 0.02,
            link_radius: 0.20,
            link_radius_ratio: 0.45,
            min_slices: 3,
            max_lean_deg: 25.0,
            link_radius_abs: 0.0,
            prefilter: false,
            prefilter_k: 16,
            prefilter_max_nz: 0.6,
            prefilter_max_variation: 0.15,
            seed: 0,
            ransac_block: 32,
            ransac_presample: true,
            recluster_wide: false,
            cluster_grid_at_slice_min: true,
            band_top_inclusive: true,
            shared_rng: true,
            taper_weight_power: 1.0,
            min_total_points: 100,
            cluster_seeds: false,
            max_interior: 1.0,
        }
    }
}

/// A circle fitted to one layer.
#[derive(Debug, Clone, Copy)]
pub struct CircleFit {
    /// Circle centre x (m, cloud frame).
    pub x: f64,
    /// Circle centre y (m, cloud frame).
    pub y: f64,
    /// Fitted radius (m).
    pub radius: f64,
    /// Height above ground of the layer's centre (m).
    pub height: f64,
    /// Points within `ransac_tolerance` of the circle (count).
    pub n_inliers: usize,
    /// RMS radial residual of the inliers (m).
    pub rmse: f64,
    /// Fraction of the 36 angular bins around the centre that the inliers occupy (0-1).
    pub coverage: f64,
    /// Share of the layer's points at this circle that lie inside it (0-1):
    /// the points nearer the centre than `radius - ransac_tolerance`, over
    /// those and the points within `ransac_tolerance` of the circle. Counted
    /// on every point of the layer, before the prefilter; points outside the
    /// circle are left out. NaN when `max_interior` is 1 (not counted).
    pub interior: f64,
}

/// Edge of the cells of a [`LayerGrid`] (m).
const LAYER_CELL: f64 = 0.25;

/// Every point of one layer on a square grid, for counting the points on and
/// inside a circle without passing over the whole layer.
struct LayerGrid {
    cells: HashMap<(i64, i64), Vec<[f64; 2]>>,
}

impl LayerGrid {
    fn new(xy: impl Iterator<Item = [f64; 2]>) -> Self {
        let mut cells: HashMap<(i64, i64), Vec<[f64; 2]>> = HashMap::new();
        for q in xy {
            cells.entry(((q[0] / LAYER_CELL).floor() as i64, (q[1] / LAYER_CELL).floor() as i64)).or_default().push(q);
        }
        LayerGrid { cells }
    }

    /// The interior share of a circle ([`CircleFit::interior`]): of the
    /// points on the ring within `tol` of the circle or inside that ring,
    /// the share inside. 0 for a circle with no point on or in it.
    fn interior(&self, cx: f64, cy: f64, r: f64, tol: f64) -> f64 {
        let reach = r + tol;
        let cell = |v: f64| (v / LAYER_CELL).floor() as i64;
        let (mut ring, mut inside) = (0usize, 0usize);
        for i in cell(cx - reach)..=cell(cx + reach) {
            for j in cell(cy - reach)..=cell(cy + reach) {
                let Some(points) = self.cells.get(&(i, j)) else { continue };
                for q in points {
                    let d = (q[0] - cx).hypot(q[1] - cy);
                    if d < r - tol {
                        inside += 1;
                    } else if d < reach {
                        ring += 1;
                    }
                }
            }
        }
        if ring + inside == 0 { 0.0 } else { inside as f64 / (ring + inside) as f64 }
    }
}

fn circumcircle(a: [f64; 2], b: [f64; 2], c: [f64; 2]) -> Option<(f64, f64, f64)> {
    let d = 2.0 * (a[0] * (b[1] - c[1]) + b[0] * (c[1] - a[1]) + c[0] * (a[1] - b[1]));
    if d.abs() < 1e-12 {
        return None;
    }
    let (s1, s2, s3) = (a[0] * a[0] + a[1] * a[1], b[0] * b[0] + b[1] * b[1], c[0] * c[0] + c[1] * c[1]);
    let cx = (s1 * (b[1] - c[1]) + s2 * (c[1] - a[1]) + s3 * (a[1] - b[1])) / d;
    let cy = (s1 * (c[0] - b[0]) + s2 * (a[0] - c[0]) + s3 * (b[0] - a[0])) / d;
    Some((cx, cy, (a[0] - cx).hypot(a[1] - cy)))
}

/// Kåsa (1976) fit about the centroid followed by Gauss–Newton geometric
/// refinement.
pub(crate) fn fit_circle_refined(xy: &[[f64; 2]]) -> Option<(f64, f64, f64)> {
    let n = xy.len() as f64;
    if xy.len() < 3 {
        return None;
    }
    let mx = xy.iter().map(|p| p[0]).sum::<f64>() / n;
    let my = xy.iter().map(|p| p[1]).sum::<f64>() / n;
    let mut ata = nalgebra::Matrix3::<f64>::zeros();
    let mut atb = nalgebra::Vector3::<f64>::zeros();
    for p in xy {
        let (px, py) = (p[0] - mx, p[1] - my);
        let row = nalgebra::Vector3::new(2.0 * px, 2.0 * py, 1.0);
        ata += row * row.transpose();
        atb += row * (px * px + py * py);
    }
    let s = ata.lu().solve(&atb)?;
    let r2 = s[2] + s[0] * s[0] + s[1] * s[1];
    if !r2.is_finite() || r2 <= 0.0 {
        return None;
    }
    let (mut cx, mut cy, mut r) = (s[0], s[1], r2.sqrt());
    for _ in 0..8 {
        let mut jtj = nalgebra::Matrix3::<f64>::zeros();
        let mut jtr = nalgebra::Vector3::<f64>::zeros();
        for p in xy {
            let dx = p[0] - mx - cx;
            let dy = p[1] - my - cy;
            let d = dx.hypot(dy).max(1e-9);
            let res = d - r;
            let j = nalgebra::Vector3::new(-dx / d, -dy / d, -1.0);
            jtj += j * j.transpose();
            jtr += j * res;
        }
        let Some(step) = jtj.lu().solve(&(-jtr)) else { break };
        cx += step[0];
        cy += step[1];
        r += step[2];
        if r <= 0.0 {
            return None;
        }
        if step.norm() < 1e-9 {
            break;
        }
    }
    Some((cx + mx, cy + my, r))
}

/// What a point at either end of an arc adds to it (degrees): a point stands
/// for a sector of the circle, half of it on either side.
const SECTOR: f64 = 10.0;
/// Widest gap between neighbouring points that an arc runs across (degrees).
pub(crate) const ARC_GAP: f64 = 15.0;
/// Widest gap [`sampled_arc`] lets a sparse arc run across (degrees).
const ARC_GAP_SPARSE: f64 = 35.0;

/// Share of the 36 ten-degree bins about `(cx, cy)` that hold a point: the
/// coverage of the stem detector, as its Python predecessor measured it.
fn bin_coverage(xy: &[[f64; 2]], cx: f64, cy: f64) -> f64 {
    const BINS: usize = 36;
    let mut seen = [false; BINS];
    for p in xy {
        let a = (p[1] - cy).atan2(p[0] - cx);
        seen[(((a + std::f64::consts::PI) / std::f64::consts::TAU) * BINS as f64) as usize % BINS] = true;
    }
    seen.iter().filter(|&&s| s).count() as f64 / BINS as f64
}

/// The gaps between points that are neighbours in angle about `(cx, cy)`,
/// in degrees, in order round the circle (the last one closes it).
fn angular_gaps(xy: &[[f64; 2]], cx: f64, cy: f64) -> Vec<f64> {
    let mut a: Vec<f64> = xy.iter().map(|p| (p[1] - cy).atan2(p[0] - cx).to_degrees()).collect();
    a.sort_by(|x, y| x.partial_cmp(y).unwrap());
    (0..a.len()).map(|i| if i + 1 < a.len() { a[i + 1] - a[i] } else { a[0] + 360.0 - a[i] }).collect()
}

/// The longest arc, in degrees, for the gaps of [`angular_gaps`]: it runs
/// from point to point while neighbours are no more than `max_gap` apart,
/// and counts the half sector beyond the point at either end. Unlike a run
/// of occupied bins it does not depend on where a grid of bins would fall.
fn longest_arc(gaps: &[f64], max_gap: f64) -> f64 {
    let n = gaps.len();
    if n == 0 {
        return 0.0;
    }
    let Some(first_break) = gaps.iter().position(|&g| g > max_gap) else {
        return 360.0;
    };
    let (mut best, mut run) = (0.0f64, 0.0f64);
    for k in 1..=n {
        let g = gaps[(first_break + k) % n];
        if g > max_gap {
            best = best.max(run);
            run = 0.0;
        } else {
            run += g;
        }
    }
    (best + SECTOR).min(360.0)
}

/// `(share of ten-degree bins occupied, longest arc in degrees)` about
/// `(cx, cy)`: the arc runs from point to point while neighbours are no more
/// than 15 degrees apart (see [`longest_arc`]).
pub(crate) fn angular_coverage(xy: &[[f64; 2]], cx: f64, cy: f64) -> (f64, f64) {
    (bin_coverage(xy, cx, cy), longest_arc(&angular_gaps(xy, cx, cy), ARC_GAP))
}

/// The longest arc about `(cx, cy)`, in degrees, measured from its first
/// point to its last (neighbours no more than 15 degrees apart) without the
/// half sectors beyond them: the arc of a densely sampled section, as the
/// cylinder models test it.
pub(crate) fn angular_extent(xy: &[[f64; 2]], cx: f64, cy: f64) -> f64 {
    let (_, arc) = angular_coverage(xy, cx, cy);
    if arc >= 360.0 { 360.0 } else { (arc - SECTOR).max(0.0) }
}

/// [`angular_coverage`] for a circle whose points may be sparse: the arc
/// runs across the gaps that the sampling itself accounts for.
///
/// Points scattered along an arc at a mean spacing `d` leave gaps that are
/// exponentially distributed, so the median gap is `d ln 2` and one of `n`
/// gaps is wider than `G` with probability `exp(-G / d)`. The arc is carried
/// over gaps up to the `G` for which a wider chance gap is expected fewer
/// than once in twenty circles (`n exp(-G / d) <= 0.05`), no less than the 15
/// degrees of the plain test and no more than 35. A densely sampled circle
/// gets the plain test.
fn sampled_arc(xy: &[[f64; 2]], cx: f64, cy: f64) -> (f64, f64) {
    let gaps = angular_gaps(xy, cx, cy);
    if gaps.is_empty() {
        return (0.0, 0.0);
    }
    let mut sorted = gaps.clone();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let spacing = sorted[sorted.len() / 2] / std::f64::consts::LN_2;
    let reach = (spacing * (20.0 * gaps.len() as f64).ln()).clamp(ARC_GAP, ARC_GAP_SPARSE);
    (bin_coverage(xy, cx, cy), longest_arc(&gaps, reach))
}

/// The points within a tolerance of a circle.
///
/// Most points of a cluster are far from most of the circles tried, and the
/// square of their distance from the centre shows it. Only those it leaves
/// have their distance taken with `hypot`, which decides: the squares are
/// compared with a margin far wider than their rounding, so that the points
/// found and their residuals are those of `hypot` alone, to the last bit.
struct Ring {
    cx: f64,
    cy: f64,
    r: f64,
    tolerance: f64,
    /// Squares of the distances between which a point may be on the circle.
    from: f64,
    to: f64,
}

impl Ring {
    fn new(cx: f64, cy: f64, r: f64, tolerance: f64) -> Ring {
        const MARGIN: f64 = 1e-9;
        let (inner, outer) = (r - tolerance, r + tolerance);
        let from = if inner > 0.0 { inner * inner * (1.0 - MARGIN) } else { f64::NEG_INFINITY };
        Ring { cx, cy, r, tolerance, from, to: outer * outer * (1.0 + MARGIN) }
    }

    /// How far a point is from the circle, if that is less than the tolerance.
    #[inline]
    fn residual(&self, q: &[f64; 2]) -> Option<f64> {
        let (dx, dy) = (q[0] - self.cx, q[1] - self.cy);
        let square = dx * dx + dy * dy;
        if !(square >= self.from && square <= self.to) {
            return None;
        }
        let res = (dx.hypot(dy) - self.r).abs();
        (res < self.tolerance).then_some(res)
    }
}

/// Point-to-circle distances from which it pays to share a block of circles
/// among the threads.
const SIDE_BY_SIDE: usize = 1 << 15;

/// RANSAC circle scored by (`inliers * (1 - mean_residual / tol)`)
/// and adaptive stopping. Returns `(cx, cy, r, inlier mask)`.
pub(crate) fn ransac_circle(xy: &[[f64; 2]], p: &StemParams, rng: &mut Rng) -> Option<(f64, f64, f64, Vec<bool>)> {
    let n = xy.len();
    if n < 3 {
        return None;
    }
    let mut best_score = 0.0;
    let mut best_count = 0usize;
    let mut best = (0.0, 0.0, 0.0);
    let mut tried = 0usize;
    // Adaptive stop: once a hypothesis explains a large share of the
    // cluster, more sampling is very unlikely to find a better one.
    let stop = |best_count: usize, tried: usize| {
        if best_count < 3 {
            return false;
        }
        let ratio = best_count as f64 / n as f64;
        ratio > 0.99 || tried as f64 >= (1e-3f64).ln() / (1.0 - ratio.powi(3)).max(1e-12).ln()
    };
    // The points near a circle, and the sum of their distances from it.
    let near = |&(cx, cy, r): &(f64, f64, f64)| {
        let ring = Ring::new(cx, cy, r, p.ransac_tolerance);
        let mut count = 0usize;
        let mut total = 0.0;
        for q in xy {
            if let Some(res) = ring.residual(q) {
                count += 1;
                total += res;
            }
        }
        (count, total)
    };
    let consider = |(cx, cy, r): (f64, f64, f64), (count, total): (usize, f64), best_score: &mut f64, best_count: &mut usize, best: &mut (f64, f64, f64)| {
        if count < 3 {
            return;
        }
        let score = count as f64 * (1.0 - total / count as f64 / p.ransac_tolerance);
        if score > *best_score {
            *best_score = score;
            *best_count = count;
            *best = (cx, cy, r);
        }
    };
    let block = p.ransac_block.max(1);
    if p.ransac_presample {
        // Every triple is drawn first; only valid circles are candidates.
        let triples: Vec<(usize, usize, usize)> = (0..p.ransac_iterations).map(|_| (rng.below(n), rng.below(n), rng.below(n))).collect();
        let candidates: Vec<(f64, f64, f64)> = triples
            .into_iter()
            .filter(|&(i, j, k)| i != j && j != k && i != k)
            .filter_map(|(i, j, k)| circumcircle(xy[i], xy[j], xy[k]))
            .filter(|&(_, _, r)| r >= p.min_radius && r <= p.max_radius)
            .collect();
        for chunk in candidates.chunks(block) {
            if stop(best_count, tried) {
                break;
            }
            tried += chunk.len();
            // The circles of a block are weighed side by side where the
            // cluster is large, and compared in their order either way.
            let weighed: Vec<(usize, f64)> = if chunk.len() * n >= SIDE_BY_SIDE { chunk.par_iter().map(near).collect() } else { chunk.iter().map(near).collect() };
            for (&circle, found) in chunk.iter().zip(weighed) {
                consider(circle, found, &mut best_score, &mut best_count, &mut best);
            }
        }
    } else {
        for _ in 0..p.ransac_iterations {
            if tried.is_multiple_of(block) && stop(best_count, tried) {
                break;
            }
            let (i, j, k) = (rng.below(n), rng.below(n), rng.below(n));
            if i == j || j == k || i == k {
                continue;
            }
            tried += 1;
            let Some((cx, cy, r)) = circumcircle(xy[i], xy[j], xy[k]) else { continue };
            if r < p.min_radius || r > p.max_radius {
                continue;
            }
            consider((cx, cy, r), near(&(cx, cy, r)), &mut best_score, &mut best_count, &mut best);
        }
    }
    if best_score <= 0.0 {
        return None;
    }
    let (mut cx, mut cy, mut r) = best;
    let on = |cx: f64, cy: f64, r: f64| -> Vec<bool> {
        let ring = Ring::new(cx, cy, r, p.ransac_tolerance);
        xy.iter().map(|q| ring.residual(q).is_some()).collect()
    };
    let mut mask = on(cx, cy, r);
    for _ in 0..3 {
        let pts: Vec<[f64; 2]> = xy.iter().zip(&mask).filter(|(_, &m)| m).map(|(q, _)| *q).collect();
        if pts.len() < 3 {
            break;
        }
        let (ncx, ncy, nr) = fit_circle_refined(&pts)?;
        if nr < p.min_radius || nr > p.max_radius {
            return None;
        }
        cx = ncx;
        cy = ncy;
        r = nr;
        let new_mask = on(cx, cy, r);
        let cnt = new_mask.iter().filter(|&&m| m).count();
        if cnt < 3 || new_mask == mask {
            if cnt >= 3 {
                mask = new_mask;
            }
            break;
        }
        mask = new_mask;
    }
    Some((cx, cy, r, mask))
}

/// Connected components on a 2-D occupancy grid (8-connectivity).
fn cluster_2d(xy: &[[f64; 2]], cell: f64, min_points: usize) -> Vec<Vec<usize>> {
    if xy.is_empty() {
        return Vec::new();
    }
    let mut cells: HashMap<(i64, i64), Vec<usize>> = HashMap::new();
    for (i, p) in xy.iter().enumerate() {
        cells.entry(((p[0] / cell).floor() as i64, (p[1] / cell).floor() as i64)).or_default().push(i);
    }
    let mut label: HashMap<(i64, i64), usize> = HashMap::new();
    let mut clusters: Vec<Vec<usize>> = Vec::new();
    let mut stack = Vec::new();
    // Deterministic traversal order (HashMap iteration is randomised), so the
    // RANSAC sampling sequence -- and therefore the result -- is reproducible.
    let mut keys: Vec<(i64, i64)> = cells.keys().copied().collect();
    keys.sort_unstable();
    for start in keys {
        if label.contains_key(&start) {
            continue;
        }
        let id = clusters.len();
        clusters.push(Vec::new());
        label.insert(start, id);
        stack.push(start);
        while let Some(c) = stack.pop() {
            clusters[id].extend_from_slice(&cells[&c]);
            for di in -1..=1 {
                for dj in -1..=1 {
                    let nb = (c.0 + di, c.1 + dj);
                    if (di != 0 || dj != 0) && cells.contains_key(&nb) && !label.contains_key(&nb) {
                        label.insert(nb, id);
                        stack.push(nb);
                    }
                }
            }
        }
    }
    clusters.retain(|c| c.len() >= min_points);
    clusters
}

/// Connected components (8-connectivity) in a fixed order: the grid starts at the points' xy minimum, components come in the
/// order `scipy.ndimage.label` numbers them (first cell in row-major (y, x)
/// order) and the points of each component in index order.
fn cluster_2d_raster(xy: &[[f64; 2]], cell: f64, min_points: usize) -> Vec<Vec<usize>> {
    if xy.is_empty() {
        return Vec::new();
    }
    let lo = [xy.iter().map(|q| q[0]).fold(f64::INFINITY, f64::min), xy.iter().map(|q| q[1]).fold(f64::INFINITY, f64::min)];
    let mut cells: HashMap<(i64, i64), Vec<usize>> = HashMap::new();
    for (i, q) in xy.iter().enumerate() {
        // (row, column) = (y, x), truncated as numpy's astype(int64) does.
        cells.entry((((q[1] - lo[1]) / cell) as i64, ((q[0] - lo[0]) / cell) as i64)).or_default().push(i);
    }
    let mut keys: Vec<(i64, i64)> = cells.keys().copied().collect();
    keys.sort_unstable();
    let mut seen: std::collections::HashSet<(i64, i64)> = std::collections::HashSet::new();
    let mut clusters: Vec<Vec<usize>> = Vec::new();
    let mut stack = Vec::new();
    for start in keys {
        if !seen.insert(start) {
            continue;
        }
        let mut members = Vec::new();
        stack.push(start);
        while let Some(c) = stack.pop() {
            members.extend_from_slice(&cells[&c]);
            for di in -1..=1 {
                for dj in -1..=1 {
                    let nb = (c.0 + di, c.1 + dj);
                    if (di != 0 || dj != 0) && cells.contains_key(&nb) && seen.insert(nb) {
                        stack.push(nb);
                    }
                }
            }
        }
        if members.len() >= min_points {
            members.sort_unstable();
            clusters.push(members);
        }
    }
    clusters
}

/// Fit every plausible stem circle in one layer. `all` holds every point of
/// the layer (before the prefilter) when the interior of each circle is to be
/// counted.
fn fit_layer(xy: &[[f64; 2]], all: Option<&LayerGrid>, height: f64, p: &StemParams, rng: &mut Rng) -> Vec<CircleFit> {
    fit_clusters(layer_clusters(xy, height, p), all, height, p, rng)
}

/// The clusters of one layer that may be a stem each, with the seed of the
/// random stream of each (0 without `cluster_seeds`).
fn layer_clusters(xy: &[[f64; 2]], height: f64, p: &StemParams) -> Vec<(Vec<[f64; 2]>, u64)> {
    let cluster = |xy: &[[f64; 2]], cell: f64| if p.cluster_grid_at_slice_min { cluster_2d_raster(xy, cell, p.min_cluster_points) } else { cluster_2d(xy, cell, p.min_cluster_points) };
    let extent = |c: &[[f64; 2]]| {
        let (mut lo, mut hi) = ([f64::INFINITY; 2], [f64::NEG_INFINITY; 2]);
        for q in c {
            for k in 0..2 {
                lo[k] = lo[k].min(q[k]);
                hi[k] = hi[k].max(q[k]);
            }
        }
        (hi[0] - lo[0]).max(hi[1] - lo[1])
    };
    // With `cluster_seeds`, each cluster's stream is seeded from the layer
    // and the cluster's first cell at the cell size it was found with.
    let cluster_seed = |c: &[[f64; 2]], cell: f64| -> u64 {
        let first = c.iter().map(|q| ((q[0] / cell).floor() as i64, (q[1] / cell).floor() as i64)).min().unwrap_or((0, 0));
        let mut h = splitmix(p.seed ^ splitmix(height.to_bits()));
        for v in [cell.to_bits(), first.0 as u64, first.1 as u64] {
            h = splitmix(h ^ v);
        }
        h
    };
    // With `cluster_seeds`, each cluster also keeps its points in input
    // order: the order the traversal gathers them in starts from the first
    // cell of the whole connected component, which for a component wider
    // than `max_cluster_extent` (re-clustered below) depends on how much of
    // it a tile holds, and RANSAC draws its samples by position.
    let canonical = |mut idx: Vec<usize>| {
        if p.cluster_seeds {
            idx.sort_unstable();
        }
        idx
    };
    let mut clusters: Vec<(Vec<[f64; 2]>, u64)> = Vec::new();
    for idx in cluster(xy, p.cluster_cell) {
        crate::util::progress::check();
        let idx = canonical(idx);
        let cluster_xy: Vec<[f64; 2]> = idx.iter().map(|&i| xy[i]).collect();
        if extent(&cluster_xy) <= p.max_cluster_extent {
            let seed = if p.cluster_seeds { cluster_seed(&cluster_xy, p.cluster_cell) } else { 0 };
            clusters.push((cluster_xy, seed));
            continue;
        }
        if !p.recluster_wide {
            continue;
        }
        // Too wide to be one stem: re-cluster with a finer cell to break
        // bridges, keeping only the pieces that are stem-sized.
        for sub in cluster(&cluster_xy, p.cluster_cell * 0.5) {
            let sub = canonical(sub);
            let c: Vec<[f64; 2]> = sub.iter().map(|&i| cluster_xy[i]).collect();
            if extent(&c) <= p.max_cluster_extent {
                let seed = if p.cluster_seeds { cluster_seed(&c, p.cluster_cell * 0.5) } else { 0 };
                clusters.push((c, seed));
            }
        }
    }
    clusters
}

/// Fit the circles of the clusters of one layer, in their order: the random
/// stream runs from each cluster into the next.
fn fit_clusters(clusters: Vec<(Vec<[f64; 2]>, u64)>, all: Option<&LayerGrid>, height: f64, p: &StemParams, rng: &mut Rng) -> Vec<CircleFit> {
    let mut circles = Vec::new();
    for (cluster, seed) in clusters {
        // A layer of a large plot holds thousands of clusters: one look at the flag for each.
        crate::util::progress::check();
        let mut own = Rng::new(seed);
        let rng: &mut Rng = if p.cluster_seeds { &mut own } else { &mut *rng };
        let mut remaining = cluster;
        for _ in 0..p.max_circles_per_cluster {
            if remaining.len() < p.min_circle_inliers {
                break;
            }
            let Some((cx, cy, r, mask)) = ransac_circle(&remaining, p, rng) else { break };
            let inliers: Vec<[f64; 2]> = remaining.iter().zip(&mask).filter(|(_, &m)| m).map(|(q, _)| *q).collect();
            if inliers.len() < p.min_circle_inliers {
                break;
            }
            let rmse = (inliers.iter().map(|q| ((q[0] - cx).hypot(q[1] - cy) - r).powi(2)).sum::<f64>() / inliers.len() as f64).sqrt();
            let (coverage, arc) = sampled_arc(&inliers, cx, cy);
            if rmse <= p.max_circle_rmse && coverage >= p.min_coverage && arc >= p.min_arc_deg {
                let interior = all.map_or(f64::NAN, |g| g.interior(cx, cy, r, p.ransac_tolerance));
                circles.push(CircleFit { x: cx, y: cy, radius: r, height, n_inliers: inliers.len(), rmse, coverage, interior });
            }
            remaining = remaining.iter().zip(&mask).filter(|(_, &m)| !m).map(|(q, _)| *q).collect();
        }
    }
    circles
}

/// SplitMix64 finaliser (Steele et al. 2014), to mix seeds.
fn splitmix(x: u64) -> u64 {
    let mut z = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn predict_next(chain: &[CircleFit], next_height: f64) -> (f64, f64) {
    let last = chain[chain.len() - 1];
    if chain.len() < 2 {
        return (last.x, last.y);
    }
    let prev = chain[chain.len() - 2];
    let dh = last.height - prev.height;
    if dh.abs() < 1e-9 {
        return (last.x, last.y);
    }
    let step = (next_height - last.height) / dh;
    (last.x + (last.x - prev.x) * step, last.y + (last.y - prev.y) * step)
}

/// Greedily link circles of successive layers into chains, extrapolating each
/// chain's lean so leaning stems stay linked.
fn link_layers(layers: &[Vec<CircleFit>], p: &StemParams) -> Vec<Vec<CircleFit>> {
    let mut chains: Vec<Vec<CircleFit>> = Vec::new();
    let mut open: Vec<Vec<CircleFit>> = Vec::new();
    for layer in layers {
        let mut used = vec![false; layer.len()];
        let mut still_open = Vec::new();
        let layer_height = layer.first().map(|c| c.height);
        for mut chain in open {
            let mut best: Option<(usize, f64)> = None;
            if let Some(h) = layer_height {
                let (px, py) = predict_next(&chain, h);
                let r_ref = chain[chain.len() - 1].radius;
                for (i, c) in layer.iter().enumerate() {
                    if used[i] || (c.radius - r_ref).abs() > (p.link_radius_ratio * r_ref).max(p.link_radius_abs) {
                        continue;
                    }
                    let d = (c.x - px).hypot(c.y - py);
                    if d <= p.link_radius && best.map(|b| d < b.1).unwrap_or(true) {
                        best = Some((i, d));
                    }
                }
            }
            match best {
                Some((i, _)) => {
                    used[i] = true;
                    chain.push(layer[i]);
                    still_open.push(chain);
                }
                None if chain.len() >= p.min_slices => chains.push(chain),
                None => {}
            }
        }
        for (i, c) in layer.iter().enumerate() {
            if !used[i] {
                still_open.push(vec![*c]);
            }
        }
        open = still_open;
    }
    chains.extend(open.into_iter().filter(|c| c.len() >= p.min_slices));
    chains
}

fn diameter_at(chain: &[CircleFit], height: f64, weight_power: f64) -> f64 {
    let hs: Vec<f64> = chain.iter().map(|c| c.height).collect();
    let rs: Vec<f64> = chain.iter().map(|c| c.radius).collect();
    let nearest = rs[hs.iter().enumerate().min_by(|a, b| (a.1 - height).abs().partial_cmp(&(b.1 - height).abs()).unwrap()).unwrap().0];
    let span = hs.iter().cloned().fold(f64::NEG_INFINITY, f64::max) - hs.iter().cloned().fold(f64::INFINITY, f64::min);
    if chain.len() >= 3 && span > 0.5 {
        // Weighted linear taper r(h).
        let w: Vec<f64> = chain.iter().map(|c| {
            let n = c.n_inliers as f64;
            if weight_power == 0.5 { n.sqrt() } else if weight_power == 1.0 { n } else { n.powf(weight_power) }
        }).collect();
        let sw: f64 = w.iter().sum();
        let mh = hs.iter().zip(&w).map(|(h, w)| h * w).sum::<f64>() / sw;
        let mr = rs.iter().zip(&w).map(|(r, w)| r * w).sum::<f64>() / sw;
        let sxx: f64 = hs.iter().zip(&w).map(|(h, w)| w * (h - mh).powi(2)).sum();
        let sxy: f64 = hs.iter().zip(&rs).zip(&w).map(|((h, r), w)| w * (h - mh) * (r - mr)).sum();
        if sxx > 0.0 {
            let radius = mr + sxy / sxx * (height - mh);
            let (rmin, rmax) = (rs.iter().cloned().fold(f64::INFINITY, f64::min), rs.iter().cloned().fold(f64::NEG_INFINITY, f64::max));
            if radius >= 0.5 * rmin && radius <= 1.5 * rmax {
                return 2.0 * radius;
            }
        }
    }
    2.0 * nearest
}

/// A detected stem with everything the detector reports for it.
#[derive(Debug, Clone)]
pub struct StemFit {
    /// Position at `reference_height`, DBH, quality etc.; `inlier_fraction` is the coverage.
    pub tree: Tree,
    /// Height above ground of the reported position (the reference height, up to rounding).
    pub z: f64,
    /// Unit stem direction, pointing up, fitted in height-above-ground space.
    pub axis: [f64; 3],
    /// Inlier-weighted mean angular coverage of the circles.
    pub coverage: f64,
    /// Median over the circles of the share of the layer's points that lie
    /// inside them ([`CircleFit::interior`]); NaN when `max_interior` is 1.
    pub interior: f64,
    /// The linked circles, bottom up.
    pub circles: Vec<CircleFit>,
}

fn chain_to_stem(chain: &[CircleFit], p: &StemParams) -> Option<StemFit> {
    if chain.len() < p.min_slices {
        return None;
    }
    let wsum: f64 = chain.iter().map(|c| c.n_inliers as f64).sum();
    let w: Vec<f64> = chain.iter().map(|c| c.n_inliers as f64 / wsum).collect();
    let mut mean = [0.0; 3];
    for (c, w) in chain.iter().zip(&w) {
        mean[0] += w * c.x;
        mean[1] += w * c.y;
        mean[2] += w * c.height;
    }
    let mut cov = nalgebra::Matrix3::<f64>::zeros();
    for (c, w) in chain.iter().zip(&w) {
        let d = nalgebra::Vector3::new(c.x - mean[0], c.y - mean[1], c.height - mean[2]);
        cov += d * d.transpose() * *w;
    }
    let eig = cov.symmetric_eigen();
    let imax = (0..3).max_by(|&a, &b| eig.eigenvalues[a].partial_cmp(&eig.eigenvalues[b]).unwrap()).unwrap();
    let mut axis = [eig.eigenvectors[(0, imax)], eig.eigenvectors[(1, imax)], eig.eigenvectors[(2, imax)]];
    if axis[2] < 0.0 {
        axis = [-axis[0], -axis[1], -axis[2]];
    }
    let lean = axis[2].abs().clamp(0.0, 1.0).acos().to_degrees();
    if lean > p.max_lean_deg || axis[2].abs() < 1e-6 {
        return None;
    }
    let t = (p.reference_height - mean[2]) / axis[2];
    let (x, y, z) = (mean[0] + t * axis[0], mean[1] + t * axis[1], mean[2] + t * axis[2]);
    let dbh = diameter_at(chain, p.reference_height, p.taper_weight_power);
    if dbh < 2.0 * p.min_radius || dbh > 2.0 * p.max_radius {
        return None;
    }
    // np.average: divide by the (normalised, so ~1) weight sum.
    let sw: f64 = w.iter().sum();
    let rmse: f64 = chain.iter().zip(&w).map(|(c, w)| c.rmse * w).sum::<f64>() / sw;
    let coverage: f64 = chain.iter().zip(&w).map(|(c, w)| c.coverage * w).sum::<f64>() / sw;
    // The interior of a stem is empty: a chain whose circles are mostly
    // full of points is not a stem's outline but a shrub, a clump of
    // foliage or the low branches of a tree.
    let mut inside: Vec<f64> = chain.iter().map(|c| c.interior).filter(|v| v.is_finite()).collect();
    inside.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let interior = match inside.len() {
        0 => f64::NAN,
        n if n % 2 == 1 => inside[n / 2],
        n => 0.5 * (inside[n / 2 - 1] + inside[n / 2]),
    };
    if interior > p.max_interior {
        return None;
    }
    let quality = (1.0 / (1.0 + rmse / 0.01)) * coverage * (chain.len() as f64 / 6.0).min(1.0);
    let tree = Tree {
        tree_id: 0,
        x,
        y,
        dbh,
        height: f64::NAN,
        n_points: chain.iter().map(|c| c.n_inliers).sum(),
        inlier_fraction: coverage,
        n_slices: chain.len(),
        rmse,
        lean_deg: lean,
        quality: quality.clamp(0.0, 1.0),
    };
    Some(StemFit { tree, z, axis, coverage, interior, circles: chain.to_vec() })
}

/// Detect stems in a height-normalised cloud. Returns trees sorted by
/// quality descending with `tree_id` 1..n.
pub fn detect_stems(points: &[Point], heights: &[f64], p: &StemParams) -> Vec<Tree> {
    detect_stems_full(points, heights, p).into_iter().map(|s| s.tree).collect()
}

/// [`detect_stems`] with each stem's axis, coverage and circles.
pub fn detect_stems_full(points: &[Point], heights: &[f64], p: &StemParams) -> Vec<StemFit> {
    if points.len() < p.min_total_points {
        return Vec::new();
    }
    let half = 0.5 * p.slice_thickness;
    let (lo, hi) = (p.slice_min - half, p.slice_max + half);
    // Restrict to the band once; the prefilter runs on the band only.
    let band_idx: Vec<usize> = (0..points.len())
        .into_par_iter()
        .filter(|&i| heights[i] >= lo && (heights[i] < hi || (p.band_top_inclusive && heights[i] == hi)))
        .collect();
    let mut band: Vec<Point> = band_idx.par_iter().map(|&i| points[i]).collect();
    let mut band_h: Vec<f64> = band_idx.par_iter().map(|&i| heights[i]).collect();
    // The interior of a circle is counted on every point of the band, the
    // foliage the prefilter drops included: (x, y, height above ground).
    let every: Option<Vec<[f64; 3]>> = (p.max_interior < 1.0).then(|| band.iter().zip(&band_h).map(|(q, &h)| [q[0], q[1], h]).collect());
    if p.prefilter && band.len() > p.prefilter_k {
        // With `cluster_seeds` (tiled detection), neighbours at equal
        // distances are taken by index, so that a point is kept or dropped
        // as in the whole cloud; quantised coordinates make such ties common.
        let (normals, vals) = if p.cluster_seeds { crate::filters::local_pca_by_index(&band, p.prefilter_k) } else { crate::filters::local_pca(&band, p.prefilter_k) };
        let keep: Vec<bool> = normals
            .iter()
            .zip(&vals)
            .map(|(n, [l1, l2, l3])| {
                let sum = l1 + l2 + l3;
                n[2].abs() <= p.prefilter_max_nz && sum > 0.0 && l1 / sum <= p.prefilter_max_variation
            })
            .collect();
        band = band.iter().zip(&keep).filter(|(_, &k)| k).map(|(q, _)| *q).collect();
        band_h = band_h.iter().zip(&keep).filter(|(_, &k)| k).map(|(&h, _)| h).collect();
    }
    // Centres as np.arange(slice_min, slice_max + 1e-9, slice_step) makes them.
    let delta = (p.slice_min + p.slice_step) - p.slice_min;
    let n_layers = ((p.slice_max + 1e-9 - p.slice_min) / delta).ceil().max(0.0) as usize;
    let centres: Vec<f64> = (0..n_layers).map(|i| if i == 0 { p.slice_min } else { p.slice_min + i as f64 * delta }).collect();
    let layer_xy = |c: f64| -> Vec<[f64; 2]> {
        band.iter()
            .zip(&band_h)
            .filter(|(_, &h)| h >= c - half && h < c + half)
            .map(|(q, _)| [q[0], q[1]])
            .collect()
    };
    let layer_all = |c: f64| -> Option<LayerGrid> {
        every.as_ref().map(|e| LayerGrid::new(e.iter().filter(|q| q[2] >= c - half && q[2] < c + half).map(|q| [q[0], q[1]])))
    };
    let layers: Vec<Vec<CircleFit>> = if p.shared_rng {
        let mut rng = Rng::new(p.seed);
        // The random stream runs through the layers in order, but what is
        // drawn from it does not bear on how they are clustered: that, most
        // of the work, is done side by side, and the fits follow in order.
        let clustered: Vec<_> = centres.par_iter().map(|&c| (layer_clusters(&layer_xy(c), c, p), layer_all(c))).collect();
        centres.iter().zip(clustered).map(|(&c, (clusters, all))| fit_clusters(clusters, all.as_ref(), c, p, &mut rng)).collect()
    } else {
        centres
            .par_iter()
            .enumerate()
            .map(|(li, &c)| fit_layer(&layer_xy(c), layer_all(c).as_ref(), c, p, &mut Rng::new(p.seed.wrapping_add(li as u64))))
            .collect()
    };
    let chains = link_layers(&layers, p);
    let mut out: Vec<StemFit> = chains.iter().filter_map(|c| chain_to_stem(c, p)).collect();
    out.sort_by(|a, b| b.tree.quality.partial_cmp(&a.tree.quality).unwrap());
    for (i, s) in out.iter_mut().enumerate() {
        s.tree.tree_id = i as i64 + 1;
    }
    out
}

/// Settings of [`stem_surface_heights`].
#[derive(Debug, Clone)]
pub struct StemSurfaceParams {
    /// Vertical spacing of the slabs (m), from the reference height upwards.
    pub step: f64,
    /// Thickness of each slab (m).
    pub thickness: f64,
    /// Height above ground (m) at which following stops.
    pub max_height: f64,
    /// Slabs in a row that may show no stem surface (a branch whorl, an
    /// occluded stretch) before the stem is taken to have ended.
    pub max_misses: usize,
    /// Farthest a slab's circle may lie from where the stem is expected (m).
    pub centre_tolerance: f64,
    /// Smallest and largest radius of a slab's circle, as shares of the
    /// radius last seen: a stem tapers, and does not double.
    pub radius_ratio: (f64, f64),
    /// Largest share of the points at a slab's circle that may lie inside it
    /// ([`CircleFit::interior`]): a laser does not see into a stem.
    pub max_interior: f64,
    /// Least share of the circumference a slab's circle must show.
    pub min_coverage: f64,
    /// Points farther than this from the expected stem surface are not looked at (m).
    pub reach: f64,
    /// Lateral drift (m per m of height) allowed for when the points near a stem are gathered.
    pub max_drift: f64,
}

impl Default for StemSurfaceParams {
    fn default() -> Self {
        StemSurfaceParams { step: 0.5, thickness: 0.3, max_height: 12.0, max_misses: 2, centre_tolerance: 0.15, radius_ratio: (0.5, 1.3), max_interior: 0.3, min_coverage: 0.2, reach: 0.4, max_drift: 0.15 }
    }
}

/// How far up each stem its surface is followed.
///
/// A stem is a `[x, y, radius, slope_x, slope_y, reference_height]`: its
/// axis at the reference height (m above ground), its radius there and the
/// lateral run of its axis per metre of height. From the reference height
/// upwards, every `step`, the points of a slab around the expected axis are
/// clustered and fitted with circles exactly as a layer of
/// [`detect_stems_full`] is; the slab shows the stem's surface when one of
/// them lies within `centre_tolerance` of the expected centre, has a radius
/// within `radius_ratio` of the last one seen, is seen over `min_coverage`
/// of its circumference and is empty inside (`max_interior`). The stem is
/// then expected where that circle is, moving on as the last two circles
/// lean. After more than `max_misses` slabs in a row without one, it has
/// ended.
///
/// A trunk is followed until its crown hides it. A circle that the detector
/// chained through a shrub, a clump of foliage or low branches finds no stem surface
/// above them, and often none in its own slabs: the points there lie all the
/// way across it. Returns `(height, slabs)` per stem: the top of the highest
/// slab that showed its surface (m above ground; the reference height when
/// none did) and how many did.
pub fn stem_surface_heights(points: &[Point], heights: &[f64], stems: &[[f64; 6]], p: &StemParams, b: &StemSurfaceParams) -> Vec<(f64, usize)> {
    if stems.is_empty() {
        return Vec::new();
    }
    let half = 0.5 * b.thickness;
    let lowest = stems.iter().map(|s| s[5]).fold(f64::INFINITY, f64::min) - half;
    let gather = |s: &[f64; 6]| s[2] * b.radius_ratio.1 + b.reach + b.centre_tolerance + b.max_drift * (b.max_height - s[5]).max(0.0);
    // Only the points near some stem are indexed: stems on a 2-D grid of
    // cells as wide as the widest reach, each point tested against the cells around it.
    let widest = stems.iter().map(&gather).fold(0.0_f64, f64::max).max(0.5);
    let cell = |v: f64| (v / widest).floor() as i64;
    let mut grid: HashMap<(i64, i64), Vec<usize>> = HashMap::new();
    for (k, s) in stems.iter().enumerate() {
        grid.entry((cell(s[0]), cell(s[1]))).or_default().push(k);
    }
    let reach2: Vec<f64> = stems.iter().map(|s| gather(s).powi(2)).collect();
    let near: Vec<usize> = (0..points.len())
        .into_par_iter()
        .filter(|&i| {
            let (h, q) = (heights[i], &points[i]);
            if !(h >= lowest && h <= b.max_height + half) {
                return false;
            }
            let (ci, cj) = (cell(q[0]), cell(q[1]));
            (ci - 1..=ci + 1).any(|a| (cj - 1..=cj + 1).any(|c| grid.get(&(a, c)).is_some_and(|ks| ks.iter().any(|&k| (q[0] - stems[k][0]).powi(2) + (q[1] - stems[k][1]).powi(2) <= reach2[k]))))
        })
        .collect();
    let flat: Vec<Point> = near.iter().map(|&i| [points[i][0], points[i][1], 0.0]).collect();
    let near_h: Vec<f64> = near.iter().map(|&i| heights[i]).collect();
    if flat.is_empty() {
        return stems.iter().map(|s| (s[5], 0)).collect();
    }
    let kd = crate::util::spatial::KdTree::new(&flat);
    // Each slab is fitted as a layer of the detector is, the interior of its circles counted.
    let layer = StemParams { max_interior: b.max_interior.min(0.999), cluster_seeds: false, ..p.clone() };
    stems
        .par_iter()
        .enumerate()
        .map(|(k, s)| {
            let own: Vec<usize> = kd.within(&[s[0], s[1], 0.0], gather(s)).into_iter().map(|(i, _)| i).collect();
            let mut rng = Rng::new(splitmix(p.seed ^ k as u64));
            let clamp = |v: f64| v.clamp(-b.max_drift, b.max_drift);
            let (mut cx, mut cy, mut radius, mut at) = (s[0], s[1], s[2], s[5]);
            let (mut sx, mut sy) = (clamp(s[3]), clamp(s[4]));
            let (mut top, mut seen, mut misses) = (s[5], 0usize, 0usize);
            let mut h = s[5];
            while h <= b.max_height + 1e-9 {
                let (ex, ey) = (cx + sx * (h - at), cy + sy * (h - at));
                let limit = radius * b.radius_ratio.1 + b.reach;
                let xy: Vec<[f64; 2]> = own
                    .iter()
                    .filter(|&&i| (near_h[i] - h).abs() <= half && (flat[i][0] - ex).hypot(flat[i][1] - ey) <= limit)
                    .map(|&i| [flat[i][0], flat[i][1]])
                    .collect();
                let all = LayerGrid::new(xy.iter().copied());
                let tolerance = b.centre_tolerance * (1.0 + misses as f64);
                let found = fit_layer(&xy, Some(&all), h, &layer, &mut rng)
                    .into_iter()
                    .filter(|c| c.radius >= radius * b.radius_ratio.0 && c.radius <= radius * b.radius_ratio.1 && c.coverage >= b.min_coverage && c.interior <= b.max_interior)
                    .map(|c| ((c.x - ex).hypot(c.y - ey), c))
                    .filter(|(d, _)| *d <= tolerance)
                    .min_by(|a, c| a.0.total_cmp(&c.0));
                match found {
                    Some((_, c)) => {
                        if seen > 0 && h > at {
                            (sx, sy) = (clamp((c.x - cx) / (h - at)), clamp((c.y - cy) / (h - at)));
                        }
                        (cx, cy, at) = (c.x, c.y, h);
                        // The radius last seen, never more than the stem had to begin with.
                        radius = c.radius.min(s[2] * b.radius_ratio.1);
                        (top, seen, misses) = (h + half, seen + 1, 0);
                    }
                    None => {
                        misses += 1;
                        if misses > b.max_misses {
                            break;
                        }
                    }
                }
                h += b.step;
            }
            (top, seen)
        })
        .collect()
}

/// Surface-point support of each candidate's stem below the search band.
///
/// For every tree and every slab centre in `slab_heights` (m above ground),
/// counts the prefiltered (surface-like) points within `slab_half` of that
/// height and within `max(trunk_scale * radius, trunk_min) + tan(lean) *
/// (reference_height - h)` of the stem axis. A real stem is supported all the
/// way down to the ground; a branch or a circle fitted to a clump is not.
pub fn stem_root_support(points: &[Point], heights: &[f64], trees: &[Tree], p: &StemParams, slab_heights: &[f64], slab_half: f64, trunk_scale: f64, trunk_min: f64) -> Vec<Vec<usize>> {
    let lo = slab_heights.iter().cloned().fold(f64::INFINITY, f64::min) - slab_half;
    let hi = slab_heights.iter().cloned().fold(f64::NEG_INFINITY, f64::max) + slab_half;
    let idx: Vec<usize> = (0..points.len()).filter(|&i| heights[i] >= lo && heights[i] <= hi).collect();
    let mut band: Vec<Point> = idx.iter().map(|&i| points[i]).collect();
    let mut band_h: Vec<f64> = idx.iter().map(|&i| heights[i]).collect();
    if p.prefilter && band.len() > p.prefilter_k {
        let (normals, vals) = crate::filters::local_pca(&band, p.prefilter_k);
        let keep: Vec<bool> = normals
            .iter()
            .zip(&vals)
            .map(|(n, [l1, l2, l3])| {
                let sum = l1 + l2 + l3;
                n[2].abs() <= p.prefilter_max_nz && sum > 0.0 && l1 / sum <= p.prefilter_max_variation
            })
            .collect();
        band = band.iter().zip(&keep).filter(|(_, &k)| k).map(|(q, _)| *q).collect();
        band_h = band_h.iter().zip(&keep).filter(|(_, &k)| k).map(|(&h, _)| h).collect();
    }
    let flat: Vec<Point> = band.iter().map(|q| [q[0], q[1], 0.0]).collect();
    let kd = crate::util::spatial::KdTree::new(&flat);
    trees
        .par_iter()
        .map(|t| {
            let tan_lean = t.lean_deg.to_radians().tan().abs();
            slab_heights
                .iter()
                .map(|&h| {
                    let r = (trunk_scale * t.dbh / 2.0).max(trunk_min) + tan_lean * (p.reference_height - h).abs();
                    kd.within(&[t.x, t.y, 0.0], r)
                        .into_iter()
                        .filter(|(i, _)| (band_h[*i] - h).abs() <= slab_half)
                        .count()
                })
                .collect()
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_stem_surface_is_followed_up_a_trunk_and_not_up_a_shrub() {
        let mut rng = Rng::new(3);
        let mut unit = || (rng.next_u64() >> 11) as f64 / (1u64 << 53) as f64;
        let mut pts: Vec<Point> = Vec::new();
        // A trunk leaning 5 degrees, tapering from 15 to 9 cm radius over 11 m, seen all round.
        let lean = 5.0_f64.to_radians().tan();
        let mut z = 0.0;
        while z < 11.0 {
            let r = 0.15 - 0.06 * z / 11.0;
            for k in 0..60 {
                let a = std::f64::consts::TAU * (k as f64 + unit()) / 60.0;
                pts.push([lean * z + r * a.cos() + 0.002 * (unit() - 0.5), r * a.sin(), z]);
            }
            z += 0.02;
        }
        // A shrub: a ball of scattered returns from 0.8 to 2.6 m, and a canopy far above it.
        for _ in 0..12000 {
            let (a, r) = (std::f64::consts::TAU * unit(), 0.35 * unit().sqrt());
            pts.push([6.0 + r * a.cos(), r * a.sin(), 0.8 + 1.8 * unit()]);
        }
        for _ in 0..8000 {
            pts.push([6.0 + 3.0 * (unit() - 0.5), 3.0 * (unit() - 0.5), 9.0 + 2.0 * unit()]);
        }
        // A trunk whose lower 3 m carry a sleeve of foliage as well.
        let mut z = 0.0;
        while z < 9.0 {
            for k in 0..60 {
                let a = std::f64::consts::TAU * (k as f64 + unit()) / 60.0;
                pts.push([-6.0 + 0.2 * a.cos(), 0.2 * a.sin(), z]);
            }
            z += 0.02;
        }
        for _ in 0..3000 {
            let (a, r) = (std::f64::consts::TAU * unit(), 0.25 + 0.5 * unit());
            pts.push([-6.0 + r * a.cos(), r * a.sin(), 3.0 * unit()]);
        }
        let h: Vec<f64> = pts.iter().map(|q| q[2]).collect();
        let stems = [[lean * 1.3, 0.0, 0.143, lean, 0.0, 1.3], [6.0, 0.0, 0.3, 0.0, 0.0, 1.3], [-6.0, 0.0, 0.2, 0.0, 0.0, 1.3], [20.0, 20.0, 0.2, 0.0, 0.0, 1.3]];
        let out = stem_surface_heights(&pts, &h, &stems, &StemParams::coreg(), &StemSurfaceParams::default());
        assert!(out[0].0 > 10.0 && out[0].1 >= 18, "the leaning trunk: {:?}", out[0]);
        assert!(out[1].0 < 3.0 && out[1].1 <= 2, "the shrub: {:?}", out[1]);
        assert!(out[2].0 > 8.0, "the trunk in foliage: {:?}", out[2]);
        assert_eq!(out[3], (1.3, 0), "nothing there");
        assert!(stem_surface_heights(&pts, &h, &[], &StemParams::coreg(), &StemSurfaceParams::default()).is_empty());
        // The same whatever the number of threads and the order of the stems.
        let swapped = [stems[2], stems[0]];
        let again = stem_surface_heights(&pts, &h, &swapped, &StemParams::coreg(), &StemSurfaceParams::default());
        assert!((again[1].0 - out[0].0).abs() <= 0.5 && (again[0].0 - out[2].0).abs() <= 0.5);
    }

    /// Half-visible vertical cylinders, as one scan sees them, plus scattered clutter.
    fn plot() -> (Vec<Point>, Vec<f64>, Vec<(f64, f64, f64)>) {
        let stems = vec![(0.0, 0.0, 0.15), (3.0, 1.0, 0.08), (-2.5, 4.0, 0.3), (5.0, -3.0, 0.2), (-4.0, -4.0, 0.05)];
        let mut rng = Rng::new(7);
        let mut unit = || (rng.next_u64() >> 11) as f64 / (1u64 << 53) as f64;
        let mut pts = Vec::new();
        for &(x, y, r) in &stems {
            let mut z = 0.0;
            while z < 6.0 {
                for k in 0..40 {
                    let a = std::f64::consts::PI * (k as f64 / 40.0 + 0.1 * unit());
                    let rr = r + 0.003 * (unit() - 0.5);
                    pts.push([x + rr * a.cos(), y - rr * a.sin(), z]);
                }
                z += 0.02;
            }
        }
        for _ in 0..5000 {
            pts.push([12.0 * unit() - 6.0, 12.0 * unit() - 6.0, 6.0 * unit()]);
        }
        let h = pts.iter().map(|q| q[2]).collect();
        (pts, h, stems)
    }

    /// `n` points evenly over `arc_deg` of a unit circle, leaving out those
    /// within `hole` degrees of its middle.
    fn arc_points(arc_deg: f64, n: usize, hole: f64) -> Vec<[f64; 2]> {
        (0..n)
            .map(|i| (i as f64 + 0.5) * arc_deg / n as f64)
            .filter(|a| (a - arc_deg / 2.0).abs() >= hole)
            .map(|a| [a.to_radians().cos(), a.to_radians().sin()])
            .collect()
    }

    #[test]
    fn the_arc_runs_from_point_to_point() {
        // Every degree over 120: 119 degrees from first to last, and the
        // half sector beyond each end; twelve of the 36 bins hold points.
        let (share, arc) = angular_coverage(&arc_points(120.0, 120, 0.0), 0.0, 0.0);
        assert!((arc - 129.0).abs() < 1e-9 && (share - 12.0 / 36.0).abs() < 1e-12);
        // All round, nothing breaks it.
        assert_eq!(angular_coverage(&arc_points(360.0, 90, 0.0), 0.0, 0.0), (1.0, 360.0));
        // One point covers its own sector and one bin.
        assert_eq!(angular_coverage(&[[1.0, 0.0]], 0.0, 0.0), (1.0 / 36.0, 10.0));
        // The arc of the same points turned by any angle is the same.
        let turned: Vec<[f64; 2]> = arc_points(120.0, 120, 0.0).iter().map(|p| [p[0] * 0.8 - p[1] * 0.6, p[0] * 0.6 + p[1] * 0.8]).collect();
        assert!((angular_coverage(&turned, 0.0, 0.0).1 - 129.0).abs() < 1e-9);
    }

    #[test]
    fn the_extent_leaves_out_the_end_sectors() {
        assert!((angular_extent(&arc_points(120.0, 120, 0.0), 0.0, 0.0) - 119.0).abs() < 1e-9);
        assert_eq!(angular_extent(&arc_points(360.0, 90, 0.0), 0.0, 0.0), 360.0);
        assert_eq!(angular_extent(&[[1.0, 0.0]], 0.0, 0.0), 0.0);
        assert_eq!(angular_extent(&[], 0.0, 0.0), 0.0);
    }

    #[test]
    fn a_sparse_arc_runs_across_the_gaps_its_sampling_leaves() {
        // A point every 10 degrees over 200, two missing in the middle (a
        // gap of 30): the plain test sees two short arcs, the sampled one
        // the whole.
        let xy = arc_points(200.0, 20, 10.0);
        assert!((angular_coverage(&xy, 0.0, 0.0).1 - 90.0).abs() < 1e-9);
        assert!((sampled_arc(&xy, 0.0, 0.0).1 - 200.0).abs() < 1e-9);
        // The share of the circle covered is that of the plain test: 18 sectors.
        assert_eq!(sampled_arc(&xy, 0.0, 0.0).0, angular_coverage(&xy, 0.0, 0.0).0);
        assert!((sampled_arc(&xy, 0.0, 0.0).0 - 0.5).abs() < 1e-9);
    }

    #[test]
    fn a_dense_arc_is_broken_by_a_gap() {
        // Two points a degree: 20 degrees without any is a real gap.
        let xy = arc_points(200.0, 400, 10.0);
        assert!((sampled_arc(&xy, 0.0, 0.0).1 - 99.5).abs() < 1e-9);
        assert_eq!(sampled_arc(&xy, 0.0, 0.0), angular_coverage(&xy, 0.0, 0.0));
    }

    #[test]
    fn a_short_arc_stays_short_however_sparse() {
        // Running across gaps joins points; it never extends an arc past the
        // sectors of its end points, and never crosses a gap wider than 35
        // degrees.
        let xy = arc_points(100.0, 20, 0.0);
        assert!((sampled_arc(&xy, 0.0, 0.0).1 - 105.0).abs() < 1e-9);
        // Two arcs of 55 and 35 degrees with 45 degrees between them.
        let mut two = arc_points(60.0, 12, 0.0);
        two.extend(arc_points(140.0, 28, 0.0).into_iter().skip(20));
        assert!((sampled_arc(&two, 0.0, 0.0).1 - 65.0).abs() < 1e-9);
        assert_eq!(sampled_arc(&[], 0.0, 0.0), (0.0, 0.0));
    }

    #[test]
    fn both_modes_find_every_stem() {
        let (pts, h, truth) = plot();
        for p in [StemParams { prefilter: false, ..Default::default() }, StemParams::coreg()] {
            let found = detect_stems_full(&pts, &h, &p);
            for &(x, y, r) in &truth {
                let s = found.iter().find(|s| (s.tree.x - x).hypot(s.tree.y - y) < 0.03).unwrap_or_else(|| panic!("missed ({x}, {y}) with {p:?}"));
                assert!((s.tree.dbh - 2.0 * r).abs() < 0.02, "dbh {} for r {r}", s.tree.dbh);
                assert!(s.axis[2] > 0.99 && (s.z - p.reference_height).abs() < 1e-9);
            }
            assert!(found.windows(2).all(|w| w[0].tree.quality >= w[1].tree.quality));
        }
    }

    #[test]
    fn the_interior_of_a_stem_is_empty_and_of_a_bush_is_not() {
        // A ring of stem surface at 15 cm, and the same ring with points all the way across it.
        let ring: Vec<[f64; 2]> = (0..360).map(|k| (k as f64).to_radians()).map(|a| [0.15 * a.cos(), 0.15 * a.sin()]).collect();
        let mut rng = Rng::new(3);
        let mut unit = || (rng.next_u64() >> 11) as f64 / (1u64 << 53) as f64;
        let fill: Vec<[f64; 2]> = (0..360).map(|_| (0.12 * unit().sqrt(), std::f64::consts::TAU * unit())).map(|(r, a)| [r * a.cos(), r * a.sin()]).collect();
        let bare = LayerGrid::new(ring.iter().copied());
        assert_eq!(bare.interior(0.0, 0.0, 0.15, 0.02), 0.0);
        let bush = LayerGrid::new(ring.iter().chain(&fill).copied());
        assert!((bush.interior(0.0, 0.0, 0.15, 0.02) - 0.5).abs() < 0.02);
        // Points outside the circle are not counted, and an empty circle has no share.
        assert_eq!(bare.interior(0.0, 0.0, 0.05, 0.02), 0.0);
        assert_eq!(bare.interior(5.0, 5.0, 0.15, 0.02), 0.0);

        // On the plot of half-seen stems the test changes nothing: every stem
        // is found as before, with next to nothing inside it.
        let (pts, h, _) = plot();
        let plain = detect_stems_full(&pts, &h, &StemParams::default());
        let tested = detect_stems_full(&pts, &h, &StemParams { max_interior: 0.5, ..Default::default() });
        assert!(plain.iter().all(|s| s.interior.is_nan() && s.circles.iter().all(|c| c.interior.is_nan())));
        assert_eq!(plain.len(), tested.len());
        assert!(plain.iter().zip(&tested).all(|(a, b)| a.tree.x == b.tree.x && a.tree.dbh == b.tree.dbh));
        assert!(tested.iter().all(|s| s.interior < 0.05));
    }

    #[test]
    fn the_ring_of_a_circle_holds_what_the_distances_say() {
        // Points all over the circle, and at either edge of the tolerance to a few units in the last place.
        let mut rng = Rng::new(5);
        let mut unit = || (rng.next_u64() >> 11) as f64 / (1u64 << 53) as f64;
        for (cx, cy) in [(0.0, 0.0), (-31.7, 12.4), (412_345.25, 7_100_200.5)] {
            for (r, tolerance) in [(0.3, 0.02), (0.015, 0.02), (0.02, 0.02), (2.0, 0.05)] {
                let ring = Ring::new(cx, cy, r, tolerance);
                for k in 0..4000 {
                    let turn = unit() * std::f64::consts::TAU;
                    let edge = [r - tolerance, r + tolerance, r][k % 3];
                    let d = if k % 2 == 0 { edge * (1.0 + (unit() - 0.5) * 1e-15) } else { unit() * 2.0 * (r + tolerance) };
                    let q = [cx + d * turn.cos(), cy + d * turn.sin()];
                    let plain = ((q[0] - cx).hypot(q[1] - cy) - r).abs();
                    assert_eq!(ring.residual(&q), (plain < tolerance).then_some(plain), "{q:?} about {cx} {cy}, {r}");
                }
                assert_eq!(ring.residual(&[f64::NAN, cy]), None);
            }
        }
    }

    #[test]
    fn coreg_mode_is_deterministic() {
        let (pts, h, _) = plot();
        let a = detect_stems(&pts, &h, &StemParams::coreg());
        let b = detect_stems(&pts, &h, &StemParams::coreg());
        assert_eq!(a.len(), b.len());
        assert!(a.iter().zip(&b).all(|(s, t)| s.x == t.x && s.dbh == t.dbh));
    }

    #[test]
    fn raster_clusters_come_in_ndimage_label_order() {
        // Cells (row = y, col = x): a U whose arms start at row 0, cols 0 and 4,
        // one cell at (0, 2) and one at (1, 6): scipy labels them 1 (U), 2, 3.
        let c = |col: f64, row: f64| [col * 0.06 + 0.03, row * 0.06 + 0.03];
        let mut xy = vec![c(6.0, 1.0)];
        for r in 0..4 {
            xy.push(c(0.0, r as f64));
            xy.push(c(4.0, r as f64));
        }
        for col in 1..4 {
            xy.push(c(col as f64, 3.0));
        }
        xy.push(c(2.0, 0.0));
        let cl = cluster_2d_raster(&xy, 0.06, 1);
        assert_eq!(cl.len(), 3);
        assert_eq!(cl[0], (1..12).collect::<Vec<_>>());
        assert_eq!(cl[1], vec![12]);
        assert_eq!(cl[2], vec![0]);
    }
}
