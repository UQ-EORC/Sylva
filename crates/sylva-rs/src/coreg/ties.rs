// Sylva: LiDAR processing for forest ecology and remote sensing research.
// Copyright (C) 2026 Tim Devereux, The University of Queensland.
// Free software under the GNU General Public License v3.0 or later;
// see the LICENSE file. There is no warranty, to the extent permitted by law.
//! Tie points: the same places seen from several scans, and the poses that bring them together.
//!
//! A tie point is a target or a feature observed in two or more scans.
//! [`adjust_tie_points`] solves the poses of any number of scans at once so
//! that the observations of each tie point meet, holding some scans still.
//! [`place_from_targets`] does the whole of it from unlabelled targets: it
//! finds which target of one scan is which of another from the distances
//! between them, with no idea of the poses.

use nalgebra::{DMatrix, DVector, Matrix3, Matrix4, Vector3};
use rayon::prelude::*;

use crate::coreg::icp::so3_exp;
use crate::coreg::reflectors::{match_reflectors, ReflectorMatch};
use crate::coreg::transforms::{invert, kabsch, kabsch_2d_yaw, transform_points, Mat4};
use crate::error::{Error, Result};
use crate::Point;

/// A place as one scan sees it.
#[derive(Debug, Clone, PartialEq)]
pub struct Observation {
    /// Index of the scan.
    pub scan: usize,
    /// The place in the frame of that scan (m).
    pub point: Point,
}

/// One place observed from several scans.
#[derive(Debug, Clone, PartialEq)]
pub struct TiePoint {
    /// Name, for reports.
    pub name: String,
    /// Where each scan sees it, at most once a scan.
    pub observations: Vec<Observation>,
}

/// The poses that bring tie points together.
#[derive(Debug, Clone)]
pub struct TieAdjustment {
    /// `world_from_scan` of every scan; unchanged for those held or not solved.
    pub poses: Vec<Mat4>,
    /// Per scan, held or solved from the tie points.
    pub solved: Vec<bool>,
    /// Per tie point and observation, how far (m) it lies from the mean of
    /// the observations of the solved scans; NaN where fewer than two see it.
    pub residuals: Vec<Vec<f64>>,
    /// RMS of the residuals of the solved scans (m); NaN when there are none.
    pub rmse: f64,
}

fn vector(p: &Point) -> Vector3<f64> {
    Vector3::new(p[0], p[1], p[2])
}

fn distance(a: &Point, b: &Point) -> f64 {
    (vector(a) - vector(b)).norm()
}

/// Do these places fix a pose? Three or more off one line, or with `level`
/// (heading and position only) two or more apart horizontally.
pub fn fixes_a_pose(points: &[Point], level: bool) -> bool {
    /// Least spread (m, RMS) off the line, or along the ground.
    const SPREAD: f64 = 0.05;
    if points.len() < if level { 2 } else { 3 } {
        return false;
    }
    let n = points.len() as f64;
    let mean = points.iter().fold(Vector3::zeros(), |m, p| m + vector(p)) / n;
    let mut c = Matrix3::zeros();
    for p in points {
        let mut d = vector(p) - mean;
        if level {
            d[2] = 0.0;
        }
        c += d * d.transpose() / n;
    }
    let mut spread: Vec<f64> = c.symmetric_eigenvalues().iter().map(|v| v.max(0.0).sqrt()).collect();
    spread.sort_by(|a, b| b.total_cmp(a));
    if level {
        spread[0] > SPREAD
    } else {
        // Nearly on a line, the turn about it would be left to the noise.
        spread[1] > SPREAD && spread[1] > 0.02 * spread[0]
    }
}

fn fit(source: &[Point], target: &[Point], level: bool) -> Result<Mat4> {
    if level {
        kabsch_2d_yaw(source, target, None)
    } else {
        kabsch(source, target, None)
    }
}

/// Mean place of each tie point over the scans in `known`; None where none sees it.
fn places(ties: &[TiePoint], poses: &[Mat4], known: &[bool]) -> Vec<Option<Point>> {
    ties.iter()
        .map(|t| {
            let seen: Vec<Point> = t.observations.iter().filter(|o| known[o.scan]).map(|o| transform_points(&poses[o.scan], &[o.point])[0]).collect();
            (!seen.is_empty()).then(|| [0, 1, 2].map(|k| seen.iter().map(|p| p[k]).sum::<f64>() / seen.len() as f64))
        })
        .collect()
}

/// Solve the poses of all scans at once so that the tie points meet.
///
/// `poses` are where the scans stand (`world_from_scan`) and `held` those
/// that must not move, at least one. The others are first placed one after
/// another on the tie points already placed, the best tied first, and then
/// all adjusted together, which spreads the misclosure over the survey
/// rather than leaving it to the last scan. With `level` the scans are
/// taken as levelled, and only turned about the vertical and moved: two tie
/// points then place a scan, where three off one line are needed otherwise.
/// A scan with too few keeps its pose and is not `solved`.
///
/// # Errors
/// If no scan is held, the lists differ in length, or a tie point names a
/// scan that does not exist or one scan twice.
pub fn adjust_tie_points(poses: &[Mat4], held: &[bool], ties: &[TiePoint], level: bool) -> Result<TieAdjustment> {
    let n = poses.len();
    if held.len() != n {
        return Err(Error::invalid("one 'held' flag is needed for every scan"));
    }
    if !held.iter().any(|h| *h) {
        return Err(Error::invalid("a tie point adjustment needs at least one scan held still"));
    }
    for t in ties {
        for (k, o) in t.observations.iter().enumerate() {
            if o.scan >= n {
                return Err(Error::invalid(format!("tie point {:?} names a scan that does not exist", t.name)));
            }
            if t.observations[..k].iter().any(|p| p.scan == o.scan) {
                return Err(Error::invalid(format!("tie point {:?} is observed twice in one scan", t.name)));
            }
        }
    }
    let mut poses = poses.to_vec();
    let mut solved = held.to_vec();
    loop {
        let world = places(ties, &poses, &solved);
        let mut best: Option<(usize, Vec<Point>, Vec<Point>)> = None;
        for k in (0..n).filter(|&k| !solved[k]) {
            let (from, to): (Vec<Point>, Vec<Point>) = ties.iter().zip(&world).filter_map(|(t, w)| Some((t.observations.iter().find(|o| o.scan == k)?.point, (*w)?))).unzip();
            if fixes_a_pose(&from, level) && best.as_ref().is_none_or(|b| from.len() > b.1.len()) {
                best = Some((k, from, to));
            }
        }
        let Some((k, from, to)) = best else { break };
        poses[k] = fit(&from, &to, level)?;
        solved[k] = true;
    }

    // Gauss-Newton on every free pose. The places of the tie points are
    // eliminated: each is the mean of its observations.
    let free: Vec<usize> = (0..n).filter(|&k| solved[k] && !held[k]).collect();
    let column = |scan: usize| free.iter().position(|&k| k == scan);
    let size = if level { 4 } else { 6 };
    for _ in 0..30 {
        if free.is_empty() {
            break;
        }
        // Each scan turns about the middle of its own observations, which keeps the equations well scaled.
        let centres: Vec<Vector3<f64>> = free
            .iter()
            .map(|&k| {
                let own: Vec<Vector3<f64>> = ties.iter().flat_map(|t| &t.observations).filter(|o| o.scan == k).map(|o| vector(&transform_points(&poses[k], &[o.point])[0])).collect();
                own.iter().sum::<Vector3<f64>>() / own.len().max(1) as f64
            })
            .collect();
        let mut h = DMatrix::<f64>::zeros(size * free.len(), size * free.len());
        let mut g = DVector::<f64>::zeros(size * free.len());
        for t in ties {
            let seen: Vec<(usize, Vector3<f64>)> = t.observations.iter().filter(|o| solved[o.scan]).map(|o| (o.scan, vector(&transform_points(&poses[o.scan], &[o.point])[0]))).collect();
            if seen.len() < 2 {
                continue;
            }
            let m = seen.len() as f64;
            let mean = seen.iter().map(|s| s.1).sum::<Vector3<f64>>() / m;
            // d q / d (turn, shift): the turn as a cross product.
            let jacobians: Vec<Option<(usize, DMatrix<f64>)>> = seen
                .iter()
                .map(|(scan, q)| {
                    column(*scan).map(|c| {
                        let a = q - centres[c];
                        let full = [[0.0, a[2], -a[1]], [-a[2], 0.0, a[0]], [a[1], -a[0], 0.0]];
                        (c, DMatrix::from_fn(3, size, |r, k| match (level, k) {
                            (true, 0) => full[r][2],
                            (true, k) => f64::from(r == k - 1),
                            (false, k) if k < 3 => full[r][k],
                            (false, k) => f64::from(r == k - 3),
                        }))
                    })
                })
                .collect();
            for (a, (_, q)) in jacobians.iter().zip(&seen) {
                let Some((ca, ja)) = a else { continue };
                let residual = q - mean;
                let step = ja.transpose() * residual;
                for r in 0..size {
                    g[size * ca + r] += step[r];
                }
                for b in jacobians.iter().flatten() {
                    let share = f64::from(b.0 == *ca) - 1.0 / m;
                    let block = ja.transpose() * &b.1 * share;
                    for r in 0..size {
                        for c in 0..size {
                            h[(size * ca + r, size * b.0 + c)] += block[(r, c)];
                        }
                    }
                }
            }
        }
        for k in 0..h.nrows() {
            h[(k, k)] += 1e-9 * h[(k, k)].max(1e-3);
        }
        let Some(solution) = h.cholesky().map(|c| c.solve(&(-g))) else { break };
        let mut largest = 0.0f64;
        for (c, &k) in free.iter().enumerate() {
            let s = |i: usize| solution[size * c + i];
            let (turn, shift) = if level { (Vector3::new(0.0, 0.0, s(0)), Vector3::new(s(1), s(2), s(3))) } else { (Vector3::new(s(0), s(1), s(2)), Vector3::new(s(3), s(4), s(5))) };
            largest = largest.max(turn.norm()).max(shift.norm());
            poses[k] = turned_about(&so3_exp(&turn), &centres[c], &shift) * poses[k];
        }
        if largest < 1e-10 {
            break;
        }
    }

    let world: Vec<Vec<Point>> = ties.iter().map(|t| t.observations.iter().map(|o| transform_points(&poses[o.scan], &[o.point])[0]).collect()).collect();
    let (mut sum, mut count) = (0.0, 0usize);
    let mut residuals = Vec::with_capacity(ties.len());
    for (t, w) in ties.iter().zip(&world) {
        let seen: Vec<Point> = t.observations.iter().zip(w).filter(|(o, _)| solved[o.scan]).map(|(_, q)| *q).collect();
        if seen.len() < 2 {
            residuals.push(vec![f64::NAN; w.len()]);
            continue;
        }
        let mean = [0, 1, 2].map(|k| seen.iter().map(|p| p[k]).sum::<f64>() / seen.len() as f64);
        let r: Vec<f64> = w.iter().map(|q| distance(q, &mean)).collect();
        for (o, r) in t.observations.iter().zip(&r) {
            if solved[o.scan] {
                sum += r * r;
                count += 1;
            }
        }
        residuals.push(r);
    }
    Ok(TieAdjustment { poses, solved, residuals, rmse: if count > 0 { (sum / count as f64).sqrt() } else { f64::NAN } })
}

/// A turn by `r` about `centre` followed by a shift.
fn turned_about(r: &Matrix3<f64>, centre: &Vector3<f64>, shift: &Vector3<f64>) -> Mat4 {
    let t = centre + shift - r * centre;
    let mut m = Matrix4::identity();
    m.fixed_view_mut::<3, 3>(0, 0).copy_from(r);
    m.fixed_view_mut::<3, 1>(0, 3).copy_from(&t);
    m
}

/// How targets are matched between scans.
#[derive(Debug, Clone, PartialEq)]
pub struct TargetParams {
    /// How close matched targets must come once aligned (m).
    pub tolerance: f64,
    /// Fewest targets two scans must share. Three fix a pose, but three false
    /// detections can fit by chance; a fourth makes that unlikely.
    pub min_matches: usize,
    /// Most targets of a scan taken, from the front of its list: the search
    /// grows steeply with targets that have no partner.
    pub max_targets: usize,
    /// Take the scans as levelled (see [`adjust_tie_points`]).
    pub level: bool,
}

impl Default for TargetParams {
    fn default() -> Self {
        TargetParams { tolerance: 0.05, min_matches: 4, max_targets: 40, level: false }
    }
}

/// Scans placed from their targets.
#[derive(Debug, Clone)]
pub struct TargetPlacement {
    /// `world_from_scan`; None for a scan that shares too few targets with the others.
    pub poses: Vec<Option<Mat4>>,
    /// The targets seen from two or more placed scans.
    pub ties: Vec<TiePoint>,
    /// Per tie point, the index of each observation in the list of its scan.
    pub members: Vec<Vec<usize>>,
    /// The pairs of scans whose targets matched, with the match (`j` from `i`).
    pub pairs: Vec<(usize, usize, ReflectorMatch)>,
    /// Residuals and RMS of the final adjustment, as in [`TieAdjustment`].
    pub residuals: Vec<Vec<f64>>,
    /// RMS residual (m).
    pub rmse: f64,
}

/// Group the targets of the placed scans that lie within `tolerance` of each
/// other: the tie points two or more scans share, and the place of each
/// observation in the list of its scan. A target joins the nearest group
/// that has none of its scan yet.
pub fn link_targets(targets: &[Vec<Point>], poses: &[Option<Mat4>], tolerance: f64) -> (Vec<TiePoint>, Vec<Vec<usize>>) {
    let mut seen: Vec<(usize, usize, Point)> = Vec::new();
    for (scan, (list, pose)) in targets.iter().zip(poses).enumerate() {
        if let Some(pose) = pose {
            seen.extend(transform_points(pose, list).into_iter().enumerate().map(|(k, p)| (scan, k, p)));
        }
    }
    // The closest pairs first, so that a group forms round targets that agree.
    let mut close: Vec<(f64, usize, usize)> = Vec::new();
    for a in 0..seen.len() {
        for b in a + 1..seen.len() {
            let d = distance(&seen[a].2, &seen[b].2);
            if seen[a].0 != seen[b].0 && d <= tolerance {
                close.push((d, a, b));
            }
        }
    }
    close.sort_by(|a, b| a.0.total_cmp(&b.0).then((a.1, a.2).cmp(&(b.1, b.2))));
    let mut group: Vec<usize> = (0..seen.len()).collect();
    let mut members: Vec<Vec<usize>> = (0..seen.len()).map(|k| vec![k]).collect();
    for (_, a, b) in close {
        let (ga, gb) = (group[a], group[b]);
        if ga == gb || members[ga].iter().any(|&x| members[gb].iter().any(|&y| seen[x].0 == seen[y].0)) {
            continue;
        }
        let moved = std::mem::take(&mut members[gb]);
        for &k in &moved {
            group[k] = ga;
        }
        members[ga].extend(moved);
    }
    let mut groups: Vec<Vec<usize>> = members.into_iter().filter(|m| m.len() > 1).collect();
    for g in &mut groups {
        g.sort_unstable();
    }
    groups.sort();
    let ties = groups.iter().enumerate().map(|(k, g)| TiePoint { name: format!("T{}", k + 1), observations: g.iter().map(|&m| Observation { scan: seen[m].0, point: targets[seen[m].0][seen[m].1] }).collect() }).collect();
    (ties, groups.iter().map(|g| g.iter().map(|&m| seen[m].1).collect()).collect())
}

/// Match the targets of two levelled scans, `transform` taking `src` into `dst`.
///
/// Two targets fix the heading and the position of a levelled scan, so every
/// pair of `src` is tried against the pairs of `dst` as far apart along the
/// ground and in height, and the placement that brings most targets within
/// `tolerance` of a partner is kept, ties going to the closer fit. Unlike
/// [`match_reflectors`] this needs no triangle: targets set out along a
/// transect are matched as well.
fn match_level(src: &[Point], dst: &[Point], tolerance: f64, min_matches: usize) -> Result<ReflectorMatch> {
    /// Least distance apart along the ground of a pair that gives a heading (m).
    const APART: f64 = 1.0;
    let mut best = ReflectorMatch { transform: Matrix4::identity(), n_inliers: 0, rmse: f64::INFINITY, correspondences: Vec::new(), success: false };
    let apart = |a: &Point, b: &Point| ((b[0] - a[0]).hypot(b[1] - a[1]), b[2] - a[2]);
    // One to one, the closest first.
    let partners = |t: &Mat4| {
        let mut near: Vec<(f64, usize, usize)> = Vec::new();
        for (a, q) in transform_points(t, src).iter().enumerate() {
            near.extend(dst.iter().enumerate().map(|(b, w)| (distance(q, w), a, b)).filter(|(d, ..)| *d <= tolerance));
        }
        near.sort_by(|x, y| x.0.total_cmp(&y.0).then((x.1, x.2).cmp(&(y.1, y.2))));
        let mut pairs: Vec<[usize; 2]> = Vec::new();
        for (_, a, b) in near {
            if pairs.iter().all(|p| p[0] != a && p[1] != b) {
                pairs.push([a, b]);
            }
        }
        pairs
    };
    for a in 0..src.len() {
        for b in a + 1..src.len() {
            let (along, up) = apart(&src[a], &src[b]);
            if along.is_nan() || along < APART {
                continue;
            }
            for i in 0..dst.len() {
                for j in (0..dst.len()).filter(|&j| j != i) {
                    let (l, u) = apart(&dst[i], &dst[j]);
                    // Of two targets each off by half the tolerance.
                    if !((l - along).abs() <= tolerance && (u - up).abs() <= tolerance) {
                        continue;
                    }
                    let mut t = kabsch_2d_yaw(&[src[a], src[b]], &[dst[i], dst[j]], None)?;
                    let mut pairs = partners(&t);
                    // What two targets are off by is spread over all of them.
                    for _ in 0..2 {
                        if pairs.len() < 2 {
                            break;
                        }
                        let (from, to): (Vec<Point>, Vec<Point>) = pairs.iter().map(|p| (src[p[0]], dst[p[1]])).unzip();
                        let again = kabsch_2d_yaw(&from, &to, None)?;
                        let more = partners(&again);
                        if more.len() < pairs.len() {
                            break;
                        }
                        (t, pairs) = (again, more);
                    }
                    if pairs.len() < min_matches || pairs.len() < best.n_inliers {
                        continue;
                    }
                    let moved = transform_points(&t, src);
                    let rmse = (pairs.iter().map(|p| distance(&moved[p[0]], &dst[p[1]]).powi(2)).sum::<f64>() / pairs.len() as f64).sqrt();
                    if pairs.len() > best.n_inliers || rmse < best.rmse {
                        best = ReflectorMatch { transform: t, n_inliers: pairs.len(), rmse, correspondences: pairs, success: true };
                    }
                }
            }
        }
    }
    Ok(best)
}

/// Place scans from their targets alone.
///
/// `targets` are those of each scan in its own frame, the most certain
/// first. `held` are scans whose pose is known, at least one. Every pair of
/// scans is matched by the distances between their targets
/// ([`match_reflectors`], or for levelled scans two at a time, which also
/// places scans whose targets stand along one line); the scans are then placed
/// outwards from the held ones, over the pair with the most targets in common each time, and all
/// adjusted together on the targets that meet ([`adjust_tie_points`]).
///
/// # Errors
/// If no scan is held, or `held` names one that does not exist.
pub fn place_from_targets(targets: &[Vec<Point>], held: &[(usize, Mat4)], p: &TargetParams) -> Result<TargetPlacement> {
    let n = targets.len();
    if held.is_empty() || held.iter().any(|(k, _)| *k >= n) {
        return Err(Error::invalid("placing scans from targets needs at least one scan of the survey held"));
    }
    let targets: Vec<Vec<Point>> = targets.iter().map(|t| t.iter().take(p.max_targets).copied().collect()).collect();
    let tried: Vec<(usize, usize)> = (0..n).flat_map(|i| (i + 1..n).map(move |j| (i, j))).collect();
    let matched: Vec<Option<(usize, usize, ReflectorMatch)>> = tried
        .par_iter()
        .panic_fuse()
        .map(|&(i, j)| {
            crate::util::progress::check();
            let m = if p.level { match_level(&targets[i], &targets[j], p.tolerance, p.min_matches.max(3))? } else { match_reflectors(&targets[i], &targets[j], p.tolerance, p.min_matches.max(3) as i64, 0.6 * p.tolerance)? };
            Ok(m.success.then_some((i, j, m)))
        })
        .collect::<Result<_>>()?;
    let mut pairs: Vec<(usize, usize, ReflectorMatch)> = matched.into_iter().flatten().collect();
    pairs.sort_by(|a, b| b.2.n_inliers.cmp(&a.2.n_inliers).then(a.2.rmse.total_cmp(&b.2.rmse)).then((a.0, a.1).cmp(&(b.0, b.1))));

    let mut poses: Vec<Option<Mat4>> = vec![None; n];
    for (k, pose) in held {
        poses[*k] = Some(*pose);
    }
    // `pairs` is in order of preference: the first that reaches a new scan is taken.
    while let Some((i, j, m)) = pairs.iter().find(|(i, j, _)| poses[*i].is_some() != poses[*j].is_some()) {
        match (poses[*i], poses[*j]) {
            (Some(pose), None) => poses[*j] = Some(pose * invert(&m.transform)),
            (None, Some(pose)) => poses[*i] = Some(pose * m.transform),
            _ => unreachable!("one of the two is placed"),
        }
    }

    let is_held: Vec<bool> = (0..n).map(|k| held.iter().any(|(h, _)| *h == k)).collect();
    let mut out = (Vec::new(), Vec::new(), Vec::new(), f64::NAN);
    // Linked where the chain of pairs put them, which drifts; adjusted; then linked again where they are.
    for tolerance in [3.0 * p.tolerance, p.tolerance, p.tolerance] {
        let (ties, members) = link_targets(&targets, &poses, tolerance);
        let start: Vec<Mat4> = poses.iter().map(|m| m.unwrap_or_else(Matrix4::identity)).collect();
        let adjusted = adjust_tie_points(&start, &is_held, &ties, p.level)?;
        for k in 0..n {
            if adjusted.solved[k] && poses[k].is_some() {
                poses[k] = Some(adjusted.poses[k]);
            }
        }
        out = (ties, members, adjusted.residuals, adjusted.rmse);
    }
    let (ties, members, residuals, rmse) = out;
    Ok(TargetPlacement { poses, ties, members, pairs, residuals, rmse })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::coreg::transforms::{se3_exp, transform_difference, yaw_transform};
    use crate::util::nprandom::Generator;
    use nalgebra::Vector6;

    fn places_of(n: usize, rng: &mut Generator) -> Vec<Point> {
        (0..n).map(|_| [rng.uniform(-15.0, 15.0), rng.uniform(-15.0, 15.0), rng.uniform(-1.0, 3.0)]).collect()
    }

    fn poses_of(n: usize, rng: &mut Generator, level: bool) -> Vec<Mat4> {
        (0..n)
            .map(|k| {
                if k == 0 {
                    Matrix4::identity()
                } else if level {
                    yaw_transform(rng.uniform(-3.0, 3.0), rng.uniform(-9.0, 9.0), rng.uniform(-9.0, 9.0), rng.uniform(-1.0, 1.0))
                } else {
                    se3_exp(&Vector6::new(rng.uniform(-0.1, 0.1), rng.uniform(-0.1, 0.1), rng.uniform(-3.0, 3.0), rng.uniform(-9.0, 9.0), rng.uniform(-9.0, 9.0), rng.uniform(-1.0, 1.0)))
                }
            })
            .collect()
    }

    fn see(world: &[Point], pose: &Mat4, noise: f64, rng: &mut Generator) -> Vec<Point> {
        transform_points(&invert(pose), world).iter().map(|p| p.map(|v| v + noise * rng.uniform(-1.0, 1.0))).collect()
    }

    #[test]
    fn a_chain_of_scans_is_adjusted_together() {
        let mut rng = Generator::new(4);
        for level in [false, true] {
            let (world, truth) = (places_of(12, &mut rng), poses_of(4, &mut rng, level));
            let seen: Vec<Vec<Point>> = truth.iter().map(|t| see(&world, t, 0.0, &mut rng)).collect();
            // Scan k sees places 3k to 3k + 5: each shares three with the next, the last none with the first.
            let ties: Vec<TiePoint> = (0..12).map(|w| TiePoint { name: format!("{w}"), observations: (0..4).filter(|k| (3 * k..3 * k + 6).contains(&w)).map(|k| Observation { scan: k, point: seen[k][w] }).collect() }).collect();
            let start = vec![Matrix4::identity(); 4];
            let a = adjust_tie_points(&start, &[true, false, false, false], &ties, level).unwrap();
            assert!(a.solved.iter().all(|s| *s) && a.rmse < 1e-8, "{level} {}", a.rmse);
            for (p, t) in a.poses.iter().zip(&truth) {
                let (turn, off) = transform_difference(p, t);
                assert!(turn < 1e-7 && off < 1e-6, "{turn} {off}");
            }
        }
    }

    #[test]
    fn noise_is_shared_out_and_a_held_scan_stays() {
        let mut rng = Generator::new(9);
        let (world, truth) = (places_of(8, &mut rng), poses_of(3, &mut rng, false));
        let seen: Vec<Vec<Point>> = truth.iter().map(|t| see(&world, t, 0.005, &mut rng)).collect();
        let ties: Vec<TiePoint> = (0..8).map(|w| TiePoint { name: String::new(), observations: (0..3).map(|k| Observation { scan: k, point: seen[k][w] }).collect() }).collect();
        let a = adjust_tie_points(&truth, &[true, false, true], &ties, false).unwrap();
        assert_eq!((a.poses[0], a.poses[2]), (truth[0], truth[2]));
        assert!(a.rmse < 0.008 && transform_difference(&a.poses[1], &truth[1]).1 < 0.01);
        // At the minimum a small move of the free scan only makes it worse.
        let cost = |pose: Mat4| -> f64 {
            let poses = [truth[0], pose, truth[2]];
            ties.iter().map(|t| { let q: Vec<Vector3<f64>> = t.observations.iter().map(|o| vector(&transform_points(&poses[o.scan], &[o.point])[0])).collect(); let m = q.iter().sum::<Vector3<f64>>() / 3.0; q.iter().map(|v| (v - m).norm_squared()).sum::<f64>() }).sum()
        };
        let best = cost(a.poses[1]);
        for k in 0..6 {
            for s in [-1e-4, 1e-4] {
                let mut xi = Vector6::zeros();
                xi[k] = s;
                assert!(cost(se3_exp(&xi) * a.poses[1]) >= best);
            }
        }
    }

    #[test]
    fn too_few_ties_leave_a_scan_where_it_is() {
        let tie = |p: Point| TiePoint { name: String::new(), observations: vec![Observation { scan: 0, point: p }, Observation { scan: 1, point: [p[0] - 1.0, p[1], p[2]] }] };
        let line: Vec<TiePoint> = (0..4).map(|k| tie([k as f64, 0.0, 0.0])).collect();
        let start = [Matrix4::identity(), yaw_transform(0.3, 5.0, 0.0, 0.0)];
        // On one line: enough for a levelled scan, not for one free to tilt.
        let a = adjust_tie_points(&start, &[true, false], &line, false).unwrap();
        assert!(!a.solved[1] && a.poses[1] == start[1] && a.residuals[0][0].is_nan() && a.rmse.is_nan());
        let a = adjust_tie_points(&start, &[true, false], &line, true).unwrap();
        assert!(a.solved[1] && (a.poses[1][(0, 3)] - 1.0).abs() < 1e-9);
        assert!(!adjust_tie_points(&start, &[true, false], &line[..1], true).unwrap().solved[1]);
        assert!(adjust_tie_points(&start, &[false, false], &line, true).is_err());
        let twice = TiePoint { name: "a".into(), observations: vec![Observation { scan: 1, point: [0.0; 3] }; 2] };
        assert!(adjust_tie_points(&start, &[true, false], &[twice], true).is_err());
    }

    #[test]
    fn scans_are_placed_from_unlabelled_targets() {
        let mut rng = Generator::new(21);
        let (world, truth) = (places_of(14, &mut rng), poses_of(5, &mut rng, false));
        let mut targets: Vec<Vec<Point>> = truth
            .iter()
            .enumerate()
            .map(|(k, t)| {
                // Part of the targets each, from another end of the list, with false ones among them.
                let mine: Vec<Point> = (0..9).map(|w| world[(w + 2 * k) % 14]).rev().collect();
                let mut seen = see(&mine, t, 0.003, &mut rng);
                seen.extend(places_of(3, &mut rng));
                seen
            })
            .collect();
        // A scan that sees nothing the others do.
        targets.push(places_of(6, &mut rng));
        let r = place_from_targets(&targets, &[(0, truth[0])], &TargetParams::default()).unwrap();
        for (p, t) in r.poses.iter().zip(&truth) {
            let (_, off) = transform_difference(&p.expect("placed"), t);
            assert!(off < 0.01, "{off}");
        }
        assert!(r.poses[5].is_none());
        assert!(r.ties.len() >= 12 && r.rmse < 0.006, "{} {}", r.ties.len(), r.rmse);
        for (t, m) in r.ties.iter().zip(&r.members) {
            for (o, k) in t.observations.iter().zip(m) {
                assert_eq!(targets[o.scan][*k], o.point);
            }
        }
        assert!(place_from_targets(&targets, &[], &TargetParams::default()).is_err());
    }

    /// Targets along a transect, as they are often set out: no three of them
    /// make a triangle, and levelled scans are placed on them all the same.
    #[test]
    fn levelled_scans_are_placed_from_targets_along_a_line() {
        let mut rng = Generator::new(8);
        let line: Vec<Point> = [-24.0, -14.6, -9.8, -5.5, 0.4, 4.6, 7.7, 9.1].iter().map(|x| [*x, 0.02 * x, 0.11 * x]).collect();
        let truth = poses_of(3, &mut rng, true);
        let targets: Vec<Vec<Point>> = truth
            .iter()
            .enumerate()
            .map(|(k, t)| {
                let mut seen = see(&line[k..k + 6], t, 0.008, &mut rng);
                // One that no other scan sees, off the line.
                seen.push(places_of(1, &mut rng)[0]);
                seen
            })
            .collect();
        let level = TargetParams { level: true, ..Default::default() };
        let r = place_from_targets(&targets, &[(0, truth[0])], &level).unwrap();
        for (p, t) in r.poses.iter().zip(&truth) {
            let (turn, off) = transform_difference(&p.expect("placed"), t);
            assert!(off < 0.02 && turn < 0.002, "{off} {turn}");
        }
        // Without that the roll about the line is open, and nothing is claimed.
        let r = place_from_targets(&targets, &[(0, truth[0])], &TargetParams::default()).unwrap();
        assert!(r.poses[1].is_none() && r.poses[2].is_none());
        // Off the line both ways agree, among false targets.
        let (world, truth) = (places_of(14, &mut rng), poses_of(2, &mut rng, true));
        let targets: Vec<Vec<Point>> = truth.iter().map(|t| see(&world, t, 0.003, &mut rng).into_iter().chain(places_of(8, &mut rng)).collect()).collect();
        for p in [level, TargetParams::default()] {
            let r = place_from_targets(&targets, &[(0, truth[0])], &p).unwrap();
            assert!(transform_difference(&r.poses[1].unwrap(), &truth[1]).1 < 0.01 && r.ties.len() == 14);
        }
    }
}
