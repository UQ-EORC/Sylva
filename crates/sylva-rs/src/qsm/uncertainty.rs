// Sylva: LiDAR processing for forest ecology and remote sensing research.
// Copyright (C) 2026 Tim Devereux, The University of Queensland.
// Free software under the GNU General Public License v3.0 or later;
// see the LICENSE file. There is no warranty, to the extent permitted by law.
//! Measurement uncertainty of the points a cylinder model rests on.
//!
//! The position of a return is uncertain across the beam by the width of the
//! footprint and along it by the ranging noise plus the footprint's reach
//! along a tilted surface (Verhoeven et al. 2026):
//!
//! ```text
//! sigma_radial = (beam_diameter + range * tan(beam_divergence)) / 2
//! sigma_range  = range_sigma + sigma_radial * tan(incidence)
//! ```
//!
//! [`point_sigmas`] gives both for every point, with the incidence angle read
//! from the cylinder the point lies on. [`radius_sigmas`] carries them to the
//! radius of each cylinder through a circle fitted to the cylinder's own
//! points, so that a cylinder seen from one side, from far off or by few
//! points has the wide radius uncertainty its points give it.
//! [`matched_radii`] finds, for each cylinder of one model, the radius another
//! model of the same tree has in that place, which is how the spread of the
//! radii over repeated fits is taken.
//!
//! These describe precision under the beam model alone. Registration error,
//! surface roughness, wind and occlusion are not in them.

use rayon::prelude::*;

use crate::filters::knn;
use crate::qsm::{Cylinder, Qsm};
use crate::transform::{add, dot, norm, scale, sub};
use crate::{Error, Point, Result};

/// Beam geometry and ranging noise of the scanner.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BeamParams {
    /// Beam diameter at the exit (m), as the width that holds one standard
    /// deviation either side of the axis.
    pub diameter: f64,
    /// Full divergence angle (rad) of that width.
    pub divergence: f64,
    /// Ranging noise on a surface square to the beam (m).
    pub range_sigma: f64,
    /// Greatest incidence angle (deg): steeper angles, and points off the
    /// model, take this one.
    pub max_incidence: f64,
    /// Farthest a point may be from a cylinder's surface (m) to be read as
    /// lying on it.
    pub max_distance: f64,
}

impl Default for BeamParams {
    fn default() -> Self {
        BeamParams { diameter: 0.0035, divergence: 0.000175, range_sigma: 0.003, max_incidence: 80.0, max_distance: 0.05 }
    }
}

impl BeamParams {
    /// Checks every setting, naming the first bad one.
    pub fn check(&self) -> Result<()> {
        for (name, v) in [("beam_diameter", self.diameter), ("beam_divergence", self.divergence), ("range_sigma", self.range_sigma), ("max_distance", self.max_distance)] {
            if !(v >= 0.0 && v.is_finite()) {
                return Err(Error::invalid(format!("{name} must be zero or positive, got {v}")));
            }
        }
        if !(self.max_incidence > 0.0 && self.max_incidence < 90.0) {
            return Err(Error::invalid(format!("max_incidence must be between 0 and 90 degrees, got {}", self.max_incidence)));
        }
        Ok(())
    }

    /// Standard deviation across the beam at `range` (m).
    pub fn radial(&self, range: f64) -> f64 {
        0.5 * (self.diameter + range * self.divergence.tan())
    }
}

/// Per-point uncertainties from [`point_sigmas`].
#[derive(Debug, Clone, Default, PartialEq)]
pub struct PointSigmas {
    /// Cylinder each point lies on; -1 for a point off the model.
    pub cylinder: Vec<i64>,
    /// Standard deviation across the beam (m).
    pub radial: Vec<f64>,
    /// Standard deviation along the beam (m).
    pub range: Vec<f64>,
    /// Incidence angle between the beam and the surface normal (deg).
    pub incidence: Vec<f64>,
    /// Standard deviation along the surface normal (m): what moves a fitted
    /// radius.
    pub normal: Vec<f64>,
}

fn cross(a: &Point, b: &Point) -> Point {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

/// Foot of `p` on the axis segment of `c`: the vector from the foot to `p`
/// and the distance along the axis, clamped to the cylinder.
fn from_axis(c: &Cylinder, p: &Point) -> (Point, f64) {
    let t = dot(&sub(p, &c.start), &c.axis).clamp(0.0, c.length.max(0.0));
    (sub(p, &add(&c.start, &scale(&c.axis, t))), t)
}

/// Points along every cylinder axis, no further apart than `step`, with the
/// cylinder each belongs to.
fn axis_samples(q: &Qsm, step: f64) -> (Vec<Point>, Vec<usize>) {
    let (mut pts, mut owner) = (Vec::new(), Vec::new());
    for (i, c) in q.cylinders.iter().enumerate() {
        if !(c.length.is_finite() && c.start.iter().all(|v| v.is_finite()) && c.axis.iter().all(|v| v.is_finite())) {
            continue;
        }
        let n = (c.length / step).ceil().max(1.0) as usize;
        for j in 0..=n {
            pts.push(add(&c.start, &scale(&c.axis, c.length * j as f64 / n as f64)));
            owner.push(i);
        }
    }
    (pts, owner)
}

/// Points on every cylinder's surface, no further apart than `step` along it
/// or round it, with the cylinder each belongs to. A point on a thick stem is
/// a radius away from the stem's axis and may be nearer the axis of a branch
/// leaving it, so the cylinder a point lies on is looked for among surfaces.
fn surface_samples(q: &Qsm, step: f64) -> (Vec<Point>, Vec<usize>) {
    let (mut pts, mut owner) = (Vec::new(), Vec::new());
    for (i, c) in q.cylinders.iter().enumerate() {
        let la = norm(&c.axis);
        if !(c.length.is_finite() && c.radius.is_finite() && c.radius >= 0.0 && la > 1e-9 && c.start.iter().all(|v| v.is_finite())) {
            continue;
        }
        let axis = scale(&c.axis, 1.0 / la);
        let seed = if axis[2].abs() < 0.9 { [0.0, 0.0, 1.0] } else { [1.0, 0.0, 0.0] };
        let u = cross(&axis, &seed);
        let u = scale(&u, 1.0 / norm(&u));
        let v = cross(&axis, &u);
        let along = (c.length / step).ceil().max(1.0) as usize;
        let round = ((std::f64::consts::TAU * c.radius / step).ceil() as usize).max(6);
        for j in 0..=along {
            let centre = add(&c.start, &scale(&c.axis, c.length * j as f64 / along as f64));
            for k in 0..round {
                let (s, co) = (std::f64::consts::TAU * k as f64 / round as f64).sin_cos();
                pts.push(add(&centre, &add(&scale(&u, c.radius * co), &scale(&v, c.radius * s))));
                owner.push(i);
            }
        }
    }
    (pts, owner)
}

/// Samples nearest each query looked at when choosing its cylinder.
const CANDIDATES: usize = 8;
/// Spacing of the axis samples (m).
const AXIS_STEP: f64 = 0.05;

/// Uncertainty of every point from the beam that measured it. `origins` holds
/// the scanner position of each point. A point within `max_distance` of a
/// cylinder's surface takes its incidence angle from that surface (the
/// nearest one when several are near); any other point, and any angle past
/// `max_incidence`, takes `max_incidence`.
pub fn point_sigmas(xyz: &[Point], origins: &[Point], qsm: &Qsm, beam: &BeamParams) -> Result<PointSigmas> {
    beam.check()?;
    qsm.check()?;
    if origins.len() != xyz.len() {
        return Err(Error::invalid(format!("origins has {} rows but there are {} points", origins.len(), xyz.len())));
    }
    let (samples, owner) = surface_samples(qsm, AXIS_STEP);
    let near = if samples.is_empty() { Vec::new() } else { knn(&samples, xyz, CANDIDATES).1 };
    let max_alpha = beam.max_incidence.to_radians();
    let rows: Vec<(i64, f64, f64, f64, f64)> = xyz
        .par_iter()
        .enumerate()
        .map(|(i, p)| {
            let beam_vec = sub(p, &origins[i]);
            let range = norm(&beam_vec);
            let radial = beam.radial(range);
            let mut best: Option<(usize, f64, Point)> = None;
            if !samples.is_empty() {
                let mut seen = [usize::MAX; CANDIDATES];
                for (j, &s) in near[i * CANDIDATES..(i + 1) * CANDIDATES].iter().enumerate() {
                    if s < 0 {
                        continue;
                    }
                    let k = owner[s as usize];
                    if seen[..j].contains(&k) {
                        continue;
                    }
                    seen[j] = k;
                    let c = &qsm.cylinders[k];
                    let (v, _) = from_axis(c, p);
                    let off = (norm(&v) - c.radius).abs();
                    if off <= beam.max_distance && best.as_ref().is_none_or(|b| off < b.1) {
                        best = Some((k, off, v));
                    }
                }
            }
            let mut alpha = max_alpha;
            let mut cylinder = -1;
            if let Some((k, _, v)) = best {
                cylinder = k as i64;
                // The normal is the part of the offset square to the axis.
                let axis = &qsm.cylinders[k].axis;
                let n = sub(&v, &scale(axis, dot(&v, axis)));
                let (ln, lb) = (norm(&n), range);
                if ln > 1e-9 && lb > 1e-9 {
                    let a = (dot(&n, &beam_vec).abs() / (ln * lb)).clamp(0.0, 1.0).acos();
                    alpha = a.min(max_alpha);
                }
            }
            let along = beam.range_sigma + radial * alpha.tan();
            let normal = ((along * alpha.cos()).powi(2) + (radial * alpha.sin()).powi(2)).sqrt();
            (cylinder, radial, along, alpha.to_degrees(), normal)
        })
        .collect();
    let mut out = PointSigmas::default();
    for (c, r, a, i, n) in rows {
        out.cylinder.push(c);
        out.radial.push(r);
        out.range.push(a);
        out.incidence.push(i);
        out.normal.push(n);
    }
    Ok(out)
}

/// Inverse of a symmetric 3x3 matrix, `None` when it is singular for the
/// purpose (a determinant small beside its diagonal).
fn invert3(m: &[[f64; 3]; 3]) -> Option<[[f64; 3]; 3]> {
    let c = |i: usize, j: usize| {
        let (a, b) = ((i + 1) % 3, (i + 2) % 3);
        let (p, q) = ((j + 1) % 3, (j + 2) % 3);
        m[a][p] * m[b][q] - m[a][q] * m[b][p]
    };
    let det = m[0][0] * c(0, 0) + m[0][1] * c(0, 1) + m[0][2] * c(0, 2);
    let size = m[0][0] * m[1][1] * m[2][2];
    if !(det.is_finite() && size > 0.0 && det > 1e-12 * size) {
        return None;
    }
    let mut inv = [[0.0; 3]; 3];
    for (i, row) in inv.iter_mut().enumerate() {
        for (j, v) in row.iter_mut().enumerate() {
            *v = c(j, i) / det;
        }
    }
    Some(inv)
}

/// Fewest points on a cylinder for its radius uncertainty to be given.
const MIN_POINTS: usize = 5;

/// Standard uncertainty of each cylinder's radius (m) from the points on it.
///
/// A circle `(cx, cy, r)` fitted to points at angles `theta_i` about the axis
/// moves with a point's offset along its normal by the row
/// `[cos theta_i, sin theta_i, 1]`. With each point weighted by the inverse of
/// its normal variance the covariance of the fit is the inverse of the summed
/// outer products, and the radius uncertainty the root of its last diagonal
/// term. Points on one side only leave the radius and the centre tied
/// together, which is why a partial arc gives a wide uncertainty. NaN for a
/// cylinder with fewer than five points, with no measured radius
/// (`n_points` of 0), or with points too close in angle to tell.
pub fn radius_sigmas(xyz: &[Point], qsm: &Qsm, sigmas: &PointSigmas) -> Result<Vec<f64>> {
    if sigmas.cylinder.len() != xyz.len() || sigmas.normal.len() != xyz.len() {
        return Err(Error::invalid("the point uncertainties do not match the points"));
    }
    let n = qsm.len();
    let mut members: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (i, &c) in sigmas.cylinder.iter().enumerate() {
        if c >= 0 && (c as usize) < n {
            members[c as usize].push(i);
        }
    }
    Ok(members
        .par_iter()
        .enumerate()
        .map(|(k, idx)| {
            let c = &qsm.cylinders[k];
            if c.n_points == 0 || idx.len() < MIN_POINTS {
                return f64::NAN;
            }
            // Two directions square to the axis.
            let seed = if c.axis[2].abs() < 0.9 { [0.0, 0.0, 1.0] } else { [1.0, 0.0, 0.0] };
            let u = cross(&c.axis, &seed);
            let lu = norm(&u);
            if lu.is_nan() || lu <= 1e-9 {
                return f64::NAN;
            }
            let u = scale(&u, 1.0 / lu);
            let v = cross(&c.axis, &u);
            let mut m = [[0.0f64; 3]; 3];
            for &i in idx {
                let s = sigmas.normal[i];
                if !(s > 0.0 && s.is_finite()) {
                    continue;
                }
                let (off, _) = from_axis(c, &xyz[i]);
                let (x, y) = (dot(&off, &u), dot(&off, &v));
                let l = x.hypot(y);
                if l.is_nan() || l <= 1e-9 {
                    continue;
                }
                let row = [x / l, y / l, 1.0];
                let w = 1.0 / (s * s);
                for a in 0..3 {
                    for b in 0..3 {
                        m[a][b] += w * row[a] * row[b];
                    }
                }
            }
            match invert3(&m) {
                Some(inv) if inv[2][2] >= 0.0 => inv[2][2].sqrt(),
                _ => f64::NAN,
            }
        })
        .collect())
}

/// Radius another model has where each cylinder of `reference` is: that of
/// the cylinder of `other` whose axis passes nearest the reference cylinder's
/// middle, when it passes within `tolerance` or the reference radius
/// (whichever is larger) and the two axes are within `max_angle` degrees.
/// NaN where `other` has no such cylinder.
pub fn matched_radii(reference: &Qsm, other: &Qsm, tolerance: f64, max_angle: f64) -> Result<Vec<f64>> {
    reference.check()?;
    other.check()?;
    if !(tolerance >= 0.0 && tolerance.is_finite()) {
        return Err(Error::invalid(format!("tolerance must be zero or positive, got {tolerance}")));
    }
    if !(max_angle > 0.0 && max_angle <= 90.0) {
        return Err(Error::invalid(format!("max_angle must be between 0 and 90 degrees, got {max_angle}")));
    }
    let (samples, owner) = axis_samples(other, AXIS_STEP);
    if samples.is_empty() {
        return Ok(vec![f64::NAN; reference.len()]);
    }
    let mids: Vec<Point> = reference.cylinders.iter().map(|c| add(&c.start, &scale(&c.axis, c.length / 2.0))).collect();
    let near = knn(&samples, &mids, CANDIDATES).1;
    let min_cos = max_angle.to_radians().cos();
    Ok(reference
        .cylinders
        .par_iter()
        .enumerate()
        .map(|(i, c)| {
            if !mids[i].iter().all(|v| v.is_finite()) {
                return f64::NAN;
            }
            let reach = tolerance.max(c.radius);
            let mut best: Option<(f64, f64)> = None;
            for &s in &near[i * CANDIDATES..(i + 1) * CANDIDATES] {
                if s < 0 {
                    continue;
                }
                let o = &other.cylinders[owner[s as usize]];
                let d = norm(&from_axis(o, &mids[i]).0);
                let cos = dot(&c.axis, &o.axis).abs() / (norm(&c.axis) * norm(&o.axis)).max(1e-18);
                if d <= reach && cos >= min_cos && best.is_none_or(|b| d < b.0) {
                    best = Some((d, o.radius));
                }
            }
            best.map_or(f64::NAN, |b| b.1)
        })
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::{PI, TAU};

    fn stem(radius: f64) -> Qsm {
        Qsm { cylinders: (0..4).map(|k| Cylinder { start: [0.0, 0.0, k as f64 * 0.5], axis: [0.0, 0.0, 1.0], length: 0.5, radius, parent: k as i64 - 1, branch_order: 0, branch_id: 0, n_points: 100 }).collect() }
    }

    /// Points on the surface over `arc` radians centred on +x, at height 0.25.
    fn ring(radius: f64, arc: f64, n: usize) -> Vec<Point> {
        (0..n).map(|i| {
            let t = -arc / 2.0 + arc * (i as f64 + 0.5) / n as f64;
            [radius * t.cos(), radius * t.sin(), 0.25]
        }).collect()
    }

    #[test]
    fn the_beam_widens_with_range_and_with_a_glancing_hit() {
        let q = stem(0.1);
        let beam = BeamParams::default();
        // Square on from 5 m and from 50 m, and a glancing hit from 5 m.
        let xyz = vec![[0.1, 0.0, 0.25], [0.1, 0.0, 0.25], [0.1 * 70f64.to_radians().cos(), 0.1 * 70f64.to_radians().sin(), 0.25]];
        let origins = vec![[5.1, 0.0, 0.25], [50.1, 0.0, 0.25], [5.0, 0.1 * 70f64.to_radians().sin(), 0.25]];
        let s = point_sigmas(&xyz, &origins, &q, &beam).unwrap();
        assert_eq!(s.cylinder, vec![0, 0, 0]);
        assert!((s.radial[0] - 0.5 * (0.0035 + 5.0 * 0.000175f64.tan())).abs() < 1e-12);
        assert!(s.radial[1] > 2.0 * s.radial[0]);
        assert!(s.incidence[0] < 1e-6 && (s.range[0] - beam.range_sigma).abs() < 1e-9);
        assert!((s.incidence[2] - 70.0).abs() < 0.5, "{}", s.incidence[2]);
        assert!(s.range[2] > s.range[0] + s.radial[2] * 2.0);
        // A point off the model takes the greatest angle.
        let off = point_sigmas(&[[3.0, 0.0, 0.25]], &[[8.0, 0.0, 0.25]], &q, &beam).unwrap();
        assert_eq!(off.cylinder, vec![-1]);
        assert!((off.incidence[0] - 80.0).abs() < 1e-9);
        assert!(point_sigmas(&xyz, &origins[..2], &q, &beam).is_err());
        assert!(point_sigmas(&xyz, &origins, &q, &BeamParams { max_incidence: 90.0, ..beam }).is_err());
    }

    #[test]
    fn stem_points_beside_a_branch_stay_on_the_stem() {
        // A 0.3 m stem with a thin branch leaving it along +x at 1 m.
        let mut q = Qsm { cylinders: (0..4).map(|k| Cylinder { start: [0.0, 0.0, k as f64 * 0.5], axis: [0.0, 0.0, 1.0], length: 0.5, radius: 0.3, parent: k as i64 - 1, branch_order: 0, branch_id: 0, n_points: 100 }).collect() };
        for k in 0..10 {
            q.cylinders.push(Cylinder { start: [0.1 * k as f64, 0.0, 1.0], axis: [1.0, 0.0, 0.0], length: 0.1, radius: 0.02, parent: if k == 0 { 1 } else { 3 + k as i64 }, branch_order: 1, branch_id: 1, n_points: 30 });
        }
        // Stem surface points round the branch exit, 6 to 15 cm from its axis.
        let mut xyz = Vec::new();
        for dz in [-0.15, -0.06, 0.06, 0.15] {
            for a in [-0.4f64, -0.2, 0.0, 0.2, 0.4] {
                xyz.push([0.3 * a.cos(), 0.3 * a.sin(), 1.0 + dz]);
            }
        }
        let origins = vec![[6.0, 0.0, 1.0]; xyz.len()];
        let s = point_sigmas(&xyz, &origins, &q, &BeamParams::default()).unwrap();
        assert!(s.cylinder.iter().all(|&c| (0..4).contains(&c)), "{:?}", s.cylinder);
        assert!(s.incidence.iter().all(|&i| i < 30.0), "{:?}", s.incidence);
    }

    #[test]
    fn a_full_ring_fixes_the_radius_and_a_part_arc_does_not() {
        let q = stem(0.1);
        let n = 400;
        let sigma = 0.004;
        let of = |arc: f64| {
            let xyz = ring(0.1, arc, n);
            let s = PointSigmas { cylinder: vec![0; n], radial: vec![sigma; n], range: vec![sigma; n], incidence: vec![0.0; n], normal: vec![sigma; n] };
            radius_sigmas(&xyz, &q, &s).unwrap()
        };
        let full = of(TAU);
        // All round, the radius is a mean of the offsets: sigma / sqrt(n).
        assert!((full[0] - sigma / (n as f64).sqrt()).abs() < 1e-6, "{}", full[0]);
        assert!(full[1].is_nan());
        let half = of(PI)[0];
        let sliver = of(PI / 6.0)[0];
        assert!(half > 2.0 * full[0] && sliver > 20.0 * half, "{half} {sliver}");
        // A radius that was not measured has no measurement uncertainty.
        let mut prior = q.clone();
        prior.cylinders[0].n_points = 0;
        let xyz = ring(0.1, TAU, n);
        let s = PointSigmas { cylinder: vec![0; n], radial: vec![sigma; n], range: vec![sigma; n], incidence: vec![0.0; n], normal: vec![sigma; n] };
        assert!(radius_sigmas(&xyz, &prior, &s).unwrap()[0].is_nan());
    }

    #[test]
    fn radii_are_matched_by_place_and_direction() {
        let a = stem(0.1);
        let mut b = stem(0.12);
        for c in &mut b.cylinders {
            c.start[0] += 0.03;
        }
        assert_eq!(matched_radii(&a, &b, 0.05, 45.0).unwrap(), vec![0.12; 4]);
        // Too far to the side, or lying across, is no match.
        for c in &mut b.cylinders {
            c.start[0] += 0.5;
        }
        assert!(matched_radii(&a, &b, 0.05, 45.0).unwrap().iter().all(|r| r.is_nan()));
        let across = Qsm { cylinders: vec![Cylinder { start: [-0.5, 0.0, 0.25], axis: [1.0, 0.0, 0.0], length: 1.0, radius: 0.05, parent: -1, branch_order: 0, branch_id: 0, n_points: 10 }] };
        assert!(matched_radii(&a, &across, 0.05, 45.0).unwrap()[0].is_nan());
        assert!(matched_radii(&a, &Qsm::default(), 0.05, 45.0).unwrap().iter().all(|r| r.is_nan()));
    }
}
