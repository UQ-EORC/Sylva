// Sylva: LiDAR processing for forest ecology and remote sensing research.
// Copyright (C) 2026 Tim Devereux, The University of Queensland.
// Free software under the GNU General Public License v3.0 or later;
// see the LICENSE file. There is no warranty, to the extent permitted by law.
//! Registration spheres: found in a scan by their shape, with no use of the return strength.
//!
//! A point on a sphere of known radius says where the centre is: one radius
//! behind it, along the normal of the surface. Every point of a thinned
//! scan casts that vote. The votes of a sphere meet in one place; those of
//! a trunk of the same radius lie along its axis, and those of flat ground
//! over a sheet. Places where votes gather in a ball are then fitted with a
//! sphere against the points of the full scan, and kept if the fit is
//! close, the side that faces the scanner is covered, and the surface ends
//! where a sphere would.

use std::collections::HashMap;

use nalgebra::{Matrix3, Matrix4, Vector3, Vector4};
use rayon::prelude::*;

use crate::coreg::geometry::{estimate_normals, voxel_centroids};
use crate::error::{Error, Result};
use crate::Point;

/// What a registration sphere looks like in a scan.
#[derive(Debug, Clone, PartialEq)]
pub struct SphereParams {
    /// Radius of the spheres (m).
    pub radius: f64,
    /// Farthest the radius fitted freely may be from `radius` (m).
    pub radius_tolerance: f64,
    /// Largest RMS distance of the points from the fitted surface (m).
    pub max_rmse: f64,
    /// Farthest from the scanner a sphere is looked for (m).
    pub max_range: f64,
    /// Fewest points on a sphere.
    pub min_points: usize,
    /// Least share of the side facing the scanner that carries points (0 to 1).
    pub min_coverage: f64,
}

impl Default for SphereParams {
    /// Spheres of 14.5 cm in diameter, a common size of registration sphere.
    ///
    /// What foliage and forks make up in the scans of a woodland fits as closely
    /// at times, but was not seen to cover more than 0.69 of the side that faces
    /// the scanner; a sphere with nothing before it covers 0.85 or more.
    fn default() -> Self {
        SphereParams { radius: 0.0725, radius_tolerance: 0.008, max_rmse: 0.006, max_range: 25.0, min_points: 40, min_coverage: 0.75 }
    }
}

/// A sphere found in a scan.
#[derive(Debug, Clone, PartialEq)]
pub struct Sphere {
    /// Centre (m), in the frame of the points.
    pub centre: Point,
    /// Radius fitted freely (m); the centre is of the fit with the radius given.
    pub radius: f64,
    /// Points on the surface.
    pub n_points: usize,
    /// RMS distance of those points from the surface (m).
    pub rmse: f64,
    /// Share of the side facing the scanner that carries points.
    pub coverage: f64,
}

fn sub(a: &Point, b: &Point) -> Vector3<f64> {
    Vector3::new(a[0] - b[0], a[1] - b[1], a[2] - b[2])
}

/// Least-squares sphere through `points`: `(centre, radius, rmse)`.
///
/// With `radius` given only the centre is fitted. `start` is where the
/// centre is thought to be; without it the algebraic fit is the start.
/// `None` for fewer than four points, or points that determine no sphere (a plane).
pub fn fit_sphere(points: &[Point], radius: Option<f64>, start: Option<Point>) -> Option<(Point, f64, f64)> {
    if points.len() < 4 {
        return None;
    }
    let n = points.len() as f64;
    let mean = points.iter().fold(Vector3::zeros(), |m, p| m + Vector3::new(p[0], p[1], p[2])) / n;
    let local: Vec<Vector3<f64>> = points.iter().map(|p| Vector3::new(p[0], p[1], p[2]) - mean).collect();
    let (mut c, mut r) = match (start, radius) {
        (Some(s), Some(r)) => (Vector3::new(s[0], s[1], s[2]) - mean, r),
        _ => {
            // |p|^2 = 2 c.p + (r^2 - |c|^2), linear in c and the constant.
            let (mut h, mut g) = (Matrix4::zeros(), Vector4::zeros());
            for p in &local {
                let a = Vector4::new(2.0 * p[0], 2.0 * p[1], 2.0 * p[2], 1.0);
                h += a * a.transpose();
                g += a * p.norm_squared();
            }
            let s = h.cholesky()?.solve(&g);
            let c = Vector3::new(s[0], s[1], s[2]);
            let r2 = s[3] + c.norm_squared();
            if !r2.is_finite() || r2 <= 0.0 {
                return None;
            }
            (c, radius.unwrap_or(r2.sqrt()))
        }
    };
    for _ in 0..30 {
        let step = if radius.is_some() {
            let (mut h, mut g) = (Matrix3::zeros(), Vector3::zeros());
            for p in &local {
                let d = p - c;
                let u = d / d.norm().max(1e-12);
                h += u * u.transpose();
                g += u * (d.norm() - r);
            }
            h.cholesky()?.solve(&g)
        } else {
            let (mut h, mut g) = (Matrix4::zeros(), Vector4::zeros());
            for p in &local {
                let d = p - c;
                let u = d / d.norm().max(1e-12);
                let a = Vector4::new(u[0], u[1], u[2], 1.0);
                h += a * a.transpose();
                g += a * (d.norm() - r);
            }
            let s = h.cholesky()?.solve(&g);
            r += s[3];
            Vector3::new(s[0], s[1], s[2])
        };
        c += step;
        if !step.norm().is_finite() {
            return None;
        }
        if step.norm() < 1e-9 {
            break;
        }
    }
    if !(r.is_finite() && r > 0.0) {
        return None;
    }
    let rmse = (local.iter().map(|p| ((p - c).norm() - r).powi(2)).sum::<f64>() / n).sqrt();
    let c = c + mean;
    Some(([c[0], c[1], c[2]], r, rmse))
}

/// How far from the centre points are gathered for the fit, in radii.
const REACH: f64 = 1.6;

/// Share of the side of a sphere facing `scanner` that carries points: a cap
/// in its middle and two rings of six sectors round it, out to 75 degrees.
fn coverage(centre: &Point, scanner: &Point, on: &[Point]) -> f64 {
    let axis = sub(scanner, centre).normalize();
    let side = if axis[2].abs() < 0.9 { Vector3::z() } else { Vector3::x() };
    let e1 = axis.cross(&side).normalize();
    let e2 = axis.cross(&e1);
    let mut seen = [false; 13];
    for p in on {
        let d = sub(p, centre).normalize();
        let angle = d.dot(&axis).clamp(-1.0, 1.0).acos().to_degrees();
        let sector = ((d.dot(&e2).atan2(d.dot(&e1)) / std::f64::consts::TAU + 0.5) * 6.0).floor().clamp(0.0, 5.0) as usize;
        match angle {
            a if a < 20.0 => seen[0] = true,
            a if a < 50.0 => seen[1 + sector] = true,
            a if a < 75.0 => seen[7 + sector] = true,
            _ => {}
        }
    }
    seen.iter().filter(|s| **s).count() as f64 / seen.len() as f64
}

/// Fit a sphere near `start` to the points round it, and judge it.
fn verify(near: &[Point], start: Point, scanner: &Point, p: &SphereParams) -> Option<Sphere> {
    let r = p.radius;
    let mut centre = start;
    let mut gate = 0.3 * r;
    let tight = (3.0 * p.max_rmse).min(0.3 * r);
    let mut on: Vec<Point> = Vec::new();
    for _ in 0..8 {
        on = near.iter().filter(|q| (sub(q, &centre).norm() - r).abs() <= gate).copied().collect();
        if on.len() < p.min_points.max(4) {
            return None;
        }
        let (c, _, _) = fit_sphere(&on, Some(r), Some(centre))?;
        if sub(&c, &start).norm() > 0.5 * r {
            return None;
        }
        centre = c;
        gate = (0.6 * gate).max(tight);
    }
    let rmse = (on.iter().map(|q| (sub(q, &centre).norm() - r).powi(2)).sum::<f64>() / on.len() as f64).sqrt();
    if rmse > p.max_rmse {
        return None;
    }
    let (_, free, _) = fit_sphere(&on, None, None)?;
    if (free - r).abs() > p.radius_tolerance {
        return None;
    }
    // A trunk or a twig goes on past where a sphere ends. What holds the
    // sphere up is let off: nothing steeply below it counts.
    let (mut beyond, mut within) = (0usize, 0usize);
    for q in near {
        let d = sub(q, &centre);
        let n = d.norm();
        if d[2] < -0.6 * n {
            continue;
        }
        if n > r + tight {
            beyond += 1;
        } else if n < r - tight {
            within += 1;
        }
    }
    if beyond as f64 > 0.3 * on.len() as f64 || within as f64 > 0.15 * on.len() as f64 {
        return None;
    }
    let coverage = coverage(&centre, scanner, &on);
    (coverage >= p.min_coverage).then_some(Sphere { centre, radius: free, n_points: on.len(), rmse, coverage })
}

fn cell_of(p: &Point, size: f64) -> [i32; 3] {
    [(p[0] / size).floor() as i32, (p[1] / size).floor() as i32, (p[2] / size).floor() as i32]
}

fn around(c: [i32; 3]) -> impl Iterator<Item = [i32; 3]> {
    (-1..=1).flat_map(move |x| (-1..=1).flat_map(move |y| (-1..=1).map(move |z| [c[0] + x, c[1] + y, c[2] + z])))
}

/// Find the spheres of a known radius in one scan taken from `scanner`, the
/// one with the most points first.
///
/// # Errors
/// If the radius or a tolerance is not positive.
pub fn detect_spheres(xyz: &[Point], scanner: Point, p: &SphereParams) -> Result<Vec<Sphere>> {
    if !(p.radius.is_finite() && p.radius > 0.0) || p.radius_tolerance.is_nan() || p.radius_tolerance <= 0.0 || p.max_rmse.is_nan() || p.max_rmse <= 0.0 {
        return Err(Error::invalid("the radius of a sphere and its tolerances must be positive"));
    }
    let r = p.radius;
    let near: Vec<Point> = xyz.par_iter().filter(|q| sub(q, &scanner).norm() <= p.max_range).copied().collect();
    if near.len() < p.min_points {
        return Ok(Vec::new());
    }
    let thin = voxel_centroids(&near, r / 6.0, true).0;
    crate::util::progress::check();
    let (normals, _) = estimate_normals(&thin, 14, Some(0.55 * r));
    crate::util::progress::check();

    // One vote a point, a radius behind the surface.
    let votes: Vec<Point> = thin
        .par_iter()
        .zip(&normals)
        .filter_map(|(q, n)| {
            let n = Vector3::new(n[0], n[1], n[2]);
            let size = n.norm();
            if size.is_nan() || size < 0.5 {
                return None;
            }
            let n = if n.dot(&sub(&scanner, q)) >= 0.0 { n / size } else { -n / size };
            Some([q[0] - r * n[0], q[1] - r * n[1], q[2] - r * n[2]])
        })
        .collect();
    let cell = 0.5 * r;
    let mut cells: HashMap<[i32; 3], Vec<u32>> = HashMap::new();
    for (k, v) in votes.iter().enumerate() {
        cells.entry(cell_of(v, cell)).or_default().push(k as u32);
    }
    crate::util::progress::check();
    // The thinned scan has far fewer points on a sphere than the scan itself.
    let least = (p.min_points / 4).clamp(8, 25);
    let mut starts: Vec<(usize, Point)> = cells
        .par_iter()
        .filter_map(|(c, own)| {
            let counts = |k: &[i32; 3]| cells.get(k).map_or(0, Vec::len);
            if own.len() < 3 || around(*c).any(|k| counts(&k) > own.len()) {
                return None;
            }
            let mine: Vec<Point> = around(*c).filter_map(|k| cells.get(&k)).flatten().map(|&k| votes[k as usize]).collect();
            if mine.len() < least {
                return None;
            }
            // From the densest cell to the middle of the votes round it.
            let mut centre = mean(own.iter().map(|&k| votes[k as usize]))?;
            for _ in 0..4 {
                centre = mean(mine.iter().filter(|v| sub(v, &centre).norm() <= 0.35 * r).copied())?;
            }
            let count = |reach: f64| mine.iter().filter(|v| sub(v, &centre).norm() <= reach * r).count();
            let (tight, wide) = (count(0.25), count(0.5));
            // Of votes spread over a sheet a quarter lie within half the distance, along a line half.
            (tight >= least && tight as f64 >= 0.62 * wide as f64).then_some((tight, centre))
        })
        .collect();
    starts.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal)));
    let mut kept: Vec<Point> = Vec::new();
    for (_, c) in starts {
        if kept.iter().all(|k| sub(k, &c).norm() > r) {
            kept.push(c);
        }
    }
    crate::util::progress::check();

    // The points of the full scan round every place, in one pass over them.
    let size = REACH * r;
    let mut places: HashMap<[i32; 3], Vec<usize>> = HashMap::new();
    for (k, c) in kept.iter().enumerate() {
        places.entry(cell_of(c, size)).or_default().push(k);
    }
    let hits: Vec<(usize, Point)> = near
        .par_iter()
        .flat_map_iter(|q| {
            let (places, kept) = (&places, &kept);
            around(cell_of(q, size)).filter_map(move |c| places.get(&c)).flatten().filter(move |&&k| sub(q, &kept[k]).norm() <= size).map(move |&k| (k, *q))
        })
        .collect();
    let mut members: Vec<Vec<Point>> = vec![Vec::new(); kept.len()];
    for (k, q) in hits {
        members[k].push(q);
    }
    let mut found: Vec<Sphere> = members.par_iter().zip(&kept).filter_map(|(m, c)| verify(m, *c, &scanner, p)).collect();
    found.sort_by(|a, b| b.n_points.cmp(&a.n_points).then(a.rmse.total_cmp(&b.rmse)));
    let mut out: Vec<Sphere> = Vec::new();
    for s in found {
        if out.iter().all(|o| sub(&o.centre, &s.centre).norm() > r) {
            out.push(s);
        }
    }
    Ok(out)
}

fn mean(points: impl Iterator<Item = Point>) -> Option<Point> {
    let (mut sum, mut n) = ([0.0; 3], 0usize);
    for p in points {
        for k in 0..3 {
            sum[k] += p[k];
        }
        n += 1;
    }
    (n > 0).then(|| sum.map(|s| s / n as f64))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::util::nprandom::Generator;

    /// The side of a sphere that a scanner at the origin sees, `n` points with
    /// `noise` metres of range noise.
    fn seen_sphere(rng: &mut Generator, c: Point, r: f64, n: usize, noise: f64) -> Vec<Point> {
        let mut out = Vec::new();
        while out.len() < n {
            let v = Vector3::new(rng.uniform(-1.0, 1.0), rng.uniform(-1.0, 1.0), rng.uniform(-1.0, 1.0));
            if v.norm() > 1.0 || v.norm() < 0.1 {
                continue;
            }
            let u = v.normalize();
            let q = Vector3::new(c[0], c[1], c[2]) + u * r;
            if u.dot(&q) < 0.0 {
                let q = q * (1.0 + rng.uniform(-noise, noise) / q.norm());
                out.push([q[0], q[1], q[2]]);
            }
        }
        out
    }

    /// Ground and trunks, one of the radius of the spheres, as seen from the origin.
    fn plot(rng: &mut Generator) -> Vec<Point> {
        let mut pts: Vec<Point> = (0..200_000).map(|_| [rng.uniform(-10.0, 10.0), rng.uniform(-10.0, 10.0), -1.6 + rng.uniform(-0.01, 0.01)]).collect();
        for (x, y, r) in [(4.0, 3.0, 0.0725), (-5.0, 2.0, 0.2), (3.0, -6.0, 0.08), (-2.0, -4.0, 0.05)] {
            for _ in 0..20_000 {
                let (a, z) = (rng.uniform(0.0, std::f64::consts::TAU), rng.uniform(-1.6, 3.0));
                let (dx, dy) = (r * a.cos(), r * a.sin());
                if dx * (x + dx) + dy * (y + dy) < 0.0 {
                    pts.push([x + dx + rng.uniform(-0.003, 0.003), y + dy + rng.uniform(-0.003, 0.003), z]);
                }
            }
        }
        pts
    }

    #[test]
    fn a_sphere_is_fitted() {
        let mut rng = Generator::new(1);
        let c = [6.0, -3.0, 0.4];
        let pts = seen_sphere(&mut rng, c, 0.1, 500, 0.004);
        let (free, r, rmse) = fit_sphere(&pts, None, None).unwrap();
        assert!(sub(&free, &c).norm() < 0.004 && (r - 0.1).abs() < 0.003 && rmse < 0.004, "{free:?} {r} {rmse}");
        let (held, r, _) = fit_sphere(&pts, Some(0.1), Some([6.02, -3.02, 0.4])).unwrap();
        assert!(sub(&held, &c).norm() < 0.002 && r == 0.1, "{held:?}");
        assert!(fit_sphere(&pts[..3], None, None).is_none());
        let flat: Vec<Point> = (0..100).map(|k| [(k % 10) as f64, (k / 10) as f64, 0.0]).collect();
        assert!(fit_sphere(&flat, None, None).is_none_or(|(_, r, _)| r > 1e3));
    }

    #[test]
    fn spheres_are_told_from_trunks_and_ground() {
        let mut rng = Generator::new(5);
        let mut pts = plot(&mut rng);
        assert!(detect_spheres(&pts, [0.0; 3], &SphereParams::default()).unwrap().is_empty(), "nothing in the plot is a sphere");
        let truth = [[5.0, 0.5, 0.1], [-3.0, 6.0, 0.3], [0.5, -7.0, -0.2], [-7.0, -4.0, 0.0]];
        for (k, c) in truth.iter().enumerate() {
            pts.extend(seen_sphere(&mut rng, *c, 0.0725, 1500 - 350 * k, 0.004));
            // The pole it stands on.
            pts.extend((0..300).map(|_| [c[0] + rng.uniform(-0.01, 0.01), c[1] + rng.uniform(-0.01, 0.01), rng.uniform(-1.6, c[2] - 0.0725)]));
        }
        // One of another size, which is not looked for.
        pts.extend(seen_sphere(&mut rng, [4.0, -4.0, 0.0], 0.11, 1500, 0.004));
        let found = detect_spheres(&pts, [0.0; 3], &SphereParams::default()).unwrap();
        assert_eq!(found.len(), truth.len(), "{found:?}");
        for c in truth {
            let off = found.iter().map(|s| sub(&s.centre, &c).norm()).fold(f64::INFINITY, f64::min);
            assert!(off < 0.003, "{c:?} is off by {off}");
        }
        assert!(detect_spheres(&pts, [0.0; 3], &SphereParams { radius: 0.0, ..Default::default() }).is_err());
        assert!(detect_spheres(&[], [0.0; 3], &SphereParams::default()).unwrap().is_empty());
    }
}
