// Sylva: LiDAR processing for forest ecology and remote sensing research.
// Copyright (C) 2026 Tim Devereux, The University of Queensland.
// Free software under the GNU General Public License v3.0 or later;
// see the LICENSE file. There is no warranty, to the extent permitted by law.
//! Pulse-centric data: per-shot origin and direction with a CSR echo list.
//!
//! This is the representation ray-based canopy metrics need: a shot with
//! `echo_count == 0` is a genuine miss and still carries information about
//! free space. Modelled on canopygrid's `Shots` and raycloudtools' ray clouds.

pub mod ops;
pub mod reconstruct;

use std::collections::BTreeMap;

use crate::error::{Error, Result};
use crate::pointcloud::Attr;
use crate::transform::{add, normalize, scale, sub, Transform};
use crate::{Point, PointCloud};

#[derive(Debug, Clone, Default, PartialEq)]
/// A set of laser pulses: where each was fired from, which way it went and the
/// ranges of its echoes, so a pulse with no echo is kept as a record of free space.
pub struct Shots {
    /// Beam origin per shot.
    pub origin: Vec<Point>,
    /// Unit beam direction per shot.
    pub direction: Vec<Point>,
    /// Offset of each shot's first echo in the echo arrays.
    pub echo_start: Vec<usize>,
    /// Echoes per shot (0 = no return).
    pub echo_count: Vec<u32>,
    /// Range from origin to each echo, ascending within a shot.
    pub echo_range: Vec<f64>,
    /// Extra per-echo attributes (amplitude, reflectance, deviation, ...).
    pub echo_attrs: BTreeMap<String, Attr>,
}

impl Shots {
    /// Number of pulses (count), echoes or not.
    pub fn n_shots(&self) -> usize {
        self.origin.len()
    }

    /// Total number of echoes over all pulses (count).
    pub fn n_echoes(&self) -> usize {
        self.echo_range.len()
    }

    /// Echo coordinates.
    pub fn echo_xyz(&self) -> Vec<Point> {
        let mut out = Vec::with_capacity(self.n_echoes());
        for s in 0..self.n_shots() {
            let (o, d) = (self.origin[s], self.direction[s]);
            let a = self.echo_start[s];
            for e in a..a + self.echo_count[s] as usize {
                out.push(add(&o, &scale(&d, self.echo_range[e])));
            }
        }
        out
    }

    /// Shot index for each echo.
    pub fn shot_of_echo(&self) -> Vec<usize> {
        let mut out = Vec::with_capacity(self.n_echoes());
        for s in 0..self.n_shots() {
            out.extend(std::iter::repeat_n(s, self.echo_count[s] as usize));
        }
        out
    }

    /// Echo rank within its shot (0 = first return).
    pub fn echo_rank(&self) -> Vec<u32> {
        let mut out = Vec::with_capacity(self.n_echoes());
        for &c in &self.echo_count {
            out.extend(0..c);
        }
        out
    }

    /// Convert echoes to a point cloud with `return_number`, `number_of_returns`,
    /// `range` and the echo attributes.
    pub fn to_pointcloud(&self) -> PointCloud {
        let xyz = self.echo_xyz();
        let mut cloud = PointCloud::new(xyz);
        let ranks: Vec<u8> = self.echo_rank().iter().map(|r| (r + 1).min(255) as u8).collect();
        let nret: Vec<u8> =
            self.shot_of_echo().iter().map(|&s| self.echo_count[s].min(255) as u8).collect();
        cloud.attrs.insert("return_number".into(), Attr::U8(ranks));
        cloud.attrs.insert("number_of_returns".into(), Attr::U8(nret));
        cloud.attrs.insert("range".into(), Attr::F32(self.echo_range.iter().map(|&r| r as f32).collect()));
        for (k, v) in &self.echo_attrs {
            cloud.attrs.insert(k.clone(), v.clone());
        }
        cloud
    }

    /// Apply a rigid transform to origins and directions.
    pub fn transformed(&self, t: &Transform) -> Shots {
        let mut out = self.clone();
        for o in &mut out.origin {
            *o = t.apply(o);
        }
        for d in &mut out.direction {
            *d = normalize(&t.apply_dir(d));
        }
        out
    }

    /// Keep a subset of shots (echo arrays are re-packed).
    pub fn subset(&self, keep: &[bool]) -> Shots {
        let mut out = Shots::default();
        let mut echo_idx = Vec::new();
        for s in 0..self.n_shots() {
            if !keep[s] {
                continue;
            }
            out.origin.push(self.origin[s]);
            out.direction.push(self.direction[s]);
            out.echo_start.push(out.echo_range.len());
            out.echo_count.push(self.echo_count[s]);
            let a = self.echo_start[s];
            for e in a..a + self.echo_count[s] as usize {
                out.echo_range.push(self.echo_range[e]);
                echo_idx.push(e);
            }
        }
        out.echo_attrs = self.echo_attrs.iter().map(|(k, v)| (k.clone(), v.take(&echo_idx))).collect();
        out
    }

    /// Build shots from a point cloud where each point is one single-return
    /// pulse from `origin` (e.g. a scan in SOCS). Adjacent points with equal
    /// `gps_time` (if present) are grouped into one multi-echo shot. A point
    /// with a coordinate that is not finite has no range and is left out, and
    /// a pulse of only such points with it.
    pub fn from_pointcloud(cloud: &PointCloud, origin: Point) -> Shots {
        let times = cloud.attr_f64("gps_time");
        let mut shots = Shots::default();
        let mut i = 0;
        let n = cloud.len();
        let mut echo_idx = Vec::with_capacity(n);
        while i < n {
            let mut j = i + 1;
            if let Some(t) = &times {
                while j < n && t[j] == t[i] {
                    j += 1;
                }
            }
            // Sort this pulse's echoes by range.
            let mut members: Vec<(f64, usize)> = (i..j)
                .map(|k| (crate::transform::norm(&sub(&cloud.xyz[k], &origin)), k))
                .filter(|m| m.0.is_finite())
                .collect();
            members.sort_by(|a, b| a.0.total_cmp(&b.0));
            let Some(&(_, far)) = members.last() else {
                i = j;
                continue;
            };
            shots.origin.push(origin);
            shots.direction.push(normalize(&sub(&cloud.xyz[far], &origin)));
            shots.echo_start.push(shots.echo_range.len());
            shots.echo_count.push(members.len() as u32);
            for (r, k) in members {
                shots.echo_range.push(r);
                echo_idx.push(k);
            }
            i = j;
        }
        shots.echo_attrs = cloud
            .attrs
            .iter()
            .filter(|(k, _)| !matches!(k.as_str(), "return_number" | "number_of_returns" | "range"))
            .map(|(k, v)| (k.clone(), v.take(&echo_idx)))
            .collect();
        shots
    }

    /// Build from a raycloudtools-style ray cloud: per point `xyz` and the
    /// vector from the end point back to the sensor (`nx, ny, nz` or
    /// `rayx, rayy, rayz` in PLY ray clouds, `sx, sy, sz` in LAS/LAZ ones,
    /// which store `start - end` as float32). Points with
    /// `bound == 0` (or, without that attribute, `alpha == 0`) are unbounded
    /// rays: they become shots without an echo, so their far end is dropped
    /// and traversals run them to the edge of the grid. A point whose end or
    /// start is not finite is left out, and a pulse of only such points with it.
    ///
    /// So is a ray of no length (under [`Shots::LOST_RAY`]): some ray clouds
    /// hold them for points whose ray was lost, with the point itself as the
    /// start, and they say neither where the scanner stood nor where the
    /// pulse went. [`Shots::from_ray_cloud_counted`] says how many there were.
    ///
    /// When `number_of_returns` and a pulse key (`beam_id`, else `gps_time`)
    /// are present, the returns of a pulse are joined into one multi-echo
    /// shot wherever they sit in the file; otherwise every
    /// point is its own shot.
    ///
    /// # Errors
    /// A cloud without the vectors to the sensor, or whose rays all have no length.
    pub fn from_ray_cloud(cloud: &PointCloud) -> Result<Shots> {
        Self::from_ray_cloud_counted(cloud).map(|(shots, _)| shots)
    }

    /// Length (m) under which a ray of a ray cloud is one that was lost: no
    /// scanner measures a range this short.
    pub const LOST_RAY: f64 = 1e-3;

    /// [`Shots::from_ray_cloud`], with the number of points left out because
    /// their ray has no length.
    pub fn from_ray_cloud_counted(cloud: &PointCloud) -> Result<(Shots, usize)> {
        let triple = |a: &str, b: &str, c: &str| Some((cloud.attr_f64(a)?, cloud.attr_f64(b)?, cloud.attr_f64(c)?));
        let n = cloud.len();
        let offsets = triple("sx", "sy", "sz").or_else(|| triple("nx", "ny", "nz")).or_else(|| triple("rayx", "rayy", "rayz"));
        let starts: Vec<Point> = if let Some((x, y, z)) = offsets {
            (0..n).map(|i| add(&cloud.xyz[i], &[x[i], y[i], z[i]])).collect()
        } else {
            return Err(Error::invalid("ray cloud needs sx,sy,sz or nx,ny,nz (or rayx,rayy,rayz) attributes"));
        };
        let bound = cloud.attr_f64("bound").or_else(|| cloud.attr_f64("alpha"));
        let is_bound = |i: usize| bound.as_ref().map(|a| a[i] > 0.0).unwrap_or(true);

        // Pulses in first-seen order, each a list of point indices.
        let nor = cloud.attr_f64("number_of_returns");
        let key = cloud.attr_f64("beam_id").filter(|b| b.iter().any(|&v| v >= 0.0)).or_else(|| cloud.attr_f64("gps_time"));
        let mut pulses: Vec<Vec<usize>> = Vec::with_capacity(n);
        match (nor, key) {
            (Some(nor), Some(key)) => {
                let mut open: std::collections::HashMap<u64, usize> = std::collections::HashMap::new();
                for i in 0..n {
                    if nor[i] <= 1.0 {
                        pulses.push(vec![i]);
                        continue;
                    }
                    let k = key[i].to_bits();
                    let slot = *open.entry(k).or_insert_with(|| {
                        pulses.push(Vec::new());
                        pulses.len() - 1
                    });
                    pulses[slot].push(i);
                    if pulses[slot].len() as f64 >= nor[i] {
                        open.remove(&k);
                    }
                }
            }
            _ => pulses.extend((0..n).map(|i| vec![i])),
        }

        let is_lost = |i: usize| crate::transform::norm(&sub(&cloud.xyz[i], &starts[i])) < Self::LOST_RAY;
        let mut lost = 0;
        let mut shots = Shots::default();
        let mut echo_idx = Vec::with_capacity(n);
        for members in &mut pulses {
            let before = members.len();
            members.retain(|&i| !is_lost(i));
            lost += before - members.len();
            let Some(&first) = members.first() else { continue };
            let origin = starts[first];
            let mut by_range: Vec<(f64, usize)> = members.iter().map(|&i| (crate::transform::norm(&sub(&cloud.xyz[i], &origin)), i)).filter(|m| m.0.is_finite()).collect();
            by_range.sort_by(|a, b| a.0.total_cmp(&b.0));
            let Some(&(_, far)) = by_range.last() else { continue };
            shots.origin.push(origin);
            shots.direction.push(normalize(&sub(&cloud.xyz[far], &origin)));
            shots.echo_start.push(shots.echo_range.len());
            let before = shots.echo_range.len();
            for (r, i) in by_range {
                if is_bound(i) {
                    shots.echo_range.push(r);
                    echo_idx.push(i);
                }
            }
            shots.echo_count.push((shots.echo_range.len() - before) as u32);
        }
        shots.echo_attrs = cloud
            .attrs
            .iter()
            .filter(|(k, _)| !matches!(k.as_str(), "nx" | "ny" | "nz" | "rayx" | "rayy" | "rayz" | "sx" | "sy" | "sz"))
            .map(|(k, v)| (k.clone(), v.take(&echo_idx)))
            .collect();
        if n > 0 && lost == n {
            return Err(Error::invalid("every ray of this cloud has no length: it does not say where the scanner stood"));
        }
        Ok((shots, lost))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn points_without_a_finite_position_are_left_out() {
        // One pulse of two echoes, one of them NaN; then a pulse that is NaN alone.
        let mut cloud = PointCloud::new(vec![[0.0, 0.0, 1.0], [f64::NAN, 0.0, 2.0], [f64::NAN, f64::NAN, f64::NAN], [0.0, 3.0, 0.0]]);
        cloud.attrs.insert("gps_time".into(), Attr::F64(vec![1.0, 1.0, 2.0, 3.0]));
        cloud.attrs.insert("amplitude".into(), Attr::F32(vec![10.0, 11.0, 12.0, 13.0]));
        let s = Shots::from_pointcloud(&cloud, [0.0; 3]);
        assert_eq!((s.n_shots(), s.echo_count.clone(), s.echo_range.clone()), (2, vec![1, 1], vec![1.0, 3.0]));
        assert_eq!(s.echo_attrs["amplitude"], Attr::F32(vec![10.0, 13.0]));
        assert!(s.direction.iter().flatten().all(|v| v.is_finite()));

        let mut rays = PointCloud::new(vec![[0.0, 0.0, 5.0], [f64::NAN, 0.0, 5.0], [1.0, 0.0, 5.0]]);
        for (k, v) in [("sx", [0.0, 0.0, f64::NAN]), ("sy", [0.0; 3]), ("sz", [-5.0; 3])] {
            rays.attrs.insert(k.into(), Attr::F64(v.to_vec()));
        }
        let s = Shots::from_ray_cloud(&rays).unwrap();
        assert_eq!((s.n_shots(), s.echo_range.clone()), (1, vec![5.0]));
    }

    #[test]
    fn rays_of_no_length_are_left_out() {
        // A pulse of two echoes whose first point lost its ray, a lone lost
        // point, a lost miss, and a whole pulse.
        let mut rays = PointCloud::new(vec![[0.0, 0.0, 6.0], [0.0, 0.0, 4.0], [7.0, 7.0, 7.0], [1.0, 1.0, 1.0], [3.0, 0.0, 10.0]]);
        for (k, v) in [("sx", [0.0, 0.0, 0.0, 0.0, -3.0]), ("sy", [0.0; 5]), ("sz", [0.0, 6.0, 1e-5, 0.0, 0.0])] {
            rays.attrs.insert(k.into(), Attr::F64(v.to_vec()));
        }
        rays.attrs.insert("gps_time".into(), Attr::F64(vec![1.0, 1.0, 2.0, 3.0, 4.0]));
        rays.attrs.insert("number_of_returns".into(), Attr::U8(vec![2, 2, 1, 1, 1]));
        rays.attrs.insert("bound".into(), Attr::U8(vec![1, 1, 1, 0, 1]));
        let (s, lost) = Shots::from_ray_cloud_counted(&rays).unwrap();
        assert_eq!((lost, s.echo_count.clone(), s.echo_range.clone()), (3, vec![1, 1], vec![6.0, 3.0]));
        assert_eq!((s.origin.clone(), s.direction.clone()), (vec![[0.0, 0.0, 10.0]; 2], vec![[0.0, 0.0, -1.0], [1.0, 0.0, 0.0]]));
        assert_eq!(s.echo_attrs["gps_time"], Attr::F64(vec![1.0, 4.0]));

        for k in ["sx", "sy", "sz"] {
            rays.attrs.insert(k.into(), Attr::F64(vec![0.0; 5]));
        }
        assert!(Shots::from_ray_cloud(&rays).unwrap_err().to_string().contains("no length"));
        assert_eq!(Shots::from_ray_cloud(&PointCloud { xyz: Vec::new(), attrs: rays.attrs.iter().map(|(k, v)| (k.clone(), v.take(&[]))).collect() }).unwrap().n_shots(), 0);
    }
}
