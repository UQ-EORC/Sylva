// Sylva: LiDAR processing for forest ecology and remote sensing research.
// Copyright (C) 2026 Tim Devereux, The University of Queensland.
// Free software under the GNU General Public License v3.0 or later;
// see the LICENSE file. There is no warranty, to the extent permitted by law.
//! Corrections to a tree segmentation, written down as commands.
//!
//! A segmentation is a label per point. The edits here change those labels
//! one object at a time: a tree is deleted, trees are merged, a tree is
//! split by a plane, at a height or between stems, and the points of a
//! region are handed to another tree. Each edit is a value ([`EditOp`]) that
//! reads from and writes to JSON ([`parse_edits`], [`EditOp::to_json`]), so a
//! correction made by a person, a script or a reviewing program is a file
//! that can be read, checked and applied again.
//!
//! Labels follow the convention of the segmentation editor: a positive
//! label is a tree, [`UNASSIGNED`] (0) is no tree and [`NOISE`] (-1) is
//! points dismissed as noise. Any other label that is not positive counts
//! as no tree.

use std::collections::{BTreeMap, HashMap};

use serde_json::{json, Map, Value};

use crate::cluster::{dijkstra, knn_graph};
use crate::error::{Error, Result};
use crate::trees::{fit_circle, tree_heights, Tree};
use crate::util::spatial::{voxel_groups, KdTree};
use crate::Point;

/// The label of points that belong to no tree.
pub const UNASSIGNED: i64 = 0;
/// The label of points dismissed as noise.
pub const NOISE: i64 = -1;

/// How far (m) the seed point of a [`Region::Cluster`] may lie from the
/// nearest point of the cloud it stands for.
pub const SEED_SNAP: f64 = 0.5;

/// Where the points of an edit go.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Target {
    /// An existing tree, or a new one under this id.
    Tree(i64),
    /// A new tree, under the first id no tree has.
    New,
    /// No tree.
    Unassigned,
    /// Noise.
    Noise,
}

/// A part of space, or of the cloud, that an edit acts on.
#[derive(Debug, Clone, PartialEq)]
pub enum Region {
    /// The axis-aligned box from `min` to `max` (m, the cloud's frame).
    Box { min: Point, max: Point },
    /// The ball of `radius` (m) about `centre`.
    Sphere { centre: Point, radius: f64 },
    /// The upright cylinder of `radius` (m) about the horizontal position
    /// `centre`, between the elevations `z_min` and `z_max` (m, the cloud's
    /// frame; infinite when not given).
    Cylinder { centre: [f64; 2], radius: f64, z_min: f64, z_max: f64 },
    /// The points whose height above ground lies in `min..=max` (m).
    HeightBand { min: f64, max: f64 },
    /// The connected patch at `seed`: the point of the cloud nearest to
    /// `seed` (within [`SEED_SNAP`]) and every point with its label reached
    /// from it by steps no longer than `gap` (m).
    Cluster { seed: Point, gap: f64 },
}

/// One correction to a segmentation.
#[derive(Debug, Clone, PartialEq)]
pub enum EditOp {
    /// The tree is no tree: its points become unassigned, or noise.
    Delete { tree: i64, noise: bool },
    /// The trees of `trees` become the one tree `into` (which may be one of
    /// them, or a tree of its own already).
    Merge { trees: Vec<i64>, into: i64 },
    /// The points of `tree` on the side of the plane through `point` that
    /// `normal` points to go to `to`.
    SplitPlane { tree: i64, point: Point, normal: Point, to: Target },
    /// The points of `tree` higher above ground than `height` (m) go to `to`.
    SplitHeight { tree: i64, height: f64, to: Target },
    /// The tree is divided between stems: each point goes to the seed it is
    /// nearest to along the tree itself (shortest path through the tree's
    /// points, thinned to `voxel` and linked over gaps up to `max_gap`, both
    /// m). The first seed keeps the tree's label and each other seed makes a
    /// new tree. Points no seed reaches stay with the first.
    SplitSeeds { tree: i64, seeds: Vec<Point>, voxel: f64, max_gap: f64 },
    /// The points of `region` go to `to`. With `from`, only the points
    /// carrying one of those labels move; without, every point of the region.
    /// With `max_points`, the edit is refused when it would move more points
    /// than that: a guard against a region, a connected cluster above all,
    /// that turns out far larger than was meant.
    Reassign { region: Region, from: Option<Vec<i64>>, to: Target, max_points: Option<usize> },
}

/// What an edit did.
#[derive(Debug, Clone, PartialEq)]
pub struct Applied {
    /// The number of points whose label changed.
    pub changed: usize,
    /// The ids of the trees the edit made.
    pub new_trees: Vec<i64>,
    /// The trees the edit left without a point.
    pub emptied: Vec<i64>,
}

impl Applied {
    /// The outcome as a JSON object.
    pub fn to_json(&self) -> Value {
        json!({ "changed": self.changed, "new_trees": self.new_trees, "emptied": self.emptied })
    }
}

/// The first label no tree has.
pub fn next_id(labels: &[i64]) -> i64 {
    labels.iter().copied().max().unwrap_or(0).max(0) + 1
}

fn invalid<T>(message: impl Into<String>) -> Result<T> {
    Err(Error::Invalid(message.into()))
}

fn finite(p: &[f64]) -> bool {
    p.iter().all(|v| v.is_finite())
}

/// The points joined to `seed` by steps no longer than `eps`, among `points`.
fn connected(points: &[Point], seed: usize, eps: f64) -> Vec<usize> {
    let cell = |p: &Point| [(p[0] / eps).floor() as i64, (p[1] / eps).floor() as i64, (p[2] / eps).floor() as i64];
    let mut grid: HashMap<[i64; 3], Vec<u32>> = HashMap::new();
    for (i, p) in points.iter().enumerate() {
        if i != seed && finite(p) {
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

/// The indices of the points in `region` that pass `keep` (by label).
fn region_points(points: &[Point], heights: Option<&[f64]>, labels: &[i64], region: &Region, keep: &dyn Fn(i64) -> bool) -> Result<Vec<usize>> {
    let pick = |inside: &dyn Fn(usize, &Point) -> bool| (0..points.len()).filter(|&i| keep(labels[i]) && inside(i, &points[i])).collect::<Vec<_>>();
    Ok(match region {
        Region::Box { min, max } => {
            if !finite(min) || !finite(max) || (0..3).any(|k| min[k] > max[k]) {
                return invalid("box: min and max must be finite, with min <= max on every axis");
            }
            pick(&|_, p| (0..3).all(|k| p[k] >= min[k] && p[k] <= max[k]))
        }
        Region::Sphere { centre, radius } => {
            if !finite(centre) || !(*radius > 0.0) {
                return invalid("sphere: the centre must be finite and the radius positive");
            }
            let r2 = radius * radius;
            pick(&|_, p| (0..3).map(|k| (p[k] - centre[k]).powi(2)).sum::<f64>() <= r2)
        }
        Region::Cylinder { centre, radius, z_min, z_max } => {
            if !finite(centre) || !(*radius > 0.0) || z_min.is_nan() || z_max.is_nan() || z_min > z_max {
                return invalid("cylinder: the centre must be finite, the radius positive and z_min <= z_max");
            }
            let r2 = radius * radius;
            pick(&|_, p| p[2] >= *z_min && p[2] <= *z_max && (p[0] - centre[0]).powi(2) + (p[1] - centre[1]).powi(2) <= r2)
        }
        Region::HeightBand { min, max } => {
            let Some(h) = heights else { return invalid("height_band: the cloud has no heights above ground") };
            if min.is_nan() || max.is_nan() || min > max {
                return invalid("height_band: min must not exceed max");
            }
            pick(&|i, _| h[i] >= *min && h[i] <= *max)
        }
        Region::Cluster { seed, gap } => {
            if !finite(seed) || !(*gap > 0.0) {
                return invalid("cluster: the seed must be finite and the gap positive");
            }
            // The nearest point that may move stands for the seed.
            let snap2 = SEED_SNAP * SEED_SNAP;
            let d2 = |p: &Point| (0..3).map(|k| (p[k] - seed[k]).powi(2)).sum::<f64>();
            let nearest = (0..points.len()).filter(|&i| keep(labels[i]) && finite(&points[i])).map(|i| (d2(&points[i]), i)).filter(|(d, _)| *d <= snap2).min_by(|a, b| a.0.total_cmp(&b.0));
            let Some((_, start)) = nearest else { return invalid(format!("cluster: no point of the labels asked for within {SEED_SNAP} m of the seed {seed:?}")) };
            let label = labels[start];
            let same: Vec<usize> = (0..points.len()).filter(|&i| labels[i] == label).collect();
            let local = same.binary_search(&start).expect("the seed carries its own label");
            let sub: Vec<Point> = same.iter().map(|&i| points[i]).collect();
            let mut out: Vec<usize> = connected(&sub, local, *gap).into_iter().map(|k| same[k]).collect();
            out.sort_unstable();
            out
        }
    })
}

/// The label a target stands for, given the labels as they are.
fn resolve(target: Target, labels: &[i64]) -> Result<i64> {
    match target {
        Target::Tree(id) if id > 0 => Ok(id),
        Target::Tree(id) => invalid(format!("a tree id must be positive, not {id}")),
        Target::New => Ok(next_id(labels)),
        Target::Unassigned => Ok(UNASSIGNED),
        Target::Noise => Ok(NOISE),
    }
}

fn has_tree(labels: &[i64], tree: i64) -> Result<()> {
    if tree <= 0 {
        return invalid(format!("a tree id must be positive, not {tree}"));
    }
    if !labels.contains(&tree) {
        return invalid(format!("there is no tree {tree}"));
    }
    Ok(())
}

/// Give the points `idx` the label `to`, and say what that did.
fn relabel(labels: &mut [i64], idx: &[usize], to: i64) -> Applied {
    let made = to > 0 && !labels.contains(&to);
    let mut left: BTreeMap<i64, usize> = BTreeMap::new();
    let mut changed = 0;
    for &i in idx {
        if labels[i] != to {
            if labels[i] > 0 {
                *left.entry(labels[i]).or_default() += 1;
            }
            labels[i] = to;
            changed += 1;
        }
    }
    let mut remain: HashMap<i64, bool> = left.keys().map(|&l| (l, false)).collect();
    if !remain.is_empty() {
        for l in labels.iter() {
            if let Some(r) = remain.get_mut(l) {
                *r = true;
            }
        }
    }
    let emptied = left.keys().copied().filter(|l| !remain[l]).collect();
    Applied { changed, new_trees: if made && changed > 0 { vec![to] } else { Vec::new() }, emptied }
}

/// Divide the points `idx` of one tree between `seeds`: for each point, the
/// index of the seed that reaches it first along the tree, or None.
fn nearest_seed(points: &[Point], idx: &[usize], seeds: &[Point], voxel: f64, max_gap: f64) -> Result<Vec<Option<usize>>> {
    let sub: Vec<Point> = idx.iter().map(|&i| points[i]).collect();
    let origin = sub.iter().filter(|p| finite(&p[..])).fold([f64::INFINITY; 3], |a, p| [a[0].min(p[0]), a[1].min(p[1]), a[2].min(p[2])]);
    let whole: Vec<usize> = (0..sub.len()).filter(|&k| finite(&sub[k])).collect();
    let dense: Vec<Point> = whole.iter().map(|&k| sub[k]).collect();
    let (_, groups) = voxel_groups(&dense, &origin, voxel);
    let nodes: Vec<Point> = groups.iter().map(|g| dense[g[0]]).collect();
    if nodes.len() < 2 {
        return invalid("split_seeds: the tree has too few points to divide");
    }
    let tree = KdTree::new(&nodes);
    let mut sources = Vec::with_capacity(seeds.len());
    for s in seeds {
        match tree.nearest(s) {
            Some((n, d)) if d <= SEED_SNAP => {
                if sources.contains(&n) {
                    return invalid(format!("split_seeds: two seeds fall on the same part of the tree (within {voxel} m)"));
                }
                sources.push(n)
            }
            _ => return invalid(format!("split_seeds: the seed {s:?} is not within {SEED_SNAP} m of the tree")),
        }
    }
    let graph = knn_graph(&nodes, 10.min(nodes.len() - 1), max_gap);
    let (dist, source, _) = dijkstra(&graph, &sources);
    let mut out = vec![None; idx.len()];
    for (n, g) in groups.iter().enumerate() {
        if dist[n].is_finite() {
            for &k in g {
                out[whole[k]] = Some(source[n]);
            }
        }
    }
    Ok(out)
}

/// Apply one edit to the labels.
///
/// `heights` are the points' heights above ground (m), needed by the edits
/// that speak of height. An edit that cannot be carried out (a tree that is
/// not there, a region with nothing in it, a seed off the tree) is an error
/// and leaves the labels as they were.
pub fn apply(points: &[Point], heights: Option<&[f64]>, labels: &mut [i64], op: &EditOp) -> Result<Applied> {
    if labels.len() != points.len() || heights.is_some_and(|h| h.len() != points.len()) {
        return invalid("the points, heights and labels differ in length");
    }
    match op {
        EditOp::Delete { tree, noise } => {
            has_tree(labels, *tree)?;
            let idx: Vec<usize> = (0..labels.len()).filter(|&i| labels[i] == *tree).collect();
            Ok(relabel(labels, &idx, if *noise { NOISE } else { UNASSIGNED }))
        }
        EditOp::Merge { trees, into } => {
            if *into <= 0 {
                return invalid(format!("merge: a tree id must be positive, not {into}"));
            }
            if trees.is_empty() {
                return invalid("merge: no trees given");
            }
            for t in trees {
                has_tree(labels, *t)?;
            }
            if trees.iter().all(|t| t == into) {
                return invalid("merge: the trees are the target itself");
            }
            let idx: Vec<usize> = (0..labels.len()).filter(|&i| trees.contains(&labels[i])).collect();
            Ok(relabel(labels, &idx, *into))
        }
        EditOp::SplitPlane { tree, point, normal, to } => {
            has_tree(labels, *tree)?;
            let length = (0..3).map(|k| normal[k] * normal[k]).sum::<f64>().sqrt();
            if !finite(point) || !finite(normal) || !(length > 0.0) {
                return invalid("split_plane: the point must be finite and the normal a finite, non-zero vector");
            }
            let to = resolve(*to, labels)?;
            let idx: Vec<usize> = (0..labels.len()).filter(|&i| labels[i] == *tree && (0..3).map(|k| (points[i][k] - point[k]) * normal[k]).sum::<f64>() > 0.0).collect();
            split_off(labels, *tree, idx, to, "split_plane")
        }
        EditOp::SplitHeight { tree, height, to } => {
            has_tree(labels, *tree)?;
            let Some(h) = heights else { return invalid("split_height: the cloud has no heights above ground") };
            if !height.is_finite() {
                return invalid("split_height: the height must be finite");
            }
            let to = resolve(*to, labels)?;
            let idx: Vec<usize> = (0..labels.len()).filter(|&i| labels[i] == *tree && h[i] > *height).collect();
            split_off(labels, *tree, idx, to, "split_height")
        }
        EditOp::SplitSeeds { tree, seeds, voxel, max_gap } => {
            has_tree(labels, *tree)?;
            if seeds.len() < 2 || seeds.iter().any(|s| !finite(s)) {
                return invalid("split_seeds: at least two finite seeds are needed");
            }
            if !(*voxel > 0.0) || !(*max_gap > 0.0) {
                return invalid("split_seeds: voxel and max_gap must be positive");
            }
            let idx: Vec<usize> = (0..labels.len()).filter(|&i| labels[i] == *tree).collect();
            let owner = nearest_seed(points, &idx, seeds, *voxel, *max_gap)?;
            let first = next_id(labels);
            let mut done = Applied { changed: 0, new_trees: Vec::new(), emptied: Vec::new() };
            for s in 1..seeds.len() {
                let part: Vec<usize> = idx.iter().zip(&owner).filter(|(_, o)| **o == Some(s)).map(|(&i, _)| i).collect();
                if part.is_empty() {
                    continue;
                }
                let id = first + done.new_trees.len() as i64;
                for &i in &part {
                    labels[i] = id;
                }
                done.changed += part.len();
                done.new_trees.push(id);
            }
            Ok(done)
        }
        EditOp::Reassign { region, from, to, max_points } => {
            if let Some(from) = from {
                if from.is_empty() {
                    return invalid("reassign: `from` is empty; leave it out to move every point of the region");
                }
            }
            let to = resolve(*to, labels)?;
            let keep = |l: i64| l != to && from.as_ref().is_none_or(|f| f.contains(&l) || (l <= 0 && l != NOISE && f.contains(&UNASSIGNED)));
            let idx = region_points(points, heights, labels, region, &keep)?;
            if idx.is_empty() {
                return invalid("reassign: the region holds no point to move");
            }
            if let Some(most) = max_points {
                if idx.len() > *most {
                    return invalid(format!("reassign: the region holds {} points to move, more than max_points ({most})", idx.len()));
                }
            }
            Ok(relabel(labels, &idx, to))
        }
    }
}

/// The end of a split: `idx` leaves `tree` for `to`, provided both sides keep points.
fn split_off(labels: &mut [i64], tree: i64, idx: Vec<usize>, to: i64, what: &str) -> Result<Applied> {
    if to == tree {
        return invalid(format!("{what}: the points would go to the tree they are in"));
    }
    let whole = labels.iter().filter(|&&l| l == tree).count();
    if idx.is_empty() || idx.len() == whole {
        return invalid(format!("{what}: every point of tree {tree} lies on one side, so nothing is split"));
    }
    Ok(relabel(labels, &idx, to))
}

/// Apply `ops` in order, all or none: at the first edit that fails the
/// labels are put back as they were and the error names the edit (counted
/// from 1).
pub fn apply_all(points: &[Point], heights: Option<&[f64]>, labels: &mut [i64], ops: &[EditOp]) -> Result<Vec<Applied>> {
    let before = labels.to_vec();
    let mut done = Vec::with_capacity(ops.len());
    for (k, op) in ops.iter().enumerate() {
        match apply(points, heights, labels, op) {
            Ok(a) => done.push(a),
            Err(e) => {
                labels.copy_from_slice(&before);
                return invalid(format!("edit {} ({}): {e}", k + 1, op.name()));
            }
        }
    }
    Ok(done)
}

// --------------------------------------------------------------------- JSON

/// The fields of one JSON object, each of which must be read: a field left
/// over is a mistake in the file, and is reported rather than ignored.
struct Fields<'a> {
    what: String,
    map: &'a Map<String, Value>,
    read: Vec<&'static str>,
}

impl<'a> Fields<'a> {
    fn new(what: &str, v: &'a Value) -> Result<Self> {
        match v.as_object() {
            Some(map) => Ok(Fields { what: what.to_string(), map, read: Vec::new() }),
            None => invalid(format!("{what}: expected an object")),
        }
    }

    fn get(&mut self, key: &'static str) -> Option<&'a Value> {
        self.read.push(key);
        self.map.get(key).filter(|v| !v.is_null())
    }

    fn need(&mut self, key: &'static str) -> Result<&'a Value> {
        match self.get(key) {
            Some(v) => Ok(v),
            None => invalid(format!("{}: `{key}` is missing", self.what)),
        }
    }

    fn number(&mut self, key: &'static str) -> Result<f64> {
        let what = self.what.clone();
        match self.need(key)?.as_f64() {
            Some(v) => Ok(v),
            None => invalid(format!("{what}: `{key}` must be a number")),
        }
    }

    fn number_or(&mut self, key: &'static str, default: f64) -> Result<f64> {
        match self.get(key) {
            None => Ok(default),
            Some(v) => match v.as_f64() {
                Some(v) => Ok(v),
                None => invalid(format!("{}: `{key}` must be a number", self.what)),
            },
        }
    }

    fn id(&mut self, key: &'static str) -> Result<i64> {
        let what = self.what.clone();
        match self.need(key)?.as_i64() {
            Some(v) => Ok(v),
            None => invalid(format!("{what}: `{key}` must be a whole number")),
        }
    }

    fn ids(&mut self, key: &'static str) -> Result<Vec<i64>> {
        let what = self.what.clone();
        let bad = || invalid(format!("{what}: `{key}` must be a list of whole numbers"));
        let Some(list) = self.need(key)?.as_array() else { return bad() };
        let ids: Vec<i64> = list.iter().filter_map(Value::as_i64).collect();
        if ids.len() != list.len() {
            return bad();
        }
        Ok(ids)
    }

    fn vector<const N: usize>(&mut self, key: &'static str) -> Result<[f64; N]> {
        let what = self.what.clone();
        vector(self.need(key)?, &format!("{what}: `{key}`"))
    }

    fn target(&mut self, key: &'static str, default: Option<Target>) -> Result<Target> {
        let Some(v) = self.get(key) else {
            return match default {
                Some(t) => Ok(t),
                None => invalid(format!("{}: `{key}` is missing", self.what)),
            };
        };
        match (v.as_i64(), v.as_str()) {
            (Some(id), _) => Ok(Target::Tree(id)),
            (_, Some("new")) => Ok(Target::New),
            (_, Some("none")) => Ok(Target::Unassigned),
            (_, Some("noise")) => Ok(Target::Noise),
            _ => invalid(format!("{}: `{key}` must be a tree id, \"new\", \"none\" or \"noise\"", self.what)),
        }
    }

    fn done(self) -> Result<()> {
        match self.map.keys().find(|k| !self.read.contains(&k.as_str())) {
            Some(k) => invalid(format!("{}: unknown field `{k}`", self.what)),
            None => Ok(()),
        }
    }
}

fn vector<const N: usize>(v: &Value, what: &str) -> Result<[f64; N]> {
    let numbers: Option<Vec<f64>> = v.as_array().map(|a| a.iter().filter_map(Value::as_f64).collect());
    match numbers {
        Some(n) if n.len() == N && v.as_array().is_some_and(|a| a.len() == N) => Ok(std::array::from_fn(|k| n[k])),
        _ => invalid(format!("{what} must be a list of {N} numbers")),
    }
}

fn target_json(t: Target) -> Value {
    match t {
        Target::Tree(id) => json!(id),
        Target::New => json!("new"),
        Target::Unassigned => json!("none"),
        Target::Noise => json!("noise"),
    }
}

impl Region {
    fn from_json(v: &Value, what: &str) -> Result<Region> {
        let mut f = Fields::new(what, v)?;
        let Some(shape) = f.need("shape")?.as_str() else { return invalid(format!("{what}: `shape` must be a string")) };
        f.what = format!("{what} ({shape})");
        let region = match shape {
            "box" => Region::Box { min: f.vector("min")?, max: f.vector("max")? },
            "sphere" => Region::Sphere { centre: f.vector("centre")?, radius: f.number("radius")? },
            "cylinder" => Region::Cylinder { centre: f.vector("centre")?, radius: f.number("radius")?, z_min: f.number_or("z_min", f64::NEG_INFINITY)?, z_max: f.number_or("z_max", f64::INFINITY)? },
            "height_band" => Region::HeightBand { min: f.number_or("min", f64::NEG_INFINITY)?, max: f.number_or("max", f64::INFINITY)? },
            "cluster" => Region::Cluster { seed: f.vector("seed")?, gap: f.number("gap")? },
            other => return invalid(format!("{what}: unknown shape {other:?} (box, sphere, cylinder, height_band, cluster)")),
        };
        f.done()?;
        Ok(region)
    }

    /// The region as a JSON object, as [`parse_edits`] reads it.
    pub fn to_json(&self) -> Value {
        // An unbounded end is left out: JSON has no infinity.
        let bound = |m: &mut Map<String, Value>, key: &str, v: f64| {
            if v.is_finite() {
                m.insert(key.into(), json!(v));
            }
        };
        match self {
            Region::Box { min, max } => json!({ "shape": "box", "min": min, "max": max }),
            Region::Sphere { centre, radius } => json!({ "shape": "sphere", "centre": centre, "radius": radius }),
            Region::Cylinder { centre, radius, z_min, z_max } => {
                let mut m = Map::new();
                m.insert("shape".into(), json!("cylinder"));
                m.insert("centre".into(), json!(centre));
                m.insert("radius".into(), json!(radius));
                bound(&mut m, "z_min", *z_min);
                bound(&mut m, "z_max", *z_max);
                Value::Object(m)
            }
            Region::HeightBand { min, max } => {
                let mut m = Map::new();
                m.insert("shape".into(), json!("height_band"));
                bound(&mut m, "min", *min);
                bound(&mut m, "max", *max);
                Value::Object(m)
            }
            Region::Cluster { seed, gap } => json!({ "shape": "cluster", "seed": seed, "gap": gap }),
        }
    }
}

/// The voxel (m) a tree is thinned to for [`EditOp::SplitSeeds`], unless the edit says otherwise.
pub const SPLIT_VOXEL: f64 = 0.05;
/// The longest gap (m) a path may cross in [`EditOp::SplitSeeds`], unless the edit says otherwise.
pub const SPLIT_MAX_GAP: f64 = 0.5;

impl EditOp {
    /// The name of the edit, the `op` of its JSON form.
    pub fn name(&self) -> &'static str {
        match self {
            EditOp::Delete { .. } => "delete",
            EditOp::Merge { .. } => "merge",
            EditOp::SplitPlane { .. } => "split_plane",
            EditOp::SplitHeight { .. } => "split_height",
            EditOp::SplitSeeds { .. } => "split_seeds",
            EditOp::Reassign { .. } => "reassign",
        }
    }

    /// Read one edit from its JSON object. `what` names it in errors.
    pub fn from_json(v: &Value, what: &str) -> Result<EditOp> {
        let mut f = Fields::new(what, v)?;
        let Some(op) = f.need("op")?.as_str() else { return invalid(format!("{what}: `op` must be a string")) };
        f.what = format!("{what} ({op})");
        // A note for the reader of the file; it changes nothing.
        f.get("note");
        let edit = match op {
            "delete" => {
                let tree = f.id("tree")?;
                let noise = match f.target("to", Some(Target::Unassigned))? {
                    Target::Unassigned => false,
                    Target::Noise => true,
                    _ => return invalid(format!("{}: `to` must be \"none\" or \"noise\"", f.what)),
                };
                EditOp::Delete { tree, noise }
            }
            "merge" => EditOp::Merge { trees: f.ids("trees")?, into: f.id("into")? },
            "split_plane" => EditOp::SplitPlane { tree: f.id("tree")?, point: f.vector("point")?, normal: f.vector("normal")?, to: f.target("to", Some(Target::New))? },
            "split_height" => EditOp::SplitHeight { tree: f.id("tree")?, height: f.number("height")?, to: f.target("to", Some(Target::New))? },
            "split_seeds" => {
                let tree = f.id("tree")?;
                let what = f.what.clone();
                let Some(list) = f.need("seeds")?.as_array() else { return invalid(format!("{what}: `seeds` must be a list of points")) };
                let seeds = list.iter().map(|s| vector(s, &format!("{what}: each of `seeds`"))).collect::<Result<Vec<Point>>>()?;
                EditOp::SplitSeeds { tree, seeds, voxel: f.number_or("voxel", SPLIT_VOXEL)?, max_gap: f.number_or("max_gap", SPLIT_MAX_GAP)? }
            }
            "reassign" => {
                let region = Region::from_json(f.need("region")?, &format!("{}: region", f.what))?;
                let from = if f.map.get("from").is_some_and(|v| !v.is_null()) { Some(f.ids("from")?) } else { None };
                f.read.push("from");
                let to = f.target("to", None)?;
                let max_points = match f.get("max_points") {
                    None => None,
                    Some(v) => match v.as_u64() {
                        Some(n) => Some(n as usize),
                        None => return invalid(format!("{}: `max_points` must be a whole number, zero or more", f.what)),
                    },
                };
                EditOp::Reassign { region, from, to, max_points }
            }
            other => return invalid(format!("{what}: unknown op {other:?} (delete, merge, split_plane, split_height, split_seeds, reassign)")),
        };
        f.done()?;
        Ok(edit)
    }

    /// The edit as a JSON object, as [`parse_edits`] reads it.
    pub fn to_json(&self) -> Value {
        match self {
            EditOp::Delete { tree, noise } => json!({ "op": "delete", "tree": tree, "to": if *noise { "noise" } else { "none" } }),
            EditOp::Merge { trees, into } => json!({ "op": "merge", "trees": trees, "into": into }),
            EditOp::SplitPlane { tree, point, normal, to } => json!({ "op": "split_plane", "tree": tree, "point": point, "normal": normal, "to": target_json(*to) }),
            EditOp::SplitHeight { tree, height, to } => json!({ "op": "split_height", "tree": tree, "height": height, "to": target_json(*to) }),
            EditOp::SplitSeeds { tree, seeds, voxel, max_gap } => json!({ "op": "split_seeds", "tree": tree, "seeds": seeds, "voxel": voxel, "max_gap": max_gap }),
            EditOp::Reassign { region, from, to, max_points } => {
                let mut m = Map::new();
                m.insert("op".into(), json!("reassign"));
                m.insert("region".into(), region.to_json());
                if let Some(from) = from {
                    m.insert("from".into(), json!(from));
                }
                m.insert("to".into(), target_json(*to));
                if let Some(most) = max_points {
                    m.insert("max_points".into(), json!(most));
                }
                Value::Object(m)
            }
        }
    }
}

/// Read a list of edits from JSON text: a list of edit objects, or an
/// object whose `edits` is that list. Every field must be one the edit
/// knows; a `note` on an edit is carried for the reader and ignored.
///
/// ```json
/// {"edits": [
///   {"op": "delete", "tree": 14, "to": "noise"},
///   {"op": "merge", "trees": [3, 7], "into": 3},
///   {"op": "split_seeds", "tree": 5, "seeds": [[1.2, 3.4, 1.3], [2.0, 3.1, 1.3]]},
///   {"op": "split_height", "tree": 9, "height": 12.0, "to": "new"},
///   {"op": "split_plane", "tree": 9, "point": [0, 0, 0], "normal": [1, 0, 0], "to": 4},
///   {"op": "reassign", "region": {"shape": "cluster", "seed": [4.0, 2.0, 6.5], "gap": 0.1}, "to": 8},
///   {"op": "reassign", "region": {"shape": "sphere", "centre": [4, 2, 6], "radius": 1.0}, "from": [8], "to": "none"}
/// ]}
/// ```
pub fn parse_edits(text: &str) -> Result<Vec<EditOp>> {
    let doc: Value = match serde_json::from_str(text) {
        Ok(v) => v,
        Err(e) => return invalid(format!("the edits are not valid JSON: {e}")),
    };
    let list = match &doc {
        Value::Array(list) => list,
        Value::Object(map) => match map.get("edits").and_then(Value::as_array) {
            Some(list) => list,
            None => return invalid("the edits file must be a list of edits, or an object with an `edits` list"),
        },
        _ => return invalid("the edits file must be a list of edits, or an object with an `edits` list"),
    };
    list.iter().enumerate().map(|(k, v)| EditOp::from_json(v, &format!("edit {}", k + 1))).collect()
}

/// Give every `reassign` that sets no limit of its own the limit
/// `max_points`: the guard of [`EditOp::Reassign`] for a whole list, for
/// edits that come from a program rather than a person.
pub fn limit_reassigned(ops: &mut [EditOp], max_points: usize) {
    for op in ops {
        if let EditOp::Reassign { max_points: limit @ None, .. } = op {
            *limit = Some(max_points);
        }
    }
}

/// A list of edits as the JSON document [`parse_edits`] reads.
pub fn edits_json(ops: &[EditOp]) -> Value {
    json!({ "edits": ops.iter().map(EditOp::to_json).collect::<Vec<_>>() })
}

/// What a list of edits did, as a JSON list of `{"edit": ..., "result": ...}`.
pub fn log_json(ops: &[EditOp], done: &[Applied]) -> Value {
    Value::Array(ops.iter().zip(done).map(|(op, a)| json!({ "edit": op.to_json(), "result": a.to_json() })).collect())
}

// ------------------------------------------------------------- tree records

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
/// Heights and point counts are taken afresh for every tree; without
/// `heights`, height is measured from the lowest point of the cloud.
pub fn refresh_trees(points: &[Point], heights: Option<&[f64]>, labels: &[i64], old: &[Tree]) -> Vec<Tree> {
    let mut members: BTreeMap<i64, Vec<u32>> = BTreeMap::new();
    for (i, &l) in labels.iter().enumerate() {
        if l > 0 {
            members.entry(l).or_default().push(i as u32);
        }
    }
    let floor = points.iter().map(|p| p[2]).filter(|z| z.is_finite()).fold(f64::INFINITY, f64::min);
    let height_of = |i: u32| heights.map_or(points[i as usize][2] - floor, |h| h[i as usize]);
    let mut trees: Vec<Tree> = members
        .iter()
        .map(|(&id, idx)| {
            if let Some(t) = old.iter().find(|t| t.tree_id == id) {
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
            let xy: Vec<[f64; 2]> = band.iter().map(|&i| [points[i as usize][0], points[i as usize][1]]).collect();
            let (mut x, mut y, mut dbh, mut rmse) = (median(&mut xy.iter().map(|p| p[0]).collect::<Vec<_>>()), median(&mut xy.iter().map(|p| p[1]).collect::<Vec<_>>()), f64::NAN, f64::NAN);
            if xy.len() >= 10 {
                if let Ok((cx, cy, r, e)) = fit_circle(&xy) {
                    if (0.01..=1.5).contains(&r) && e < 0.05 && (cx - x).hypot(cy - y) < 1.0 {
                        (x, y, dbh, rmse) = (cx, cy, 2.0 * r, e);
                    }
                }
            }
            Tree { tree_id: id, x, y, dbh, height: f64::NAN, n_points: idx.len(), inlier_fraction: f64::NAN, n_slices: 0, rmse, lean_deg: f64::NAN, quality: 0.0 }
        })
        .collect();
    let wide: Vec<i64> = labels.iter().map(|&l| if l > 0 { l } else { -1 }).collect();
    let h: Vec<f64> = (0..points.len() as u32).map(height_of).collect();
    tree_heights(&h, &wide, &mut trees, 100.0);
    trees
}

// ------------------------------------------------------------------- report

/// What a reviewer needs to know of one tree to judge its segmentation.
#[derive(Debug, Clone, PartialEq)]
pub struct TreeSummary {
    pub tree_id: i64,
    pub n_points: usize,
    /// The corners of the tree's bounding box (m, the cloud's frame).
    pub min: Point,
    pub max: Point,
    /// The middle of the tree's lowest points (the lowest tenth by height), in plan.
    pub base: [f64; 2],
    /// The height above ground of the tree's lowest and highest points (m).
    /// A tree whose lowest point is well off the ground has no stem of its
    /// own in the cloud: a piece of a neighbour's crown, most often.
    pub lowest: f64,
    pub highest: f64,
    /// The horizontal distance from the base that 95 % of the points lie within (m).
    pub crown_radius: f64,
    /// The horizontal distance (m) from the base to the middle of the
    /// points: large for a leaning tree, and for two trees under one label.
    pub offset: f64,
}

/// Two trees that touch.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Contact {
    pub a: i64,
    pub b: i64,
    /// The number of cells of the contact grid that hold points of both.
    pub shared_cells: usize,
    /// The middle of those cells (m, the cloud's frame): where to look.
    pub at: Point,
}

/// A summary of every tree of a segmentation, by tree id.
pub fn summarise(points: &[Point], heights: Option<&[f64]>, labels: &[i64]) -> Vec<TreeSummary> {
    let mut members: BTreeMap<i64, Vec<u32>> = BTreeMap::new();
    for (i, &l) in labels.iter().enumerate() {
        if l > 0 && finite(&points[i]) {
            members.entry(l).or_default().push(i as u32);
        }
    }
    let floor = points.iter().map(|p| p[2]).filter(|z| z.is_finite()).fold(f64::INFINITY, f64::min);
    let height_of = |i: u32| heights.map_or(points[i as usize][2] - floor, |h| h[i as usize]);
    members
        .iter()
        .map(|(&tree_id, idx)| {
            let (mut min, mut max) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
            for &i in idx {
                for k in 0..3 {
                    min[k] = min[k].min(points[i as usize][k]);
                    max[k] = max[k].max(points[i as usize][k]);
                }
            }
            let mut hs: Vec<f64> = idx.iter().map(|&i| height_of(i)).filter(|h| h.is_finite()).collect();
            hs.sort_unstable_by(f64::total_cmp);
            let (lowest, highest) = (hs.first().copied().unwrap_or(f64::NAN), hs.last().copied().unwrap_or(f64::NAN));
            let cut = hs.get(hs.len() / 10).copied().unwrap_or(f64::INFINITY);
            let low: Vec<u32> = idx.iter().copied().filter(|&i| !(height_of(i) > cut)).collect();
            let base = [median(&mut low.iter().map(|&i| points[i as usize][0]).collect::<Vec<_>>()), median(&mut low.iter().map(|&i| points[i as usize][1]).collect::<Vec<_>>())];
            let mut reach: Vec<f64> = idx.iter().map(|&i| (points[i as usize][0] - base[0]).hypot(points[i as usize][1] - base[1])).collect();
            reach.sort_unstable_by(f64::total_cmp);
            let crown_radius = reach[((reach.len() - 1) as f64 * 0.95).round() as usize];
            let n = idx.len() as f64;
            let middle = [idx.iter().map(|&i| points[i as usize][0]).sum::<f64>() / n, idx.iter().map(|&i| points[i as usize][1]).sum::<f64>() / n];
            TreeSummary { tree_id, n_points: idx.len(), min, max, base, lowest, highest, crown_radius, offset: (middle[0] - base[0]).hypot(middle[1] - base[1]) }
        })
        .collect()
}

/// The pairs of trees that touch: those with points in a common cell of a
/// grid of `cell` metres, most shared cells first.
pub fn contacts(points: &[Point], labels: &[i64], cell: f64) -> Result<Vec<Contact>> {
    if !(cell > 0.0) {
        return invalid("the contact cell must be positive");
    }
    let key = |p: &Point| [(p[0] / cell).floor() as i64, (p[1] / cell).floor() as i64, (p[2] / cell).floor() as i64];
    // The trees of each cell; nearly every cell holds one.
    let mut cells: HashMap<[i64; 3], Vec<i64>> = HashMap::new();
    for (p, &l) in points.iter().zip(labels) {
        if l > 0 && finite(p) {
            let held = cells.entry(key(p)).or_default();
            if !held.contains(&l) {
                held.push(l);
            }
        }
    }
    let mut pairs: BTreeMap<(i64, i64), (usize, [f64; 3])> = BTreeMap::new();
    for (k, held) in &cells {
        for (n, &a) in held.iter().enumerate() {
            for &b in &held[n + 1..] {
                let e = pairs.entry((a.min(b), a.max(b))).or_insert((0, [0.0; 3]));
                e.0 += 1;
                for d in 0..3 {
                    e.1[d] += (k[d] as f64 + 0.5) * cell;
                }
            }
        }
    }
    let mut out: Vec<Contact> = pairs.into_iter().map(|((a, b), (n, sum))| Contact { a, b, shared_cells: n, at: [sum[0] / n as f64, sum[1] / n as f64, sum[2] / n as f64] }).collect();
    out.sort_by(|x, y| y.shared_cells.cmp(&x.shared_cells).then((x.a, x.b).cmp(&(y.a, y.b))));
    Ok(out)
}

/// The review report of a segmentation as a JSON document: the trees
/// ([`summarise`]), their contacts ([`contacts`]) and the count of points
/// that are no tree and noise.
pub fn report_json(points: &[Point], heights: Option<&[f64]>, labels: &[i64], cell: f64) -> Result<Value> {
    // JSON has no NaN: a number that is not finite is written as null.
    let num = |v: f64| if v.is_finite() { json!((v * 1000.0).round() / 1000.0) } else { Value::Null };
    let vec = |v: &[f64]| Value::Array(v.iter().map(|&x| num(x)).collect());
    let trees: Vec<Value> = summarise(points, heights, labels)
        .iter()
        .map(|t| json!({ "tree_id": t.tree_id, "n_points": t.n_points, "min": vec(&t.min), "max": vec(&t.max), "base": vec(&t.base), "lowest": num(t.lowest), "highest": num(t.highest), "crown_radius": num(t.crown_radius), "offset": num(t.offset) }))
        .collect();
    let touching: Vec<Value> = contacts(points, labels, cell)?.iter().map(|c| json!({ "a": c.a, "b": c.b, "shared_cells": c.shared_cells, "at": vec(&c.at) })).collect();
    Ok(json!({
        "n_points": points.len(),
        "unassigned": labels.iter().filter(|&&l| l <= 0 && l != NOISE).count(),
        "noise": labels.iter().filter(|&&l| l == NOISE).count(),
        "heights_above_ground": heights.is_some(),
        "contact_cell": cell,
        "trees": trees,
        "contacts": touching,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A stem of points up the z axis at (x, y), `n` points from 0 to `top`, labelled `id`.
    fn stem(points: &mut Vec<Point>, labels: &mut Vec<i64>, x: f64, y: f64, top: f64, n: usize, id: i64) {
        for k in 0..n {
            points.push([x, y, top * k as f64 / (n - 1) as f64]);
            labels.push(id);
        }
    }

    fn count(labels: &[i64], id: i64) -> usize {
        labels.iter().filter(|&&l| l == id).count()
    }

    #[test]
    fn trees_are_deleted_and_merged() {
        let (mut p, mut l) = (Vec::new(), Vec::new());
        stem(&mut p, &mut l, 0.0, 0.0, 10.0, 50, 1);
        stem(&mut p, &mut l, 2.0, 0.0, 10.0, 50, 2);
        stem(&mut p, &mut l, 4.0, 0.0, 10.0, 50, 3);
        let done = apply(&p, None, &mut l, &EditOp::Merge { trees: vec![1, 2], into: 1 }).unwrap();
        assert_eq!((done.changed, done.emptied.clone(), count(&l, 1)), (50, vec![2], 100));
        let done = apply(&p, None, &mut l, &EditOp::Delete { tree: 3, noise: true }).unwrap();
        assert_eq!((done.changed, done.emptied, count(&l, NOISE)), (50, vec![3], 50));
        // Trees that are not there, and a merge with nothing to do, are refused.
        assert!(apply(&p, None, &mut l, &EditOp::Delete { tree: 3, noise: false }).is_err());
        assert!(apply(&p, None, &mut l, &EditOp::Merge { trees: vec![1], into: 1 }).is_err());
        // Merging into an id no tree has makes that tree.
        let done = apply(&p, None, &mut l, &EditOp::Merge { trees: vec![1], into: 9 }).unwrap();
        assert_eq!((done.new_trees, count(&l, 9)), (vec![9], 100));
    }

    #[test]
    fn trees_are_split_by_height_plane_and_seeds() {
        let (mut p, mut l) = (Vec::new(), Vec::new());
        stem(&mut p, &mut l, 0.0, 0.0, 10.0, 101, 1);
        let h: Vec<f64> = p.iter().map(|q| q[2]).collect();
        let done = apply(&p, Some(&h), &mut l, &EditOp::SplitHeight { tree: 1, height: 6.0, to: Target::New }).unwrap();
        assert_eq!((done.new_trees, count(&l, 1), count(&l, 2)), (vec![2], 61, 40));
        assert!(apply(&p, None, &mut l, &EditOp::SplitHeight { tree: 1, height: 3.0, to: Target::New }).is_err(), "no heights");
        assert!(apply(&p, Some(&h), &mut l, &EditOp::SplitHeight { tree: 1, height: 30.0, to: Target::New }).is_err(), "nothing above");

        // Two stems a metre apart under one label, joined by a bridge at the top.
        let (mut p, mut l) = (Vec::new(), Vec::new());
        stem(&mut p, &mut l, 0.0, 0.0, 5.0, 101, 1);
        stem(&mut p, &mut l, 1.0, 0.0, 5.0, 101, 1);
        for k in 1..20 {
            p.push([k as f64 * 0.05, 0.0, 5.0]);
            l.push(1);
        }
        let mut by_plane = l.clone();
        let done = apply(&p, None, &mut by_plane, &EditOp::SplitPlane { tree: 1, point: [0.5, 0.0, 0.0], normal: [1.0, 0.0, 0.0], to: Target::New }).unwrap();
        assert_eq!(done.new_trees, vec![2]);
        assert!(p.iter().zip(&by_plane).all(|(q, &id)| (q[0] > 0.5) == (id == 2)));

        let done = apply(&p, None, &mut l, &EditOp::SplitSeeds { tree: 1, seeds: vec![[0.0, 0.0, 1.3], [1.0, 0.0, 1.3]], voxel: 0.02, max_gap: 0.2 }).unwrap();
        assert_eq!(done.new_trees, vec![2]);
        // Each stem goes whole to its seed, and the bridge is shared at its middle.
        assert!(p.iter().zip(&l).all(|(q, &id)| (q[0] - 0.5).abs() < 0.06 || (q[0] > 0.5) == (id == 2)), "{:?}", p.iter().zip(&l).filter(|(q, &id)| (q[0] > 0.5) != (id == 2)).collect::<Vec<_>>());
        assert!(count(&l, 1) > 100 && count(&l, 2) > 100);
        // A seed away from the tree is refused.
        assert!(apply(&p, None, &mut l, &EditOp::SplitSeeds { tree: 1, seeds: vec![[0.0, 0.0, 1.3], [9.0, 0.0, 1.3]], voxel: 0.02, max_gap: 0.2 }).is_err());
    }

    #[test]
    fn regions_are_reassigned() {
        let (mut p, mut l) = (Vec::new(), Vec::new());
        stem(&mut p, &mut l, 0.0, 0.0, 10.0, 101, 1);
        stem(&mut p, &mut l, 2.0, 0.0, 10.0, 101, 2);
        // A clump beside the second stem, apart from it, wrongly part of the first tree.
        for k in 0..30 {
            p.push([2.5 + 0.01 * k as f64, 0.0, 4.0]);
            l.push(1);
        }
        let done = apply(&p, None, &mut l, &EditOp::Reassign { region: Region::Cluster { seed: [2.6, 0.0, 4.0], gap: 0.05 }, from: None, to: Target::Tree(2), max_points: None }).unwrap();
        assert_eq!((done.changed, count(&l, 1), count(&l, 2)), (30, 101, 131), "the clump alone moves: the stem is not joined to it");

        // A sphere takes points of every label, or of those asked for.
        let ball = Region::Sphere { centre: [1.0, 0.0, 0.0], radius: 1.5 };
        let mut only = l.clone();
        apply(&p, None, &mut only, &EditOp::Reassign { region: ball.clone(), from: Some(vec![2]), to: Target::Unassigned, max_points: None }).unwrap();
        assert!(count(&only, 1) == 101 && count(&only, 2) < 131 && count(&only, UNASSIGNED) > 0);
        let done = apply(&p, None, &mut l, &EditOp::Reassign { region: ball, from: None, to: Target::New, max_points: None }).unwrap();
        assert_eq!(done.new_trees, vec![3]);
        assert!(count(&l, 3) > 0 && count(&l, 1) < 101 && count(&l, 2) < 131);

        // A cylinder between elevations, and a band of heights.
        let h: Vec<f64> = p.iter().map(|q| q[2]).collect();
        apply(&p, None, &mut l, &EditOp::Reassign { region: Region::Cylinder { centre: [0.0, 0.0], radius: 0.5, z_min: 8.0, z_max: f64::INFINITY }, from: None, to: Target::Noise, max_points: None }).unwrap();
        assert!(p.iter().zip(&l).all(|(q, &id)| (q[0] == 0.0 && q[2] >= 8.0) == (id == NOISE)));
        apply(&p, Some(&h), &mut l, &EditOp::Reassign { region: Region::HeightBand { min: 9.0, max: f64::INFINITY }, from: Some(vec![2]), to: Target::Unassigned, max_points: None }).unwrap();
        assert!(p.iter().zip(&l).filter(|(q, _)| q[0] == 2.0 && q[2] >= 9.0).all(|(_, &id)| id == UNASSIGNED));
        // A limit on the points an edit may move refuses a larger one and leaves the labels alone.
        let before = l.clone();
        let whole = Region::HeightBand { min: f64::NEG_INFINITY, max: f64::INFINITY };
        let err = apply(&p, Some(&h), &mut l, &EditOp::Reassign { region: whole.clone(), from: None, to: Target::New, max_points: Some(100) }).unwrap_err();
        assert!(err.to_string().contains("more than max_points (100)"), "{err}");
        assert_eq!(l, before);
        let mut ops = vec![EditOp::Reassign { region: whole.clone(), from: None, to: Target::New, max_points: None }, EditOp::Reassign { region: whole, from: None, to: Target::New, max_points: Some(7) }, EditOp::Delete { tree: 1, noise: false }];
        limit_reassigned(&mut ops, 100);
        assert!(matches!(ops[0], EditOp::Reassign { max_points: Some(100), .. }) && matches!(ops[1], EditOp::Reassign { max_points: Some(7), .. }));
        assert!(apply_all(&p, Some(&h), &mut l, &ops).is_err());
        // An empty region is an error, not a silent nothing.
        assert!(apply(&p, None, &mut l, &EditOp::Reassign { region: Region::Sphere { centre: [50.0, 0.0, 0.0], radius: 1.0 }, from: None, to: Target::New, max_points: None }).is_err());
    }

    #[test]
    fn a_failed_edit_undoes_the_ones_before_it() {
        let (mut p, mut l) = (Vec::new(), Vec::new());
        stem(&mut p, &mut l, 0.0, 0.0, 10.0, 50, 1);
        stem(&mut p, &mut l, 2.0, 0.0, 10.0, 50, 2);
        let before = l.clone();
        let err = apply_all(&p, None, &mut l, &[EditOp::Merge { trees: vec![2], into: 1 }, EditOp::Delete { tree: 2, noise: false }]).unwrap_err();
        assert!(err.to_string().contains("edit 2 (delete)"), "{err}");
        assert_eq!(l, before);
        let done = apply_all(&p, None, &mut l, &[EditOp::Merge { trees: vec![2], into: 1 }, EditOp::Delete { tree: 1, noise: false }]).unwrap();
        assert_eq!((done.len(), count(&l, UNASSIGNED)), (2, 100));
    }

    #[test]
    fn edits_read_from_json_and_write_back() {
        let text = r#"{"edits": [
            {"op": "delete", "tree": 14, "to": "noise", "note": "a shrub"},
            {"op": "merge", "trees": [3, 7], "into": 3},
            {"op": "split_seeds", "tree": 5, "seeds": [[1.2, 3.4, 1.3], [2.0, 3.1, 1.3]]},
            {"op": "split_height", "tree": 9, "height": 12.0},
            {"op": "split_plane", "tree": 9, "point": [0, 0, 0], "normal": [1, 0, 0], "to": 4},
            {"op": "reassign", "region": {"shape": "cluster", "seed": [4.0, 2.0, 6.5], "gap": 0.1}, "to": 8},
            {"op": "reassign", "region": {"shape": "cylinder", "centre": [4, 2], "radius": 1.0, "z_min": 3}, "from": [8, 0], "to": "none"},
            {"op": "reassign", "region": {"shape": "height_band", "max": 0.3}, "to": "noise"},
            {"op": "reassign", "region": {"shape": "box", "min": [0, 0, 0], "max": [1, 1, 1]}, "to": "new", "max_points": 5000}
        ]}"#;
        let ops = parse_edits(text).unwrap();
        assert_eq!(ops.len(), 9);
        assert_eq!(ops[0], EditOp::Delete { tree: 14, noise: true });
        assert_eq!(ops[2], EditOp::SplitSeeds { tree: 5, seeds: vec![[1.2, 3.4, 1.3], [2.0, 3.1, 1.3]], voxel: SPLIT_VOXEL, max_gap: SPLIT_MAX_GAP });
        assert!(matches!(ops[8], EditOp::Reassign { max_points: Some(5000), .. }));
        assert_eq!(ops[3], EditOp::SplitHeight { tree: 9, height: 12.0, to: Target::New });
        assert_eq!(ops[6], EditOp::Reassign { region: Region::Cylinder { centre: [4.0, 2.0], radius: 1.0, z_min: 3.0, z_max: f64::INFINITY }, from: Some(vec![8, 0]), to: Target::Unassigned, max_points: None });
        // What is written reads back the same, a bare list included.
        let again = parse_edits(&edits_json(&ops).to_string()).unwrap();
        assert_eq!(again, ops);
        assert_eq!(parse_edits(&edits_json(&ops)["edits"].to_string()).unwrap(), ops);

        // Mistakes are named, not passed over.
        for (bad, says) in [
            (r#"[{"op": "delete", "tree": 1, "too": "noise"}]"#, "unknown field `too`"),
            (r#"[{"op": "delete"}]"#, "`tree` is missing"),
            (r#"[{"op": "remove", "tree": 1}]"#, "unknown op"),
            (r#"[{"op": "merge", "trees": [1, 2.5], "into": 1}]"#, "list of whole numbers"),
            (r#"[{"op": "reassign", "region": {"shape": "sphere", "centre": [0, 0], "radius": 1}, "to": 2}]"#, "list of 3 numbers"),
            (r#"[{"op": "reassign", "region": {"shape": "blob"}, "to": 2}]"#, "unknown shape"),
            (r#"[{"op": "reassign", "region": {"shape": "sphere", "centre": [0, 0, 0], "radius": 1}}]"#, "`to` is missing"),
            (r#"{"edit": []}"#, "`edits` list"),
            ("not json", "not valid JSON"),
        ] {
            let err = parse_edits(bad).unwrap_err().to_string();
            assert!(err.contains(says), "{bad}: {err}");
        }
    }

    #[test]
    fn records_and_the_report_follow_the_labels() {
        let (mut p, mut l) = (Vec::new(), Vec::new());
        // A ring of points round each stem so a circle can be fitted.
        for (id, cx) in [(1, 0.0), (2, 3.0)] {
            for k in 0..400 {
                let (a, z) = (k as f64 * 0.7, 12.0 * k as f64 / 399.0);
                p.push([cx + 0.15 * a.cos(), 0.15 * a.sin(), z]);
                l.push(id);
            }
        }
        let h: Vec<f64> = p.iter().map(|q| q[2]).collect();
        let old = vec![Tree { tree_id: 1, x: 0.0, y: 0.0, dbh: 0.31, height: 12.0, n_points: 400, inlier_fraction: 0.9, n_slices: 8, rmse: 0.004, lean_deg: 1.0, quality: 0.8 }];
        let trees = refresh_trees(&p, Some(&h), &l, &old);
        assert_eq!(trees.len(), 2);
        assert_eq!((trees[0].dbh, trees[0].n_slices), (0.31, 8), "a tree that was there keeps its stem");
        assert!((trees[1].dbh - 0.30).abs() < 0.01 && (trees[1].x - 3.0).abs() < 0.01, "{:?}", trees[1]);
        assert!((trees[1].height - 12.0).abs() < 1e-9 && trees[1].n_points == 400);
        // A tree with no points left is dropped.
        apply(&p, Some(&h), &mut l, &EditOp::Delete { tree: 1, noise: false }).unwrap();
        assert_eq!(refresh_trees(&p, Some(&h), &l, &old).iter().map(|t| t.tree_id).collect::<Vec<_>>(), vec![2]);

        // Two trees that share space are reported as touching, with where.
        let (mut p, mut l) = (Vec::new(), Vec::new());
        stem(&mut p, &mut l, 0.0, 0.0, 10.0, 101, 1);
        stem(&mut p, &mut l, 0.02, 0.0, 10.0, 101, 2);
        stem(&mut p, &mut l, 5.0, 0.0, 4.0, 41, 3);
        let h: Vec<f64> = p.iter().map(|q| q[2] + 0.5 * (q[0] == 5.0) as u8 as f64).collect();
        let touching = contacts(&p, &l, 0.1).unwrap();
        assert_eq!(touching.len(), 1);
        assert_eq!((touching[0].a, touching[0].b), (1, 2));
        assert!(touching[0].shared_cells > 50 && (touching[0].at[2] - 5.0).abs() < 0.2);
        let s = summarise(&p, Some(&h), &l);
        assert_eq!(s.iter().map(|t| t.tree_id).collect::<Vec<_>>(), vec![1, 2, 3]);
        assert!((s[2].lowest - 0.5).abs() < 1e-9 && (s[2].highest - 4.5).abs() < 1e-9 && s[2].crown_radius < 1e-9);
        let report = report_json(&p, Some(&h), &l, 0.1).unwrap();
        assert_eq!(report["trees"].as_array().unwrap().len(), 3);
        assert_eq!(report["contacts"][0]["a"], 1);
        assert_eq!(report["unassigned"], 0);
    }
}
