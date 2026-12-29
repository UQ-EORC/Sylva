// Sylva: LiDAR processing for forest ecology and remote sensing research.
// Copyright (C) 2026 Tim Devereux, The University of Queensland.
// Free software under the GNU General Public License v3.0 or later;
// see the LICENSE file. There is no warranty, to the extent permitted by law.
//! The processing steps the interface offers, each a plain function over
//! `sylva-rs` that runs on a worker thread and returns an [`Outcome`].

use std::io::Write;
use std::path::{Path, PathBuf};

use sylva_rs::geo::masks::Expr;
use sylva_rs::ground::{CsfParams, PmfParams};
use sylva_rs::trees::prune::PruneParams;
use sylva_rs::trees::stems::StemParams;
use sylva_rs::trees::{SegmentParams, Tree};
use sylva_rs::{filters, ground, Attr, PointCloud, Raster};

/// What a finished step hands back to the interface.
pub enum Outcome {
    /// A cloud to add as a new layer.
    Layer { name: String, path: Option<PathBuf>, cloud: PointCloud, note: String },
    /// Results to attach to an existing layer.
    Update {
        layer: u64,
        attrs: Vec<(String, Attr)>,
        /// Attribute to colour the layer by afterwards.
        colour_by: Option<String>,
        trees: Option<Vec<Tree>>,
        dtm: Option<Raster>,
        note: String,
    },
    /// Structure models of a layer's trees.
    Qsm { layer: u64, set: Box<crate::analysis::QsmSet>, note: String },
    /// A chart to show with a layer.
    Chart { layer: u64, chart: crate::analysis::Chart, note: String },
    /// Crown area, base height, depth and diameter per tree.
    Crowns { layer: u64, crowns: Vec<(i64, [f64; 4])>, note: String },
    /// Stem residuals per point and the chart that sums them up.
    Quality { layer: u64, residual: Attr, chart: crate::analysis::Chart, note: String },
    /// A coregistered survey and its merged cloud.
    Survey { survey: Box<crate::survey::Survey>, merged: PointCloud, note: String },
    /// Pulse data to add as a layer of its echoes.
    Pulses { name: String, shots: Box<sylva_rs::Shots>, note: String },
    /// A layer was written to a file: it holds no unsaved work until it changes again.
    Saved { layer: u64, path: std::path::PathBuf, cloud: std::sync::Arc<PointCloud>, note: String },
    /// A picture to show with a layer.
    Picture { layer: u64, picture: crate::pulses::Picture, note: String },
    /// A ray-traced voxel grid: its sampled voxels as a new layer, and a chart for the layer it came from.
    Voxels { source: u64, name: String, cloud: PointCloud, grid: std::sync::Arc<sylva_rs::voxel::RayVoxels>, chart: crate::analysis::Chart, note: String },
    /// Leaves placed on a layer's structure models.
    Leaves { layer: u64, mesh: Box<sylva_rs::leaves::LeafMesh>, note: String },
    /// Change between a layer and a later epoch of it.
    Epochs { layer: u64, change: Box<crate::epochs::EpochChange>, note: String },
    /// The trees that are left after pruning, renumbered: what was computed
    /// per tree under the old numbers no longer applies.
    Pruned { layer: u64, tree_id: Attr, trees: Vec<Tree>, note: String },
    /// A project read from a file, to take the place of the session.
    Project(Box<crate::project::Opened>),
    /// The session was written to a project. The layers that still hold the
    /// cloud that was written (each with it) hold no unsaved work.
    ProjectSaved { path: PathBuf, layers: Vec<(u64, std::sync::Arc<PointCloud>)>, note: String },
    /// Several results of one step, applied in order.
    Many(Vec<Outcome>),
    /// The positions the scanner measured a layer from.
    Scanners { layer: u64, scanners: Vec<crate::scanners::Scanner>, note: String },
    /// A product of a layer was written to a file whole, as it stood under `mark`.
    Exported { layer: u64, product: crate::layer::Product, mark: Option<u64>, note: String },
    /// A step of the coregistration workspace.
    Align(Box<crate::align::Done>),
    /// Nothing but a line for the log (a file was written).
    Note(String),
}

pub type OpResult = Result<Outcome, String>;

fn err(e: sylva_rs::Error) -> String {
    e.to_string()
}

/// A count with its thousands set apart: 1,234,567.
pub fn thousands(n: usize) -> String {
    count(n)
}

fn count(n: usize) -> String {
    let s = n.to_string();
    let mut out = String::new();
    for (i, c) in s.chars().enumerate() {
        if i > 0 && (s.len() - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(c);
    }
    out
}

pub fn file_name(path: &Path) -> String {
    path.file_name().map_or_else(|| path.display().to_string(), |n| n.to_string_lossy().into_owned())
}

pub fn load(path: &Path) -> OpResult {
    if crate::project::is_project(path) {
        return crate::project::load(path);
    }
    if path.extension().and_then(|e| e.to_str()).is_some_and(|e| e.eq_ignore_ascii_case("parquet")) {
        return crate::pulses::load(path);
    }
    let cloud = sylva_rs::io::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let note = format!("Read {} points from {}", count(cloud.len()), path.display());
    Ok(Outcome::Layer { name: file_name(path), path: Some(path.to_path_buf()), cloud, note })
}

/// A small synthetic plot: trees of known size on sloping ground.
pub fn synthetic_plot() -> OpResult {
    let trees = sylva_rs::synthetic::als::stand(14, 30.0, 4.0, (12.0, 22.0), 7).map_err(err)?;
    let cloud = sylva_rs::synthetic::forest(&trees, 30.0, 150_000, 3.0, 7);
    let note = format!("Synthetic plot: {} trees, {} points", trees.len(), count(cloud.len()));
    Ok(Outcome::Layer { name: "synthetic plot".into(), path: None, cloud, note })
}

/// Say of an export that it holds all of a product, so that the product is no longer unsaved work.
pub fn exported(result: OpResult, layer: u64, product: crate::layer::Product, mark: Option<u64>) -> OpResult {
    result.map(|outcome| match outcome {
        Outcome::Note(note) => Outcome::Exported { layer, product, mark, note },
        other => other,
    })
}

pub fn save(layer: u64, cloud: &std::sync::Arc<PointCloud>, path: &Path) -> OpResult {
    sylva_rs::io::write(cloud, path).map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(Outcome::Saved { layer, path: path.to_path_buf(), cloud: cloud.clone(), note: format!("Wrote {} points to {}", count(cloud.len()), path.display()) })
}

fn derived(name: &str, suffix: &str, cloud: PointCloud, before: usize) -> OpResult {
    let note = format!("{name}: {suffix} kept {} of {} points", count(cloud.len()), count(before));
    Ok(Outcome::Layer { name: format!("{name} ({suffix})"), path: None, cloud, note })
}

/// What the subsampling and cropping tools take beside their main value.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct CleanSettings {
    /// Voxel downsample: give the centre of mass of each voxel, without attributes, rather than its first point.
    pub centroid: bool,
    /// Random subsample: seed of the draw.
    pub seed: u64,
    /// Crop: lowest and highest z kept (m); no limit where not given.
    pub zmin: Option<f64>,
    pub zmax: Option<f64>,
}

pub fn voxel_downsample(name: &str, cloud: &PointCloud, size: f64, centroid: bool) -> OpResult {
    if !(size.is_finite() && size > 0.0) {
        return Err(format!("voxel size must be positive, got {size}"));
    }
    derived(name, &format!("voxel {size} m"), filters::voxel_downsample(cloud, size, centroid), cloud.len())
}

pub fn random_subsample(name: &str, cloud: &PointCloud, n: usize, seed: u64) -> OpResult {
    derived(name, "random", filters::random_subsample(cloud, n.min(cloud.len()), seed), cloud.len())
}

pub fn outlier_removal(name: &str, cloud: &PointCloud, k: usize, std_ratio: f64) -> OpResult {
    if k == 0 || cloud.len() <= k {
        return Err(format!("outlier removal needs more than {k} points and at least one neighbour"));
    }
    derived(name, "outliers removed", filters::statistical_outlier_removal(cloud, k, std_ratio), cloud.len())
}

pub fn crop_cylinder(name: &str, cloud: &PointCloud, centre: [f64; 2], radius: f64, z: (Option<f64>, Option<f64>)) -> OpResult {
    if !(radius.is_finite() && radius > 0.0) {
        return Err(format!("radius must be positive, got {radius}"));
    }
    derived(name, &format!("r {radius} m"), filters::crop_cylinder(cloud, centre[0], centre[1], radius, z.0.unwrap_or(f64::NEG_INFINITY), z.1.unwrap_or(f64::INFINITY)), cloud.len())
}

/// Keep the points inside the box from `min` to `max`, or with `outside` those not in it.
pub fn crop_box(name: &str, cloud: &PointCloud, min: [f64; 3], max: [f64; 3], outside: bool) -> OpResult {
    if (0..3).any(|k| !min[k].is_finite() || !max[k].is_finite() || min[k] > max[k]) {
        return Err(format!("the box must run from a lower to a higher corner; got {min:?} to {max:?}"));
    }
    let mask: Vec<bool> = filters::crop_box_mask(&cloud.xyz, min, max).into_iter().map(|m| m != outside).collect();
    derived(name, if outside { "outside box" } else { "box" }, cloud.filter(&mask), cloud.len())
}

/// Keep the points that lie behind a polygon drawn over a view: those whose
/// place on screen, under `view_proj` in a view `size` wide and high, falls
/// inside `polygon` (in the units of `size`), whatever their depth. With
/// `outside`, the points that do not. `origin` is what the view subtracts
/// from the coordinates.
pub fn crop_polygon(name: &str, cloud: &PointCloud, origin: [f64; 3], view_proj: &crate::camera::Mat4, size: [f32; 2], polygon: &[[f32; 2]], outside: bool) -> OpResult {
    use rayon::prelude::*;
    if polygon.len() < 3 {
        return Err("a polygon needs at least three corners".into());
    }
    let mask: Vec<bool> = cloud
        .xyz
        .par_iter()
        .map(|p| {
            let c = crate::camera::project(view_proj, [(p[0] - origin[0]) as f32, (p[1] - origin[1]) as f32, (p[2] - origin[2]) as f32]);
            let inside = c[3] > 0.0 && crate::segedit::point_in_polygon([(c[0] / c[3] * 0.5 + 0.5) * size[0], (0.5 - c[1] / c[3] * 0.5) * size[1]], polygon);
            inside != outside
        })
        .collect();
    derived(name, if outside { "outside polygon" } else { "polygon" }, cloud.filter(&mask), cloud.len())
}

/// The points whose value lies from `lo` to `hi`, ends included, as a layer;
/// with `split`, the rest as a second layer. The value is the attribute
/// `attribute`, or the height z without one. A point without a value (not a
/// number) is not in the range.
pub fn filter_values(name: &str, cloud: &PointCloud, attribute: Option<&str>, lo: f64, hi: f64, split: bool) -> OpResult {
    use rayon::prelude::*;
    if !(lo <= hi) {
        return Err(format!("the range must run from a lower to a higher value; got {lo} to {hi}"));
    }
    let what = attribute.unwrap_or("z");
    let mask: Vec<bool> = match attribute {
        Some(a) => {
            let values = cloud.attr(a).ok_or_else(|| format!("{name} has no attribute {a}"))?;
            (0..cloud.len()).into_par_iter().map(|i| values.get_f64(i)).map(|v| v >= lo && v <= hi).collect()
        }
        None => cloud.xyz.par_iter().map(|p| p[2] >= lo && p[2] <= hi).collect(),
    };
    let inside = cloud.filter(&mask);
    let label = format!("{what} {} to {}", short_number(lo), short_number(hi));
    let note = format!("{name}: {what} from {lo} to {hi} holds {} of {} points", count(inside.len()), count(cloud.len()));
    let kept = Outcome::Layer { name: format!("{name} ({label})"), path: None, cloud: inside, note: note.clone() };
    if !split {
        return Ok(kept);
    }
    let rest = cloud.filter(&mask.iter().map(|m| !m).collect::<Vec<_>>());
    Ok(Outcome::Many(vec![Outcome::Layer { name: format!("{name} (not {label})"), path: None, cloud: rest, note: String::new() }, kept]))
}

/// A number as a layer's name takes it: to four significant figures.
fn short_number(v: f64) -> String {
    let digits = (3 - v.abs().max(1e-300).log10().floor() as i32).clamp(0, 6) as usize;
    let text = format!("{v:.digits$}");
    if text.contains('.') { text.trim_end_matches('0').trim_end_matches('.').to_string() } else { text }
}

/// Keep the points an attribute expression holds for, e.g. `height > 2 & classification != 2`.
pub fn filter_expression(name: &str, cloud: &PointCloud, expression: &str) -> OpResult {
    let expr = Expr::parse(expression).map_err(err)?;
    let mask = expr.mask(&cloud.xyz, &cloud.attrs).map_err(err)?;
    derived(name, expression.trim(), cloud.filter(&mask), cloud.len())
}

/// Ground classification method and its parameters.
#[derive(Debug, Clone)]
pub enum GroundMethod {
    Csf(CsfParams),
    Pmf(PmfParams),
}

/// Classify the ground, then take heights above a terrain model of it.
/// Writes `classification` (2 ground, 1 other) and `height`.
pub fn ground_and_heights(layer: u64, cloud: &PointCloud, method: &GroundMethod, dtm_resolution: f64) -> OpResult {
    if !(dtm_resolution.is_finite() && dtm_resolution > 0.0) {
        return Err(format!("terrain resolution must be positive, got {dtm_resolution}"));
    }
    let mask = match method {
        GroundMethod::Csf(p) => ground::csf_ground_mask(&cloud.xyz, p),
        GroundMethod::Pmf(p) => ground::pmf_ground_mask(&cloud.xyz, p),
    }
    .map_err(err)?;
    let ground_points: Vec<_> = cloud.xyz.iter().zip(&mask).filter(|(_, g)| **g).map(|(p, _)| *p).collect();
    let n_ground = ground_points.len();
    let dtm = ground::make_dtm(&ground_points, dtm_resolution, None).map_err(err)?;
    let heights = ground::heights_above(&cloud.xyz, &dtm);
    let note = format!("Ground: {} of {} points; terrain model {} x {} cells at {dtm_resolution} m", count(n_ground), count(cloud.len()), dtm.ncols, dtm.nrows);
    Ok(Outcome::Update {
        layer,
        attrs: vec![("classification".into(), ground::classification_from_mask(&mask)), ("height".into(), Attr::F64(heights))],
        colour_by: Some("height".into()),
        trees: None,
        dtm: Some(dtm),
        note,
    })
}

fn heights(cloud: &PointCloud) -> Result<Vec<f64>, String> {
    cloud.attr_f64("height").ok_or_else(|| "this layer has no 'height' attribute: run Ground and heights first".to_string())
}

/// Find stems and their diameters in a height-normalised cloud.
pub fn detect_stems(layer: u64, cloud: &PointCloud, params: &StemParams) -> OpResult {
    let h = heights(cloud)?;
    let trees = sylva_rs::trees::stems::detect_stems(&cloud.xyz, &h, params);
    let ba: f64 = trees.iter().map(|t| std::f64::consts::PI * 0.25 * t.dbh * t.dbh).sum();
    let note = format!("Found {} stems, basal area {ba:.3} m²", trees.len());
    Ok(Outcome::Update { layer, attrs: Vec::new(), colour_by: None, trees: Some(trees), dtm: None, note })
}

/// A stem measured where the user points at one: a circle fitted to the
/// points within `search_radius` of `point` (horizontally, m), at breast
/// height where the cloud has heights and points there, else at the height of
/// the point itself. The second value says at which height it was measured.
pub fn stem_at(cloud: &PointCloud, point: [f64; 3], search_radius: f64, tree_id: i64) -> Result<(Tree, String), String> {
    use sylva_rs::trees::{fit_circle_ransac, RansacCircleParams};
    const HALF_BAND: f64 = 0.15;
    if !(search_radius.is_finite() && search_radius > 0.0) {
        return Err(format!("the search radius must be positive, got {search_radius}"));
    }
    let near: Vec<usize> = (0..cloud.len()).filter(|&i| (cloud.xyz[i][0] - point[0]).hypot(cloud.xyz[i][1] - point[1]) <= search_radius).collect();
    let xy_of = |keep: &dyn Fn(usize) -> bool| -> Vec<[f64; 2]> { near.iter().filter(|&&i| keep(i)).map(|&i| [cloud.xyz[i][0], cloud.xyz[i][1]]).collect() };
    let fit = |xy: &[[f64; 2]]| -> Option<(f64, f64, f64, usize, f64)> {
        if xy.len() < 10 {
            return None;
        }
        let p = RansacCircleParams { threshold: 0.02, iterations: 400, min_radius: 0.01, max_radius: search_radius, seed: 0 };
        let (cx, cy, r, inliers) = fit_circle_ransac(xy, &p).ok()?;
        let n = inliers.iter().filter(|i| **i).count();
        let rmse = (xy.iter().zip(&inliers).filter(|(_, i)| **i).map(|(q, _)| ((q[0] - cx).hypot(q[1] - cy) - r).powi(2)).sum::<f64>() / n.max(1) as f64).sqrt();
        // The circle must hold the point that was picked, give or take, and enough of the points.
        let holds = (cx - point[0]).hypot(cy - point[1]) <= r + 0.1;
        (n >= 10 && holds && r.is_finite()).then_some((cx, cy, r, n, rmse))
    };
    let heights = cloud.attr_f64("height");
    let at_breast = heights.as_ref().and_then(|h| fit(&xy_of(&|i| (h[i] - 1.3).abs() <= HALF_BAND)));
    let (found, measured_at) = match at_breast {
        Some(f) => (Some(f), "at breast height".to_string()),
        None => (fit(&xy_of(&|i| (cloud.xyz[i][2] - point[2]).abs() <= HALF_BAND)), if heights.is_some() { "at the height of the point picked, since no circle fits at breast height".to_string() } else { "at the height of the point picked, since the layer has no heights".to_string() }),
    };
    let Some((x, y, r, n, rmse)) = found else {
        return Err(format!("no stem could be fitted within {search_radius} m of this point: pick a point on the surface of the stem, or change the search radius"));
    };
    Ok((Tree { tree_id, x, y, dbh: 2.0 * r, height: f64::NAN, n_points: n, inlier_fraction: f64::NAN, n_slices: 1, rmse, lean_deg: f64::NAN, quality: 0.0 }, measured_at))
}

/// Give every point to a tree, from the stems found; writes `tree_id`
/// (0 for no tree) and fills the trees' heights, each the
/// `height_percentile` (0 to 100) of its points' heights.
pub fn segment_trees(layer: u64, cloud: &PointCloud, trees: &[Tree], params: &SegmentParams, height_percentile: f64) -> OpResult {
    if trees.is_empty() {
        return Err("no stems on this layer: run Detect stems first".into());
    }
    let h = heights(cloud)?;
    let exclude: Option<Vec<bool>> = cloud.attr("classification").map(|c| (0..cloud.len()).map(|i| c.get_f64(i) == 2.0).collect());
    let mut params = params.clone();
    if exclude.is_some() {
        params.ground_clearance = 0.0;
    }
    let labels = sylva_rs::trees::segment_trees_masked(&cloud.xyz, &h, trees, &params, exclude.as_deref());
    let mut trees = trees.to_vec();
    sylva_rs::trees::tree_heights(&h, &labels, &mut trees, height_percentile);
    let assigned = labels.iter().filter(|&&l| l > 0).count();
    let note = format!("Segmented {} trees: {} of {} points assigned", trees.len(), count(assigned), count(cloud.len()));
    let tree_id = Attr::I32(labels.iter().map(|&l| l.max(0) as i32).collect());
    Ok(Outcome::Update { layer, attrs: vec![("tree_id".into(), tree_id)], colour_by: Some("tree_id".into()), trees: Some(trees), dtm: None, note })
}

/// Drop the trees that are too low, too squat or too weakly supported to be
/// trees, and merge duplicates: the survivors are renumbered from 1 by
/// decreasing diameter and `tree_id` follows (0 for the points let go).
pub fn prune_trees(layer: u64, cloud: &PointCloud, trees: &[Tree], params: &PruneParams) -> OpResult {
    let Some(a) = cloud.attr("tree_id") else { return Err("this layer is not segmented: run Segment trees first".into()) };
    if trees.is_empty() {
        return Err("no trees on this layer: run Detect stems and Segment trees first".into());
    }
    let labels: Vec<i64> = (0..cloud.len())
        .map(|i| {
            let v = a.get_f64(i);
            if v.is_finite() && v > 0.0 { v as i64 } else { -1 }
        })
        .collect();
    let (kept, labels) = sylva_rs::trees::prune::prune_trees(trees, &labels, params).map_err(err)?;
    let kept: Vec<Tree> = kept.into_iter().map(|(_, t)| t).collect();
    let note = format!("Pruned {} trees to {}: {} removed or merged", trees.len(), kept.len(), trees.len() - kept.len());
    let tree_id = Attr::I32(labels.iter().map(|&l| l.max(0) as i32).collect());
    Ok(Outcome::Pruned { layer, tree_id, trees: kept, note })
}

/// The tree table as CSV text, with the crown columns where crowns were measured.
pub fn trees_csv(trees: &[Tree], crowns: &std::collections::BTreeMap<i64, [f64; 4]>) -> String {
    let mut out = String::from("tree_id,x,y,dbh,height,n_points,inlier_fraction,n_slices,rmse,lean_deg,quality");
    if !crowns.is_empty() {
        out.push_str(",crown_area,crown_base_height,crown_depth,crown_diameter");
    }
    out.push('\n');
    for t in trees {
        out.push_str(&format!("{},{:.4},{:.4},{:.4},{:.3},{},{:.3},{},{:.4},{:.2},{:.3}", t.tree_id, t.x, t.y, t.dbh, t.height, t.n_points, t.inlier_fraction, t.n_slices, t.rmse, t.lean_deg, t.quality));
        if !crowns.is_empty() {
            match crowns.get(&t.tree_id) {
                Some(m) => out.push_str(&format!(",{:.3},{:.3},{:.3},{:.3}", m[0], m[1], m[2], m[3])),
                None => out.push_str(",,,,"),
            }
        }
        out.push('\n');
    }
    out
}

pub fn export_trees(trees: &[Tree], crowns: &std::collections::BTreeMap<i64, [f64; 4]>, path: &Path) -> OpResult {
    let mut f = std::fs::File::create(path).map_err(|e| format!("{}: {e}", path.display()))?;
    f.write_all(trees_csv(trees, crowns).as_bytes()).map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(Outcome::Note(format!("Wrote {} trees to {}", trees.len(), path.display())))
}

/// Write text to a file (a chart's values).
pub fn write_text(path: &Path, text: &str, what: &str) -> OpResult {
    std::fs::write(path, text).map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(Outcome::Note(format!("Wrote {what} to {}", path.display())))
}

fn write_raster(r: &Raster, path: &Path) -> Result<(), String> {
    let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("").to_ascii_lowercase();
    match ext.as_str() {
        "asc" => r.write_ascii_grid(path, -9999.0),
        _ => sylva_rs::io::geotiff::write_geotiff(r, path, None),
    }
    .map_err(|e| format!("{}: {e}", path.display()))
}

pub fn export_dtm(dtm: &Raster, path: &Path) -> OpResult {
    write_raster(dtm, path)?;
    Ok(Outcome::Note(format!("Wrote the terrain model to {}", path.display())))
}

pub fn export_chm(cloud: &PointCloud, resolution: f64, path: &Path) -> OpResult {
    let h = heights(cloud)?;
    let chm = ground::make_chm(&cloud.xyz, &h, resolution, None, 0.0).map_err(err)?;
    write_raster(&chm, path)?;
    Ok(Outcome::Note(format!("Wrote the canopy height model ({} x {} cells) to {}", chm.ncols, chm.nrows, path.display())))
}

/// Write RGBA rows as a PNG.
pub fn write_png(path: &Path, size: [u32; 2], rgba: &[u8]) -> Result<(), String> {
    let file = std::fs::File::create(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut encoder = png::Encoder::new(std::io::BufWriter::new(file), size[0], size[1]);
    encoder.set_color(png::ColorType::Rgba);
    encoder.set_depth(png::BitDepth::Eight);
    let mut writer = encoder.write_header().map_err(|e| e.to_string())?;
    writer.write_image_data(rgba).map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A grid of points a metre apart on the ground, 0..10 in x and y, at heights 0 and 5.
    fn lattice() -> PointCloud {
        let mut xyz = Vec::new();
        for x in 0..10 {
            for y in 0..10 {
                for z in [0.0, 5.0] {
                    xyz.push([x as f64, y as f64, z]);
                }
            }
        }
        PointCloud::new(xyz)
    }

    fn points(outcome: OpResult) -> Vec<[f64; 3]> {
        match outcome.unwrap() {
            Outcome::Layer { cloud, .. } => cloud.xyz.clone(),
            _ => panic!("a crop makes a layer"),
        }
    }

    #[test]
    fn a_box_keeps_what_is_inside_or_what_is_outside() {
        let cloud = lattice();
        let inside = points(crop_box("plot", &cloud, [1.5, 1.5, -1.0], [4.5, 3.5, 1.0], false));
        assert_eq!(inside.len(), 3 * 2);
        assert!(inside.iter().all(|p| p[2] == 0.0 && (2.0..=4.0).contains(&p[0]) && (2.0..=3.0).contains(&p[1])));
        let outside = points(crop_box("plot", &cloud, [1.5, 1.5, -1.0], [4.5, 3.5, 1.0], true));
        assert_eq!(outside.len(), 200 - 6);
        assert!(crop_box("plot", &cloud, [2.0, 0.0, 0.0], [1.0, 1.0, 1.0], false).is_err());
    }

    #[test]
    fn a_range_of_values_makes_a_layer_or_splits_one() {
        let mut cloud = lattice();
        let n = cloud.len();
        cloud.set_attr("height", Attr::F64((0..n).map(|i| if i == 0 { f64::NAN } else { i as f64 }).collect())).unwrap();
        // The ends of the range are in it; what has no value is not.
        let kept = points(filter_values("plot", &cloud, Some("height"), 10.0, 19.0, false));
        assert_eq!(kept, cloud.xyz[10..=19].to_vec());
        let Outcome::Many(layers) = filter_values("plot", &cloud, Some("height"), 10.0, 19.0, true).unwrap() else { panic!("a split is two layers") };
        let [Outcome::Layer { name: rest_name, cloud: rest, .. }, Outcome::Layer { name, cloud: inside, .. }] = layers.as_slice() else { panic!("two layers") };
        assert_eq!((name.as_str(), rest_name.as_str()), ("plot (height 10 to 19)", "plot (not height 10 to 19)"));
        assert_eq!((inside.len(), rest.len()), (10, n - 10));
        assert!(rest.attr("height").unwrap().get_f64(0).is_nan(), "the point without a value goes with the rest");
        // Without an attribute the value is the height z.
        let z: Vec<f64> = cloud.xyz.iter().map(|p| p[2]).collect();
        let (lo, hi) = (z.iter().copied().fold(f64::INFINITY, f64::min), z.iter().copied().fold(f64::NEG_INFINITY, f64::max));
        assert_eq!(points(filter_values("plot", &cloud, None, lo, hi, false)).len(), n);
        assert_eq!(points(filter_values("plot", &cloud, None, lo, lo, false)).len(), z.iter().filter(|&&v| v == lo).count());
        assert!(filter_values("plot", &cloud, Some("height"), 5.0, 1.0, false).is_err());
        assert!(filter_values("plot", &cloud, Some("height"), f64::NAN, 1.0, false).is_err());
        assert!(filter_values("plot", &cloud, Some("missing"), 0.0, 1.0, false).is_err());
        assert_eq!((short_number(0.1 + 0.2), short_number(12.0), short_number(-1234.5678), short_number(0.000123456)), ("0.3".to_string(), "12".to_string(), "-1235".to_string(), "0.000123".to_string()));
    }

    #[test]
    fn a_polygon_keeps_everything_behind_it() {
        let cloud = lattice();
        // Seen from straight above, a triangle drawn over the plot is a triangle on the ground.
        let mut camera = crate::camera::Camera { ortho: true, ..Default::default() };
        camera.top();
        camera.fit([0.0, 0.0, 0.0], [9.0, 9.0, 5.0]);
        let size = [800.0, 800.0];
        let px = |p: [f32; 3]| camera.to_screen(p, size).unwrap().0;
        let polygon = [px([-0.5, -0.5, 0.0]), px([4.6, -0.5, 0.0]), px([-0.5, 4.6, 0.0])];
        let vp = camera.view(1.0).view_proj;
        let inside = points(crop_polygon("plot", &cloud, [0.0; 3], &vp, size, &polygon, false));
        assert!(!inside.is_empty() && inside.iter().all(|p| p[0] + p[1] < 4.01), "{inside:?}");
        assert_eq!(inside.len(), 2 * (5 + 4 + 3 + 2 + 1), "both heights of every point under the triangle");
        let outside = points(crop_polygon("plot", &cloud, [0.0; 3], &vp, size, &polygon, true));
        assert_eq!(inside.len() + outside.len(), 200);
        assert!(crop_polygon("plot", &cloud, [0.0; 3], &vp, size, &polygon[..2], false).is_err());
    }

    fn plot() -> PointCloud {
        match synthetic_plot().unwrap() {
            Outcome::Layer { cloud, .. } => cloud,
            _ => unreachable!(),
        }
    }

    fn apply(cloud: &mut PointCloud, outcome: Outcome) -> (Option<Vec<Tree>>, Option<Raster>) {
        match outcome {
            Outcome::Update { attrs, trees, dtm, .. } => {
                for (name, a) in attrs {
                    cloud.set_attr(name, a).unwrap();
                }
                (trees, dtm)
            }
            _ => panic!("expected an update"),
        }
    }

    #[test]
    fn pruning_removes_low_trees_and_renumbers_the_rest() {
        let mut cloud = plot();
        cloud.attrs.clear();
        assert!(prune_trees(1, &cloud, &[], &PruneParams::default()).is_err(), "pruning needs a segmentation");
        let outcome = ground_and_heights(1, &cloud, &GroundMethod::Csf(CsfParams::default()), 0.5).unwrap();
        apply(&mut cloud, outcome);
        let outcome = detect_stems(1, &cloud, &StemParams::default()).unwrap();
        let (trees, _) = apply(&mut cloud, outcome);
        let outcome = segment_trees(1, &cloud, &trees.unwrap(), &SegmentParams::default(), 100.0).unwrap();
        let (trees, _) = apply(&mut cloud, outcome);
        let trees = trees.unwrap();
        let mut heights: Vec<f64> = trees.iter().map(|t| t.height).collect();
        heights.sort_by(|a, b| a.total_cmp(b));
        let cut = heights[heights.len() / 2];
        let expect = trees.iter().filter(|t| t.height >= cut).count();
        let before = cloud.attr_f64("tree_id").unwrap();

        let params = PruneParams { min_height: cut, merge_radius: 0.0, ..Default::default() };
        let Outcome::Pruned { tree_id, trees: kept, note, .. } = prune_trees(1, &cloud, &trees, &params).unwrap() else { panic!("expected pruned trees") };
        assert!(expect < trees.len() && kept.len() == expect, "{} of {} kept, {expect} expected", kept.len(), trees.len());
        assert_eq!(kept.iter().map(|t| t.tree_id).collect::<Vec<_>>(), (1..=expect as i64).collect::<Vec<_>>());
        assert!(kept.windows(2).all(|w| w[0].dbh.is_nan() || w[1].dbh.is_nan() || w[0].dbh >= w[1].dbh), "largest diameter first");
        assert!(note.contains(&format!("to {expect}")), "{note}");
        // The points of a tree that went are let go; no others are.
        let gone: Vec<f64> = trees.iter().filter(|t| t.height < cut).map(|t| t.tree_id as f64).collect();
        for (i, old) in before.iter().enumerate() {
            let new = tree_id.get_f64(i);
            assert_eq!(new == 0.0, *old == 0.0 || gone.contains(old), "point {i}: {old} became {new}");
        }
        assert_eq!(kept.iter().map(|t| t.n_points).sum::<usize>(), (0..cloud.len()).filter(|&i| tree_id.get_f64(i) > 0.0).count());
    }

    #[test]
    fn the_plot_workflow_finds_the_trees() {
        let mut cloud = plot();
        let truth = cloud.attr_f64("tree_id").unwrap().iter().fold(0.0, |a: f64, b| a.max(*b)) as usize;
        // Start from what a scan gives: coordinates alone.
        cloud.attrs.clear();
        assert!(detect_stems(1, &cloud, &StemParams::default()).is_err(), "stems need heights");

        let outcome = ground_and_heights(1, &cloud, &GroundMethod::Csf(CsfParams::default()), 0.5).unwrap();
        let (_, dtm) = apply(&mut cloud, outcome);
        assert!(dtm.is_some());
        let h = cloud.attr_f64("height").unwrap();
        let top = h.iter().cloned().filter(|v| v.is_finite()).fold(0.0, f64::max);
        assert!(top > 10.0 && top < 30.0, "tallest point {top} m");

        let outcome = detect_stems(1, &cloud, &StemParams::default()).unwrap();
        let (trees, _) = apply(&mut cloud, outcome);
        let trees = trees.unwrap();
        // The detector's accuracy is tested in sylva-rs; here, that its result arrives.
        assert!(trees.len() + 2 >= truth && trees.len() <= 2 * truth, "{} stems for {truth} trees", trees.len());

        let outcome = segment_trees(1, &cloud, &trees, &SegmentParams::default(), 100.0).unwrap();
        let (trees, _) = apply(&mut cloud, outcome);
        let trees = trees.unwrap();
        assert!(trees.iter().filter(|t| t.height > 8.0).count() + 2 >= truth, "{trees:?}");
        assert!(cloud.attr("tree_id").is_some());
        assert_eq!(trees_csv(&trees, &Default::default()).lines().count(), trees.len() + 1);
        let crowns = [(trees[0].tree_id, [1.0, 2.0, 3.0, 4.0])].into_iter().collect();
        assert!(trees_csv(&trees, &crowns).lines().nth(1).unwrap().ends_with(",1.000,2.000,3.000,4.000") || trees_csv(&trees, &crowns).contains(",1.000,2.000,3.000,4.000"));
    }

    #[test]
    fn filters_make_smaller_layers() {
        let cloud = plot();
        for outcome in [
            voxel_downsample("p", &cloud, 0.2, false).unwrap(),
            random_subsample("p", &cloud, 1000, 0).unwrap(),
            crop_cylinder("p", &cloud, [15.0, 15.0], 5.0, (None, None)).unwrap(),
            filter_expression("p", &cloud, "classification == 2").unwrap(),
        ] {
            match outcome {
                Outcome::Layer { cloud: c, .. } => assert!(!c.is_empty() && c.len() < cloud.len()),
                _ => panic!("expected a layer"),
            }
        }
        assert!(filter_expression("p", &cloud, "no_such_attribute > 1").is_err());
        assert!(voxel_downsample("p", &cloud, 0.0, false).is_err());
    }
}
