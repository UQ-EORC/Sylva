// Sylva: LiDAR processing for forest ecology and remote sensing research.
// Copyright (C) 2026 Tim Devereux, The University of Queensland.
// Free software under the GNU General Public License v3.0 or later;
// see the LICENSE file. There is no warranty, to the extent permitted by law.
//! The analyses beyond the plot workflow: structure models, leaves and wood,
//! canopy profiles, registration between layers, change and scan quality.

use std::collections::BTreeMap;
use std::path::Path;

use rayon::prelude::*;
use sylva_rs::change::points::{c2c, m3c2, M3c2Params, Orientation};
use sylva_rs::qsm::plot::{self, ButtressView, PlotEntry, PlotModels, PlotParams, TableRow};
use sylva_rs::qsm::wood::GbsParams;
use sylva_rs::registration::{self, IcpParams};
use sylva_rs::trees::Tree;
use sylva_rs::{filters, Attr, Point, PointCloud, Transform};

use crate::ops::{OpResult, Outcome};

fn err(e: sylva_rs::Error) -> String {
    e.to_string()
}

fn heights(cloud: &PointCloud) -> Result<Vec<f64>, String> {
    cloud.attr_f64("height").ok_or_else(|| "this layer has no 'height' attribute: run Ground and heights first".to_string())
}

/// Tree label per point: the `tree_id` attribute, with "no tree" as -1; None without the attribute.
fn tree_labels(cloud: &PointCloud) -> Option<Vec<i64>> {
    let a = cloud.attr("tree_id")?;
    Some((0..cloud.len()).map(|i| {
        let v = a.get_f64(i);
        if v.is_finite() && v > 0.0 { v as i64 } else { -1 }
    }).collect())
}

fn is_ground(cloud: &PointCloud) -> Option<Vec<bool>> {
    cloud.attr("classification").map(|c| (0..cloud.len()).map(|i| c.get_f64(i) == 2.0).collect())
}

// ------------------------------------------------------------------- charts

/// A small chart of one or more curves, shown below the view and exported as CSV.
#[derive(Debug, Clone, PartialEq)]
pub struct Chart {
    pub title: String,
    pub x_label: String,
    pub y_label: String,
    /// Named curves of `[x, y]` points.
    pub series: Vec<(String, Vec<[f64; 2]>)>,
    /// Lines under the title: the numbers the curve sums up to.
    pub summary: Vec<String>,
    /// Separate marks rather than a curve.
    pub scatter: bool,
    /// Axes symmetric about zero, for offsets.
    pub centred: bool,
}

impl Chart {
    pub fn csv(&self) -> String {
        let mut out = format!("series,{},{}\n", self.x_label.replace(',', ";"), self.y_label.replace(',', ";"));
        for (name, points) in &self.series {
            for p in points {
                out.push_str(&format!("{name},{},{}\n", p[0], p[1]));
            }
        }
        out
    }
}

// --------------------------------------------------------------------- QSMs

/// The settings of the structure models.
#[derive(Debug, Clone)]
pub struct QsmSettings {
    /// The library's settings of a plot of models, with those of each model in them.
    pub plot: PlotParams,
    /// Segmented trees lower than this are skipped (m); 0 models them all.
    /// Stems found in low vegetation are given a clump of it for a crown,
    /// and a model of that is of no use.
    pub min_height: f64,
}

impl Default for QsmSettings {
    fn default() -> Self {
        QsmSettings { plot: PlotParams::default(), min_height: 4.0 }
    }
}

/// The structure models of a layer's trees.
#[derive(Debug, Clone)]
pub struct QsmSet {
    pub models: PlotModels,
    /// One row per modelled tree, as the exported table carries them.
    pub table: Vec<TableRow>,
    /// Wood volume of all the models (m³).
    pub volume: f64,
}

impl QsmSet {
    pub fn new(models: PlotModels) -> QsmSet {
        let mut set = QsmSet { models, table: Vec::new(), volume: 0.0 };
        let entries = set.entries();
        let (table, volume) = (plot::table(&entries), plot::total_volume(&entries));
        set.table = table;
        set.volume = volume;
        set
    }

    /// The models as the library's writers take them.
    pub fn entries(&self) -> Vec<PlotEntry<'_>> {
        let m = &self.models;
        m.models
            .iter()
            .map(|(id, rows)| PlotEntry {
                tree_id: *id,
                rows,
                points: m.points.iter().find(|(t, _)| t == id).map(|(_, n)| *n as i64),
                height: m.heights.iter().find(|(t, _)| t == id).map(|(_, h)| *h),
                buttress: m.buttresses.iter().find(|(t, _)| t == id).map(|(_, b)| ButtressView { vertices: &b.vertices, faces: &b.faces, volume: b.volume, top: b.top, top_z: b.top_z }),
            })
            .collect()
    }
}

/// A structure model for every segmented tree of the layer, or, where the
/// layer has no `tree_id`, one model of the whole cloud as a single tree.
pub fn build_qsms(layer: u64, cloud: &PointCloud, trees: &[Tree], s: &QsmSettings) -> OpResult {
    let h = cloud.attr_f64("height");
    if s.plot.buttress && h.is_none() {
        return Err("buttresses need heights above ground: run Ground and heights first".into());
    }
    let (mut labels, single) = match tree_labels(cloud) {
        Some(l) => (l, false),
        None => (vec![1i64; cloud.len()], true),
    };
    // A tree without a height (none was taken) is kept.
    let low: std::collections::HashSet<i64> = if single || s.min_height <= 0.0 { Default::default() } else { trees.iter().filter(|t| t.height < s.min_height).map(|t| t.tree_id).collect() };
    if !low.is_empty() {
        for l in &mut labels {
            if low.contains(l) {
                *l = -1;
            }
        }
    }
    let stems: Vec<(i64, [f64; 2], f64)> = if single { Vec::new() } else { trees.iter().map(|t| (t.tree_id, [t.x, t.y], t.dbh)).collect() };
    let models = plot::build_plot(&cloud.xyz, &labels, h.as_deref(), &stems, &s.plot).map_err(err)?;
    if models.models.is_empty() {
        let why = match models.skipped.first() {
            Some((id, why)) => format!("tree {id}: {why}"),
            None if !low.is_empty() => format!("all {} trees are lower than {} m", low.len(), s.min_height),
            None => "there are no trees with enough points".to_string(),
        };
        return Err(format!("no tree could be modelled ({why})"));
    }
    let set = QsmSet::new(models);
    let mut note = format!("{} structure models, {:.3} m³ of wood", set.models.models.len(), set.volume);
    if !low.is_empty() {
        note.push_str(&format!("; {} trees lower than {} m left out", low.len(), s.min_height));
    }
    if !set.models.skipped.is_empty() {
        let first: Vec<String> = set.models.skipped.iter().take(3).map(|(id, why)| format!("{id}: {why}")).collect();
        note.push_str(&format!("; {} trees skipped ({}{})", set.models.skipped.len(), first.join("; "), if set.models.skipped.len() > 3 { "; ..." } else { "" }));
    }
    Ok(Outcome::Qsm { layer, set: Box::new(set), note })
}

pub fn export_qsm_table(set: &QsmSet, path: &Path) -> OpResult {
    plot::write_table_csv(path, &set.entries()).map_err(err)?;
    Ok(Outcome::Note(format!("Wrote the table of {} structure models to {}", set.table.len(), path.display())))
}

pub fn export_qsm_cylinders(set: &QsmSet, dir: &Path) -> OpResult {
    plot::write_cylinders(dir, &set.entries(), "tree_").map_err(err)?;
    Ok(Outcome::Note(format!("Wrote {} cylinder tables to {}", set.table.len(), dir.display())))
}

pub fn export_qsm_meshes(set: &QsmSet, dir: &Path) -> OpResult {
    let written = plot::write_meshes(dir, &set.entries(), "ply", 12, false, "tree_").map_err(err)?;
    Ok(Outcome::Note(format!("Wrote {} meshes to {}", written.len(), dir.display())))
}

// ----------------------------------------------------------- leaves and wood

/// The settings of the leaf and wood separation.
#[derive(Debug, Clone)]
pub struct WoodSettings {
    /// Each tree is thinned to this spacing first (m); 0 uses every point.
    pub voxel_size: f64,
    /// Trees with fewer points are left unseparated.
    pub min_points: usize,
    /// Take the shell sizes and the direction limit from the height of each
    /// tree, as the authors of the method do, rather than from `gbs`.
    pub by_height: bool,
    /// The library's settings of the graph-based separation.
    pub gbs: GbsParams,
}

impl Default for WoodSettings {
    fn default() -> Self {
        WoodSettings { voxel_size: 0.02, min_points: 100, by_height: true, gbs: GbsParams::default() }
    }
}

/// Separate wood from leaves, tree by tree where the layer is segmented.
/// Writes `wood` (1 wood, 0 leaf or not part of a tree).
pub fn leaf_wood(layer: u64, cloud: &PointCloud, s: &WoodSettings) -> OpResult {
    let ground = is_ground(cloud);
    let mut groups: BTreeMap<i64, Vec<usize>> = BTreeMap::new();
    match tree_labels(cloud) {
        Some(labels) => {
            for (i, &l) in labels.iter().enumerate() {
                if l > 0 {
                    groups.entry(l).or_default().push(i);
                }
            }
        }
        None => {
            groups.insert(1, (0..cloud.len()).filter(|&i| ground.as_ref().is_none_or(|g| !g[i])).collect());
        }
    }
    groups.retain(|_, idx| idx.len() >= s.min_points);
    if groups.is_empty() {
        return Err("no tree with enough points to separate".into());
    }
    let parts: Vec<(&Vec<usize>, Vec<bool>)> = groups
        .par_iter()
        .map(|(_, idx)| {
            let points: Vec<Point> = idx.iter().map(|&i| cloud.xyz[i]).collect();
            let params = if s.by_height { sylva_rs::leaves::model::gbs_params_for(&points, None, None, s.gbs.clone()) } else { s.gbs.clone() };
            (idx, sylva_rs::leaves::classify_leaf_wood_gbs(&points, s.voxel_size, &params))
        })
        .collect();
    let mut wood = vec![0u8; cloud.len()];
    for (idx, mask) in parts {
        for (&i, &w) in idx.iter().zip(&mask) {
            wood[i] = w as u8;
        }
    }
    let n_wood = wood.iter().filter(|w| **w == 1).count();
    let n_tree: usize = groups.values().map(Vec::len).sum();
    let note = format!("Leaf and wood separation of {} tree(s): {:.1} % of {} tree points are wood", groups.len(), 100.0 * n_wood as f64 / n_tree.max(1) as f64, n_tree);
    Ok(Outcome::Update { layer, attrs: vec![("wood".into(), Attr::U8(wood))], colour_by: Some("wood".into()), trees: None, dtm: None, note })
}

/// The settings of the leaf angle distribution.
#[derive(Debug, Clone, PartialEq)]
pub struct AngleSettings {
    /// Neighbours the local surface at each leaf point is fitted to.
    pub k: usize,
    /// Bins of the distribution over 0 to 90 degrees.
    pub n_bins: usize,
    /// Where the layer has heights, only points above this take part (m).
    pub min_height: f64,
}

impl Default for AngleSettings {
    fn default() -> Self {
        AngleSettings { k: 12, n_bins: 18, min_height: 1.0 }
    }
}

/// The leaf inclination angle distribution of the layer's leaf points: those
/// with `wood == 0` where the layer has been separated, and above
/// `min_height` where it has heights.
pub fn leaf_angles(layer: u64, cloud: &PointCloud, s: &AngleSettings) -> OpResult {
    if s.n_bins == 0 || s.k < 3 {
        return Err("the leaf angles need at least one bin and three neighbours".into());
    }
    let wood = cloud.attr("wood");
    let h = cloud.attr("height");
    let ground = is_ground(cloud);
    let tree = tree_labels(cloud);
    let leaves: Vec<Point> = (0..cloud.len())
        .filter(|&i| wood.is_none_or(|w| w.get_f64(i) == 0.0) && h.is_none_or(|h| h.get_f64(i) > s.min_height) && ground.as_ref().is_none_or(|g| !g[i]) && (wood.is_none() || tree.as_ref().is_none_or(|t| t[i] > 0)))
        .map(|i| cloud.xyz[i])
        .collect();
    if leaves.len() < 100 {
        return Err("too few leaf points for an angle distribution".into());
    }
    let (inclination, _) = sylva_rs::leaves::inclinations(&leaves, s.k);
    let a = sylva_rs::leaves::angle_distribution(&inclination, None, s.n_bins);
    let width = 90.0 / a.bin_centres.len() as f64;
    let curve: Vec<[f64; 2]> = a.bin_centres.iter().zip(&a.density).map(|(c, d)| [c.to_degrees(), d / width]).collect();
    let summary = vec![
        format!("{} leaf points{}", leaves.len(), if wood.is_none() { format!(" (every point above {} m: separate leaves and wood first for leaves alone)", s.min_height) } else { String::new() }),
        format!("mean inclination {:.1}°, standard deviation {:.1}°", a.mean.to_degrees(), a.std.to_degrees()),
        format!("nearest de Wit type: {}; Campbell chi = {:.2}; beta (a, b) = ({:.2}, {:.2})", a.de_wit.unwrap_or("none"), a.chi, a.beta_a, a.beta_b),
    ];
    let note = format!("Leaf angles: mean {:.1}°, {}", a.mean.to_degrees(), a.de_wit.unwrap_or("no type"));
    Ok(Outcome::Chart { layer, chart: Chart { title: "Leaf inclination angle distribution".into(), x_label: "inclination from horizontal (°)".into(), y_label: "probability density (per °)".into(), series: vec![("leaf angles".into(), curve)], summary, scatter: false, centred: false }, note })
}

/// The settings of the leaves placed on the structure models.
#[derive(Debug, Clone)]
pub struct LeafSettings {
    /// The library's settings of the placement, with the leaf's size in them.
    pub add: sylva_rs::leaves::model::AddLeaves,
    /// Voxel size (m) of the leaf area grid.
    pub voxel_size: f64,
    /// Spacing (m) the leaf points are thinned to for the leaf area; 0 takes it from their own spacing.
    pub res: f64,
    /// Neighbours of the local surface the leaf area of a point is taken from.
    pub area_k: usize,
    /// Use the measured leaf angles rather than the de Wit distribution named below.
    pub measured_angles: bool,
    /// Neighbours of the local surface the measured angles are taken from.
    pub angle_k: usize,
    /// Bins of the leaf angle distribution over 0 to 90 degrees.
    pub n_bins: usize,
    /// The de Wit (1965) distribution used when the angles are not measured.
    pub de_wit: String,
}

impl Default for LeafSettings {
    fn default() -> Self {
        let add = sylva_rs::leaves::model::AddLeaves { shape: Default::default(), max_branch_distance: 0.5, jitter: 0.02, seed: 0 };
        LeafSettings { add, voxel_size: 0.25, res: 0.0, area_k: 12, measured_angles: true, angle_k: 12, n_bins: 18, de_wit: "spherical".into() }
    }
}

/// Leaves placed on the structure models: leaf area from the leaf points
/// (`wood == 0` on the trees), each leaf centred on one of them, turned to
/// the leaf angle distribution and away from the nearest branch.
pub fn add_leaves(layer: u64, cloud: &PointCloud, set: &QsmSet, s: &LeafSettings) -> OpResult {
    let wood = cloud.attr("wood").ok_or("this layer has no 'wood' attribute: separate leaves and wood first")?;
    let tree = tree_labels(cloud);
    let seeds: Vec<Point> = (0..cloud.len()).filter(|&i| wood.get_f64(i) == 0.0 && tree.as_ref().is_none_or(|t| t[i] > 0)).map(|i| cloud.xyz[i]).collect();
    if seeds.len() < 100 {
        return Err("too few leaf points to place leaves on".into());
    }
    if s.n_bins == 0 {
        return Err("the leaf angle distribution needs at least one bin".into());
    }
    let grid = sylva_rs::leaves::model::leaf_area_density(&seeds, s.voxel_size, s.res, s.area_k).map_err(err)?;
    let angles = if s.measured_angles {
        let (inclination, _) = sylva_rs::leaves::inclinations(&seeds, s.angle_k);
        sylva_rs::leaves::angle_distribution(&inclination, None, s.n_bins)
    } else {
        sylva_rs::leaves::model::de_wit(&s.de_wit, s.n_bins).ok_or_else(|| format!("unknown leaf angle distribution '{}'", s.de_wit))?
    };
    let cylinders: Vec<sylva_rs::qsm::Cylinder> = set.models.models.iter().flat_map(|(_, rows)| sylva_rs::leaves::model::qsm_from_rows(rows).cylinders).collect();
    let mesh = sylva_rs::leaves::model::add_leaves(sylva_rs::leaves::model::LeafArea::Grid(&grid), &seeds, &angles, &cylinders, &s.add).map_err(err)?;
    if mesh.n_leaves() == 0 {
        return Err("no leaf was placed".into());
    }
    let note = format!("{} leaves of {:.1} cm² placed on the models: {:.1} m² of one-sided leaf area", mesh.n_leaves(), mesh.leaf_area * 1e4, mesh.total_area());
    Ok(Outcome::Leaves { layer, mesh: Box::new(mesh), note })
}

pub fn export_leaves(mesh: &sylva_rs::leaves::LeafMesh, path: &Path) -> OpResult {
    sylva_rs::leaves::model::write_leaf_obj(path, &mesh.vertices, &mesh.faces).map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(Outcome::Note(format!("Wrote {} leaves to {}", mesh.n_leaves(), path.display())))
}

// ------------------------------------------------------------------- canopy

/// The settings of the plant area density profile.
#[derive(Debug, Clone, PartialEq)]
pub struct PadSettings {
    /// Edge of the voxels and thickness of the layers (m).
    pub voxel_size: f64,
    /// Top of the profile (m); the highest point when not given.
    pub max_height: Option<f64>,
    /// Clumping index the density is corrected by; 1 for none.
    pub clumping: f64,
    /// Only points higher than this take part (m); one voxel when not given.
    pub min_height: Option<f64>,
}

impl Default for PadSettings {
    fn default() -> Self {
        PadSettings { voxel_size: 0.5, max_height: None, clumping: 1.0, min_height: None }
    }
}

/// The settings of the canopy tools.
#[derive(Debug, Clone, PartialEq)]
pub struct CanopySettings {
    pub pad: PadSettings,
    /// A crown begins at the lowest half-metre layer, above the lowest quarter
    /// of the tree, that holds this share of the points of the fullest layer.
    pub crown_base_fraction: f64,
}

impl Default for CanopySettings {
    fn default() -> Self {
        CanopySettings { pad: PadSettings::default(), crown_base_fraction: 0.1 }
    }
}

/// Vertical plant area density profile by the voxel contact-frequency method.
pub fn pad_profile(layer: u64, cloud: &PointCloud, s: &PadSettings) -> OpResult {
    let h = heights(cloud)?;
    let voxel_size = s.voxel_size;
    let (bottoms, pad) = sylva_rs::canopy::pad_profile_voxel(&cloud.xyz, &h, voxel_size, s.max_height, s.clumping, s.min_height.unwrap_or(voxel_size)).map_err(err)?;
    let pai: f64 = pad.iter().filter(|v| v.is_finite()).sum::<f64>() * voxel_size;
    let top = bottoms.iter().zip(&pad).filter(|(_, p)| **p > 0.0).map(|(b, _)| b + voxel_size).fold(0.0, f64::max);
    let curve: Vec<[f64; 2]> = bottoms.iter().zip(&pad).map(|(b, p)| [*p, b + 0.5 * voxel_size]).collect();
    let summary = vec![format!("plant area index {pai:.2} m²/m²; canopy top {top:.1} m; layers of {voxel_size} m"), "Contact frequency with vertical beams and G = 0.5 (simplified Hosoi and Omasa 2006); occlusion is not corrected.".into()];
    let note = format!("Plant area density profile: PAI {pai:.2}, canopy top {top:.1} m");
    Ok(Outcome::Chart { layer, chart: Chart { title: "Plant area density profile".into(), x_label: "plant area density (m²/m³)".into(), y_label: "height above ground (m)".into(), series: vec![("PAD".into(), curve)], summary, scatter: false, centred: false }, note })
}

/// The settings of the understorey classification.
#[derive(Debug, Clone, PartialEq)]
pub struct UnderstoreySettings {
    /// The library's settings of the classification.
    pub params: sylva_rs::trees::understorey::UnderstoreyParams,
    /// Write the classes of the LAS format to `classification` as well: 3
    /// (low vegetation) for the understorey and 5 (high vegetation) for the
    /// trees; ground stays 2 and the rest 1.
    pub las_classes: bool,
}

impl Default for UnderstoreySettings {
    fn default() -> Self {
        UnderstoreySettings { params: Default::default(), las_classes: true }
    }
}

/// Classify the understorey: the low vegetation that is not part of a tree.
/// Writes `understorey` (1 or 0) and, with `las_classes`, `classification`.
/// Where the layer is segmented the trees are known by their labels; before
/// that, by the stems found.
pub fn understorey(layer: u64, cloud: &PointCloud, trees: &[Tree], s: &UnderstoreySettings) -> OpResult {
    let h = heights(cloud)?;
    let ground = is_ground(cloud);
    let labels = tree_labels(cloud);
    let under = sylva_rs::trees::understorey::classify_understorey(&cloud.xyz, &h, ground.as_deref(), labels.as_deref(), trees, &s.params).map_err(err)?;
    let n = under.iter().filter(|u| **u).count();
    if n == 0 {
        return Err(format!("no point is understorey: nothing off the ground and outside the trees lies between {} and {} m", s.params.min_height, s.params.max_height));
    }
    let off_ground = (0..cloud.len()).filter(|&i| !ground.as_ref().is_some_and(|g| g[i])).count();
    let top = (0..cloud.len()).filter(|&i| under[i]).map(|i| h[i]).fold(0.0, f64::max);
    let how = match (&labels, trees.is_empty()) {
        (Some(_), _) => "the trees known by their labels",
        (None, false) => "the trees known by their stems alone, so that their low branches count as understorey: segment the trees for a cleaner result",
        (None, true) => "no trees known, so that every low point off the ground counts: detect the stems or segment the trees for a cleaner result",
    };
    let mut attrs = vec![("understorey".to_string(), Attr::U8(under.iter().map(|u| *u as u8).collect()))];
    if s.las_classes {
        let class: Vec<u8> = (0..cloud.len())
            .map(|i| {
                if ground.as_ref().is_some_and(|g| g[i]) {
                    2
                } else if under[i] {
                    3
                } else if labels.as_ref().is_some_and(|l| l[i] > 0) {
                    5
                } else {
                    1
                }
            })
            .collect();
        attrs.push(("classification".to_string(), Attr::U8(class)));
    }
    let note = format!("Understorey: {n} points, {:.1} % of those off the ground, up to {top:.1} m; {how}", 100.0 * n as f64 / off_ground.max(1) as f64);
    Ok(Outcome::Update { layer, attrs, colour_by: Some("understorey".into()), trees: None, dtm: None, note })
}

/// Crown area, base height, depth and diameter of every segmented tree. The
/// crown base is the lowest half-metre layer, above the lowest quarter of the
/// tree, that holds `base_fraction` of the points of the fullest layer.
pub fn crown_metrics(layer: u64, cloud: &PointCloud, base_fraction: f64) -> OpResult {
    let h = heights(cloud)?;
    let labels = tree_labels(cloud).ok_or("this layer has no 'tree_id' attribute: segment the trees first")?;
    let crowns: Vec<(i64, [f64; 4])> = sylva_rs::trees::crown_metrics_all(&cloud.xyz, &h, &labels, base_fraction).into_iter().filter(|(id, _)| *id > 0).collect();
    if crowns.is_empty() {
        return Err("no tree has enough points for crown metrics".into());
    }
    let area: f64 = crowns.iter().map(|(_, m)| m[0]).sum();
    let note = format!("Crown metrics of {} trees: total crown area {area:.1} m²", crowns.len());
    Ok(Outcome::Crowns { layer, crowns, note })
}

// ------------------------------------------------------------- registration

fn thinned(cloud: &PointCloud, voxel: f64) -> PointCloud {
    if voxel > 0.0 {
        filters::voxel_downsample(&PointCloud::new(cloud.xyz.clone()), voxel, false)
    } else {
        PointCloud::new(cloud.xyz.clone())
    }
}

/// Fine registration of one layer onto another by ICP. The transform is
/// found on both clouds thinned to `voxel` and applied to every point.
pub fn icp_align(name: &str, source: &PointCloud, target: &PointCloud, params: &IcpParams, voxel: f64) -> OpResult {
    let result = registration::icp(&thinned(source, voxel), &thinned(target, voxel), None, params).map_err(err)?;
    let t = result.transform;
    let shift = t.translation_vec().norm();
    let angle = ((t.rotation().trace() - 1.0) * 0.5).clamp(-1.0, 1.0).acos().to_degrees();
    let note = format!("{name} aligned by ICP: RMSE {:.4} m over {} correspondences in {} iterations; moved {shift:.3} m, turned {angle:.3}°", result.rmse, result.n_correspondences, result.iterations);
    Ok(Outcome::Layer { name: format!("{name} (aligned)"), path: None, cloud: source.transformed(&t), note })
}

/// Several layers as one cloud with a `scan_id` attribute (1 for the first).
pub fn merge_layers(clouds: &[std::sync::Arc<PointCloud>]) -> OpResult {
    if clouds.len() < 2 {
        return Err("merging needs at least two visible layers".into());
    }
    // Attributes that not every layer has cannot be carried over.
    let common: Vec<&String> = clouds[0].attrs.keys().filter(|k| *k != "scan_id" && clouds.iter().all(|c| c.attrs.get(*k).map(Attr::dtype) == clouds[0].attrs.get(*k).map(Attr::dtype))).collect();
    let parts: Vec<PointCloud> = clouds
        .iter()
        .map(|c| {
            let mut p = PointCloud::new(c.xyz.clone());
            for k in &common {
                p.attrs.insert((*k).clone(), c.attrs[*k].clone());
            }
            p
        })
        .collect();
    let mut merged = registration::merge_scans(&parts, None).map_err(err)?;
    if let Some(ids) = merged.attr_f64("scan_id") {
        merged.set_attr("scan_id", Attr::I32(ids.iter().map(|v| *v as i32 + 1).collect())).map_err(err)?;
    }
    let note = format!("Merged {} layers into {} points", clouds.len(), merged.len());
    Ok(Outcome::Layer { name: "merged".into(), path: None, cloud: merged, note })
}

/// Move a layer by the 4x4 matrix in a text file (RiSCAN `.DAT`, the `.dat` of a coregistration).
pub fn apply_matrix(name: &str, cloud: &PointCloud, path: &Path) -> OpResult {
    let t = Transform::read_matrix_file(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let note = format!("{name} moved by the matrix in {}", path.display());
    Ok(Outcome::Layer { name: format!("{name} (transformed)"), path: None, cloud: cloud.transformed(&t), note })
}

// ------------------------------------------------------------------- change

/// Distance from every point of the layer to the nearest point of
/// `reference`; writes `c2c_distance` (NaN beyond `max_distance`).
pub fn cloud_distance(layer: u64, cloud: &PointCloud, reference: &PointCloud, reference_name: &str, max_distance: f64) -> OpResult {
    let d = c2c(&reference.xyz, &cloud.xyz, (max_distance > 0.0).then_some(max_distance)).map_err(err)?;
    let mut finite: Vec<f64> = d.iter().copied().filter(|v| v.is_finite()).collect();
    if finite.is_empty() {
        return Err(format!("no point lies within {max_distance} m of {reference_name}"));
    }
    finite.sort_unstable_by(f64::total_cmp);
    let q = |p: f64| finite[((finite.len() - 1) as f64 * p) as usize];
    let note = format!("Distance to {reference_name}: median {:.4} m, 95th percentile {:.4} m ({} of {} points within reach)", q(0.5), q(0.95), finite.len(), d.len());
    Ok(Outcome::Update { layer, attrs: vec![("c2c_distance".into(), Attr::F64(d))], colour_by: Some("c2c_distance".into()), trees: None, dtm: None, note })
}

/// The M3C2 settings the application starts with: scales for a forest plot, change measured along the vertical.
pub fn m3c2_start() -> M3c2Params {
    M3c2Params { normal_scale: 0.5, projection_scale: 0.25, max_depth: 1.0, registration_sigma: 0.0, min_points: 4, orientation: Orientation::Direction([0.0, 0.0, 1.0]) }
}

/// M3C2 (Lague et al. 2013) from the layer, as the reference epoch, to
/// `other`, at every point of the layer. Writes `m3c2_distance`, `m3c2_lod`
/// and `m3c2_significant`.
pub fn m3c2_change(layer: u64, cloud: &PointCloud, other: &PointCloud, other_name: &str, params: &M3c2Params) -> OpResult {
    let r = m3c2(&cloud.xyz, &other.xyz, &cloud.xyz, None, params).map_err(err)?;
    let measured = r.distance.iter().filter(|v| v.is_finite()).count();
    let significant = r.significant.iter().filter(|s| **s).count();
    if measured == 0 {
        return Err(format!("M3C2 found no overlap with {other_name}"));
    }
    let note = format!("M3C2 to {other_name}: {measured} of {} points measured, {significant} with significant change ({:.1} %)", cloud.len(), 100.0 * significant as f64 / measured as f64);
    Ok(Outcome::Update {
        layer,
        attrs: vec![("m3c2_distance".into(), Attr::F64(r.distance)), ("m3c2_lod".into(), Attr::F64(r.lod)), ("m3c2_significant".into(), Attr::U8(r.significant.iter().map(|s| *s as u8).collect()))],
        colour_by: Some("m3c2_distance".into()),
        trees: None,
        dtm: None,
        note,
    })
}

// ------------------------------------------------------------------ quality

/// The settings of the scan quality measure.
#[derive(Debug, Clone)]
pub struct QualitySettings {
    /// The slices and circles the noise is measured on.
    pub noise: sylva_rs::quality::NoiseParams,
    /// Times the offsets of the scans are refined.
    pub iterations: usize,
}

impl Default for QualitySettings {
    fn default() -> Self {
        QualitySettings { noise: Default::default(), iterations: 3 }
    }
}

/// Range noise and per-scan registration offsets from the stems. Writes
/// `stem_residual` (m, NaN off the stems) and charts the offset of every scan.
pub fn stem_quality(layer: u64, cloud: &PointCloud, trees: &[Tree], s: &QualitySettings) -> OpResult {
    if trees.is_empty() {
        return Err("no stems on this layer: run Detect stems first".into());
    }
    let h = heights(cloud)?;
    let scan_ids: Option<Vec<i64>> = cloud.attr("scan_id").map(|a| (0..cloud.len()).map(|i| a.get_f64(i) as i64).collect());
    let stems: Vec<[f64; 2]> = trees.iter().map(|t| [t.x, t.y]).collect();
    let r = sylva_rs::quality::stem_noise(&cloud.xyz, &h, scan_ids.as_deref(), &stems, &s.noise, s.iterations);
    if r.slices.is_empty() {
        return Err("no stem slice was clean enough to measure noise on".into());
    }
    let mut sigma: Vec<f64> = r.slices.iter().map(|s| s.sigma).filter(|v| v.is_finite()).collect();
    let mut first: Vec<f64> = r.slices.iter().map(|s| s.sigma_first).filter(|v| v.is_finite()).collect();
    let median = |v: &mut Vec<f64>| {
        v.sort_unstable_by(f64::total_cmp);
        v.get(v.len() / 2).copied().unwrap_or(f64::NAN)
    };
    let (sigma, first) = (median(&mut sigma), median(&mut first));
    let mut summary = vec![format!("{} stem slices on {} stems; radial spread {:.1} mm as the cloud stands, {:.1} mm with the scans' offsets removed", r.slices.len(), stems.len(), first * 1000.0, sigma * 1000.0)];
    let mut series = Vec::new();
    if scan_ids.is_some() {
        let worst = r.scans.iter().map(|s| s.tx.hypot(s.ty)).fold(0.0, f64::max);
        summary.push(format!("{} scans; largest horizontal offset {:.1} mm", r.scans.len(), worst * 1000.0));
        for s in &r.scans {
            summary.push(format!("scan {}: offset ({:+.1}, {:+.1}) mm, noise {:.1} mm, {} slices", s.scan, s.tx * 1000.0, s.ty * 1000.0, s.sigma_local * 1000.0, s.n_slices));
        }
        series.push(("offset of each scan".to_string(), r.scans.iter().map(|s| [s.tx * 1000.0, s.ty * 1000.0]).collect()));
    } else {
        summary.push("The layer has no 'scan_id' attribute, so the scans cannot be told apart: only the overall spread is measured.".into());
        series.push(("spread by height".to_string(), r.slices.iter().map(|s| [s.sigma * 1000.0, s.height]).collect()));
    }
    let chart = Chart {
        title: "Scan quality from the stems".into(),
        x_label: if scan_ids.is_some() { "offset along x (mm)".into() } else { "radial spread (mm)".into() },
        y_label: if scan_ids.is_some() { "offset along y (mm)".into() } else { "height above ground (m)".into() },
        series,
        summary,
        scatter: true,
        centred: scan_ids.is_some(),
    };
    let note = format!("Scan quality: radial spread {:.1} mm over {} stem slices", first * 1000.0, r.slices.len());
    Ok(Outcome::Quality { layer, residual: Attr::F64(r.residual), chart, note })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ops;

    /// The synthetic plot with heights, stems and tree labels, as the workflow leaves it.
    fn plot() -> (PointCloud, Vec<Tree>) {
        let Ok(Outcome::Layer { mut cloud, .. }) = ops::synthetic_plot() else { unreachable!() };
        let mut trees = Vec::new();
        for step in 0..3 {
            let outcome = match step {
                0 => ops::ground_and_heights(1, &cloud, &ops::GroundMethod::Csf(Default::default()), 0.5),
                1 => ops::detect_stems(1, &cloud, &Default::default()),
                _ => ops::segment_trees(1, &cloud, &trees, &Default::default(), 100.0),
            };
            let Ok(Outcome::Update { attrs, trees: t, .. }) = outcome else { panic!("step {step} failed") };
            for (name, a) in attrs {
                cloud.set_attr(name, a).unwrap();
            }
            if let Some(t) = t {
                trees = t;
            }
        }
        (cloud, trees)
    }

    fn attrs_of(outcome: OpResult) -> Vec<(String, Attr)> {
        match outcome {
            Ok(Outcome::Update { attrs, .. }) => attrs,
            Ok(_) => panic!("expected an update"),
            Err(e) => panic!("{e}"),
        }
    }

    #[test]
    fn the_understorey_is_what_no_tree_holds_low_down() {
        let (mut cloud, trees) = plot();
        // Shrubs between the trees: a cloud of points up to 1.5 m, in no tree.
        let n = cloud.len();
        let (lo, hi) = cloud.xyz.iter().fold(([f64::INFINITY; 2], [f64::NEG_INFINITY; 2]), |(lo, hi), p| ([lo[0].min(p[0]), lo[1].min(p[1])], [hi[0].max(p[0]), hi[1].max(p[1])]));
        let h = cloud.attr_f64("height").unwrap();
        let ground_z = |x: f64, y: f64| (0..n).filter(|&i| h[i].abs() < 0.05).min_by(|&a, &b| (cloud.xyz[a][0] - x).hypot(cloud.xyz[a][1] - y).total_cmp(&(cloud.xyz[b][0] - x).hypot(cloud.xyz[b][1] - y))).map_or(0.0, |i| cloud.xyz[i][2]);
        let centre = [0.5 * (lo[0] + hi[0]), 0.5 * (lo[1] + hi[1])];
        // Kept clear of every stem, so that none of them is a stem's own.
        let spot = (0..200).map(|k| [centre[0] + 0.07 * k as f64, centre[1] + 0.05 * k as f64]).find(|c| trees.iter().all(|t| (t.x - c[0]).hypot(t.y - c[1]) > 2.0)).expect("a gap between the trees");
        let z0 = ground_z(spot[0], spot[1]);
        let shrub: Vec<[f64; 3]> = (0..600).map(|k| [spot[0] + 0.5 * ((k as f64 * 0.618).fract() - 0.5), spot[1] + 0.5 * ((k as f64 * 0.382).fract() - 0.5), z0 + 0.3 + 1.2 * (k as f64 / 600.0)]).collect();
        let mut grown = PointCloud::new(cloud.xyz.iter().copied().chain(shrub.iter().copied()).collect());
        for (name, a) in &cloud.attrs {
            let v: Vec<f64> = (0..n).map(|i| a.get_f64(i)).collect();
            let extra = |k: usize| match name.as_str() {
                "height" => shrub[k][2] - z0,
                "classification" => 1.0,
                _ => 0.0,
            };
            let all: Vec<f64> = v.into_iter().chain((0..shrub.len()).map(extra)).collect();
            grown.set_attr(name, if name == "height" { Attr::F64(all) } else { Attr::I32(all.iter().map(|v| *v as i32).collect()) }).unwrap();
        }
        cloud = grown;
        let attrs = attrs_of(understorey(1, &cloud, &trees, &Default::default()));
        let under = &attrs.iter().find(|(name, _)| name == "understorey").expect("the understorey attribute").1;
        let class = &attrs.iter().find(|(name, _)| name == "classification").expect("the LAS classes").1;
        assert!((n..cloud.len()).all(|i| under.get_f64(i) == 1.0 && class.get_f64(i) == 3.0), "every point of the shrub is understorey");
        let tree_id = cloud.attr_f64("tree_id").unwrap();
        let ground = cloud.attr_f64("classification").unwrap();
        for i in 0..n {
            if ground[i] == 2.0 {
                assert!(under.get_f64(i) == 0.0 && class.get_f64(i) == 2.0, "ground stays ground");
            } else if tree_id[i] > 0.0 {
                assert!(under.get_f64(i) == 0.0 && class.get_f64(i) == 5.0, "the points of a tree are not understorey");
            }
        }
        // Without the LAS classes only the one attribute is written; with a ceiling under the shrub's top, less of it.
        let plain = attrs_of(understorey(1, &cloud, &trees, &UnderstoreySettings { las_classes: false, ..Default::default() }));
        assert_eq!(plain.iter().map(|(name, _)| name.as_str()).collect::<Vec<_>>(), ["understorey"]);
        let low = UnderstoreySettings { params: sylva_rs::trees::understorey::UnderstoreyParams { max_height: 1.0, ..Default::default() }, ..Default::default() };
        let fewer = attrs_of(understorey(1, &cloud, &trees, &low));
        let count = |a: &Attr| (n..cloud.len()).filter(|&i| a.get_f64(i) == 1.0).count();
        assert!(count(&fewer[0].1) > 0 && count(&fewer[0].1) < shrub.len());
        // Before the trees are segmented the stems stand in for them.
        let mut bare = cloud.clone();
        bare.attrs.remove("tree_id");
        let by_stems = attrs_of(understorey(1, &bare, &trees, &Default::default()));
        assert!((n..cloud.len()).all(|i| by_stems[0].1.get_f64(i) == 1.0));
        bare.attrs.remove("height");
        assert!(understorey(1, &bare, &trees, &Default::default()).is_err(), "heights are needed");
    }

    #[test]
    fn low_trees_get_no_model() {
        let (cloud, trees) = plot();
        let models = |s: &QsmSettings| match build_qsms(1, &cloud, &trees, s) {
            Ok(Outcome::Qsm { set, note, .. }) => (set.models.models.iter().map(|m| m.0).collect::<Vec<_>>(), note),
            _ => panic!("no models"),
        };
        let (all, _) = models(&QsmSettings { min_height: 0.0, ..Default::default() });
        let mut heights: Vec<f64> = trees.iter().filter(|t| all.contains(&t.tree_id)).map(|t| t.height).collect();
        heights.sort_by(|a, b| a.total_cmp(b));
        let cut = heights[heights.len() / 2];
        let (kept, note) = models(&QsmSettings { min_height: cut, ..Default::default() });
        assert!(!kept.is_empty() && kept.len() < all.len(), "{} of {}", kept.len(), all.len());
        assert!(kept.iter().all(|id| trees.iter().any(|t| t.tree_id == *id && t.height >= cut)));
        assert!(note.contains("left out"), "{note}");
        let Err(e) = build_qsms(1, &cloud, &trees, &QsmSettings { min_height: 1000.0, ..Default::default() }) else { panic!("models of nothing") };
        assert!(e.contains("lower than"), "{e}");
    }

    #[test]
    fn the_analyses_run_on_a_segmented_plot() {
        let (mut cloud, trees) = plot();

        let Ok(Outcome::Qsm { set, .. }) = build_qsms(1, &cloud, &trees, &QsmSettings::default()) else { panic!("no models") };
        assert!(set.models.models.len() >= 10, "{} models", set.models.models.len());
        assert!(set.volume > 1.0 && set.volume < 200.0, "{} m3", set.volume);
        assert_eq!(set.table.len(), set.models.models.len());
        let dir = std::env::temp_dir().join(format!("sylva_gui_qsm_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        export_qsm_table(&set, &dir.join("table.csv")).unwrap();
        export_qsm_cylinders(&set, &dir.join("cylinders")).unwrap();
        export_qsm_meshes(&set, &dir.join("meshes")).unwrap();
        assert_eq!(std::fs::read_dir(dir.join("cylinders")).unwrap().count(), set.table.len());
        std::fs::remove_dir_all(&dir).unwrap();

        let wood = attrs_of(leaf_wood(1, &cloud, &Default::default()));
        assert_eq!(wood[0].0, "wood");
        let share = wood[0].1.to_f64().iter().sum::<f64>() / cloud.len() as f64;
        assert!(share > 0.01 && share < 0.9, "wood share {share}");
        cloud.set_attr("wood", wood[0].1.clone()).unwrap();

        let Ok(Outcome::Leaves { mesh, .. }) = add_leaves(1, &cloud, &set, &LeafSettings::default()) else { panic!("no leaves") };
        assert!(mesh.n_leaves() > 100 && mesh.total_area() > 1.0, "{} leaves", mesh.n_leaves());
        assert_eq!(mesh.faces.iter().flatten().max().map(|m| (*m as usize) < mesh.vertices.len()), Some(true));

        let Ok(Outcome::Chart { chart, .. }) = leaf_angles(1, &cloud, &Default::default()) else { panic!("no leaf angles") };
        let area: f64 = chart.series[0].1.iter().map(|p| p[1] * 5.0).sum();
        assert!((area - 1.0).abs() < 1e-6, "the density integrates to {area}");

        let Ok(Outcome::Chart { chart, .. }) = pad_profile(1, &cloud, &Default::default()) else { panic!("no profile") };
        assert!(chart.series[0].1.iter().any(|p| p[0] > 0.0));
        assert!(chart.csv().lines().count() > 10);

        let Ok(Outcome::Crowns { crowns, .. }) = crown_metrics(1, &cloud, 0.1) else { panic!("no crowns") };
        assert!(crowns.len() >= 10 && crowns.iter().all(|(_, m)| m[0] > 0.0));

        let Ok(Outcome::Quality { residual, chart, .. }) = stem_quality(1, &cloud, &trees, &Default::default()) else { panic!("no quality") };
        assert_eq!(residual.len(), cloud.len());
        assert!(!chart.summary.is_empty());
    }

    #[test]
    fn a_shifted_copy_is_aligned_and_its_change_measured() {
        let (cloud, _) = plot();
        let thin = filters::voxel_downsample(&PointCloud::new(cloud.xyz.clone()), 0.1, false);
        let moved = thin.transformed(&Transform::translation(0.05, -0.03, 0.02));

        let Ok(Outcome::Layer { cloud: aligned, .. }) = icp_align("moved", &moved, &thin, &IcpParams::default(), 0.0) else { panic!("icp failed") };
        let worst = aligned.xyz.iter().zip(&thin.xyz).map(|(a, b)| ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt()).fold(0.0, f64::max);
        assert!(worst < 0.01, "{worst} m left after alignment");

        let d = attrs_of(cloud_distance(1, &moved, &thin, "thin", 1.0));
        let d = d[0].1.to_f64();
        assert!(d.iter().all(|v| *v <= 0.0617 + 1e-9), "no point moved further than the shift");
        assert!(cloud_distance(1, &moved, &thin, "thin", -1.0).is_ok(), "a limit of zero or less means none");

        let lifted = thin.transformed(&Transform::translation(0.0, 0.0, 0.2));
        let m = attrs_of(m3c2_change(1, &thin, &lifted, "lifted", &m3c2_start()));
        assert_eq!(m.iter().map(|(n, _)| n.as_str()).collect::<Vec<_>>(), ["m3c2_distance", "m3c2_lod", "m3c2_significant"]);
        let mut dist: Vec<f64> = m[0].1.to_f64().into_iter().filter(|v| v.is_finite()).collect();
        dist.sort_unstable_by(f64::total_cmp);
        assert!((dist[dist.len() / 2] - 0.2).abs() < 0.05, "median change {}", dist[dist.len() / 2]);

        let Ok(Outcome::Layer { cloud: merged, .. }) = merge_layers(&[std::sync::Arc::new(thin.clone()), std::sync::Arc::new(moved)]) else { panic!("merge failed") };
        assert_eq!(merged.len(), 2 * thin.len());
        let ids = merged.attr_f64("scan_id").unwrap();
        assert_eq!((ids[0], ids[ids.len() - 1]), (1.0, 2.0));
        assert!(merge_layers(&[std::sync::Arc::new(thin)]).is_err());
    }
}
