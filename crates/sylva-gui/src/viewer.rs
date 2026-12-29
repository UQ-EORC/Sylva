// Sylva: LiDAR processing for forest ecology and remote sensing research.
// Copyright (C) 2026 Tim Devereux, The University of Queensland.
// Free software under the GNU General Public License v3.0 or later;
// see the LICENSE file. There is no warranty, to the extent permitted by law.
//! The scene: layers, camera and display settings, and drawing them.
//!
//! Nothing here knows about the interface, so the same scene is drawn in the
//! window and, with no window, to an image file.

use std::path::PathBuf;
use std::sync::Arc;

use rayon::prelude::*;
use sylva_rs::PointCloud;

use crate::camera::{project, Camera, Vec3};
use crate::layer::{Layer, Product};
use crate::ops::Outcome;
use crate::render::{GpuLines, LineVertex, Renderer, Scene};

/// How the scene is drawn.
#[derive(Debug, Clone, PartialEq)]
pub struct Settings {
    /// Point diameter (pixels).
    pub point_size: f32,
    /// Eye-dome lighting.
    pub edl: bool,
    pub edl_strength: f32,
    pub background: [u8; 3],
    /// Most points of one layer put on the GPU; a larger cloud is thinned at random for display only.
    pub budget: usize,
    pub show_bounds: bool,
    pub show_stems: bool,
    /// Draw the structure models.
    pub show_qsm: bool,
    /// Colour each structure model by its tree rather than by branch order.
    pub qsm_by_tree: bool,
}

impl Default for Settings {
    fn default() -> Self {
        Settings { point_size: 2.0, edl: true, edl_strength: 1.0, background: [24, 26, 30], budget: 20_000_000, show_bounds: true, show_stems: true, show_qsm: true, qsm_by_tree: false }
    }
}

/// A point chosen in the view.
#[derive(Debug, Clone, PartialEq)]
pub struct Pick {
    pub layer: u64,
    /// Index of the point in its cloud.
    pub index: usize,
    /// Coordinates in the cloud's frame.
    pub point: [f64; 3],
}

/// What a click in the view lands on.
#[derive(Debug, Clone, PartialEq)]
pub enum Target {
    Point(Pick),
    /// A tree, by its stem or by its structure model.
    Tree { layer: u64, tree_id: i64, product: Product },
    /// Something a layer holds that is drawn over its points.
    Product { layer: u64, product: Product },
    /// A pair of scan positions of a coregistration, by its place among the pairs.
    Link { layer: u64, link: usize },
}

pub struct Viewer {
    pub renderer: Option<Renderer>,
    pub layers: Vec<Layer>,
    pub camera: Camera,
    pub settings: Settings,
    /// Scene origin in the clouds' frame; the GPU holds offsets from it.
    pub origin: Option<[f64; 3]>,
    /// The layers of polygons.
    pub shapes: Vec<crate::shapes::ShapeLayer>,
    /// The section through the scene: only what lies in it is drawn and picked.
    pub section: Option<crate::shapes::Section>,
    next_id: u64,
    bounds_lines: Option<GpuLines>,
    bounds_stale: bool,
}

fn gone(note: &str) -> String {
    format!("{note} (the layer was removed meanwhile; result discarded)")
}

const STEM_COLOUR: [u8; 4] = [255, 214, 64, 255];
const SELECTED_COLOUR: [u8; 4] = [255, 64, 200, 255];
const BOUNDS_COLOUR: [u8; 4] = [120, 124, 132, 255];

impl Viewer {
    pub fn new(renderer: Option<Renderer>) -> Viewer {
        Viewer { renderer, layers: Vec::new(), camera: Camera::default(), settings: Settings::default(), origin: None, shapes: Vec::new(), section: None, next_id: 1, bounds_lines: None, bounds_stale: true }
    }

    /// Scene coordinates of a point in the clouds' frame.
    pub fn local(&self, p: [f64; 3]) -> Vec3 {
        let o = self.origin.unwrap_or([0.0; 3]);
        [(p[0] - o[0]) as f32, (p[1] - o[1]) as f32, (p[2] - o[2]) as f32]
    }

    pub fn layer(&self, id: u64) -> Option<&Layer> {
        self.layers.iter().find(|l| l.id == id)
    }

    pub fn layer_mut(&mut self, id: u64) -> Option<&mut Layer> {
        self.layers.iter_mut().find(|l| l.id == id)
    }

    /// Add a cloud as a layer and return its id. The first layer sets the
    /// scene origin and frames the camera.
    pub fn add_layer(&mut self, name: String, path: Option<PathBuf>, cloud: PointCloud) -> u64 {
        let id = self.next_id;
        self.next_id += 1;
        let layer = Layer::new(id, name, path, Arc::new(cloud), self.settings.budget);
        let first = self.layers.iter().all(|l| l.bounds.is_none());
        if first {
            if let Some((lo, hi)) = layer.bounds {
                // Whole metres, so that offsets from it are exact in single precision for longer.
                self.origin = Some([((lo[0] + hi[0]) * 0.5).round(), ((lo[1] + hi[1]) * 0.5).round(), lo[2].floor()]);
                for l in &mut self.layers {
                    l.gpu = None;
                }
            }
        }
        self.layers.push(layer);
        self.bounds_stale = true;
        if first {
            self.fit();
        }
        id
    }

    pub fn remove_layer(&mut self, id: u64) {
        self.layers.retain(|l| l.id != id);
        self.bounds_stale = true;
    }

    /// Add an empty layer of polygons and return its id.
    pub fn add_shapes(&mut self, name: String) -> u64 {
        let id = self.next_id;
        self.next_id += 1;
        self.shapes.push(crate::shapes::ShapeLayer::new(id, name));
        id
    }

    pub fn shape_layer(&self, id: u64) -> Option<&crate::shapes::ShapeLayer> {
        self.shapes.iter().find(|s| s.id == id)
    }

    pub fn shape_layer_mut(&mut self, id: u64) -> Option<&mut crate::shapes::ShapeLayer> {
        self.shapes.iter_mut().find(|s| s.id == id)
    }

    /// The section as the renderer takes it: in the scene's own coordinates.
    pub fn clip(&self) -> Option<crate::render::Clip> {
        let s = self.section.filter(|s| s.thickness > 0.0 && s.length() > 0.0)?;
        let (c, t, n) = (s.centre(), s.along(), s.across());
        let centre = self.local([c[0], c[1], self.origin.map_or(0.0, |o| o[2])]);
        Some(crate::render::Clip { centre, across: [n[0] as f32, n[1] as f32, 0.0], half_thickness: 0.5 * s.thickness as f32, along: [t[0] as f32, t[1] as f32, 0.0], half_length: 0.5 * s.length() as f32 })
    }

    /// Apply the result of a processing step; the id of the layer it concerns and a line for the log.
    pub fn apply(&mut self, outcome: Outcome) -> (Option<u64>, String) {
        match outcome {
            Outcome::Layer { name, path, cloud, note } => (Some(self.add_layer(name, path, cloud)), note),
            Outcome::Update { layer, attrs, colour_by, trees, dtm, mut note } => {
                let Some(l) = self.layer_mut(layer) else { return (None, gone(&note)) };
                let labelled = attrs.iter().any(|(name, _)| name == "tree_id");
                if !attrs.is_empty() {
                    l.unsaved = true;
                    // In place: the step that computed these has let go of the cloud, so nothing is copied.
                    let cloud = Arc::make_mut(&mut l.cloud);
                    for (name, attr) in attrs {
                        if let Err(e) = cloud.set_attr(name, attr) {
                            return (Some(layer), format!("could not store the result: {e}"));
                        }
                    }
                    l.check_source();
                    l.colours_stale = true;
                    l.values_changed();
                }
                if let Some(name) = colour_by {
                    l.set_source(crate::layer::Source::Attr(name));
                }
                if let Some(trees) = trees {
                    // The stems were found or numbered anew: the edits by hand no longer fit them,
                    // nor does what was computed for the trees as they were.
                    l.forget_stem_edits();
                    let mut cleared = l.clear_tree_results();
                    if !l.reviewed.is_empty() {
                        l.reviewed.clear();
                        cleared.push("review marks");
                    }
                    if !cleared.is_empty() {
                        note.push_str(&format!(". Cleared, as they belonged to the trees before: {}", cleared.join(", ")));
                    }
                    if labelled {
                        l.labels_by_hand = false;
                        l.labels_outdated = false;
                    } else {
                        l.stems_by_hand = false;
                        l.labels_outdated = l.cloud.attr("tree_id").is_some();
                        if l.labels_outdated {
                            note.push_str(". The labels of the points (tree_id) still name the trees before: segment the trees again before the steps that work tree by tree");
                        }
                    }
                    l.trees = trees;
                    l.mark(Product::Stems);
                    l.selected_tree = None;
                    l.overlay_stale = true;
                }
                if let Some(dtm) = dtm {
                    l.forget_removed(Product::Terrain);
                    l.dtm = Some(dtm);
                    l.mark(Product::Terrain);
                    l.overlay_stale = true;
                }
                (Some(layer), note)
            }
            Outcome::Pruned { layer, tree_id, trees, note } => {
                // Pruning keeps the labels of the trees it keeps, so work by hand is still in them.
                let by_hand = self.layer(layer).is_some_and(|l| l.labels_by_hand);
                let (id, stored) = self.apply(Outcome::Update { layer, attrs: vec![("tree_id".into(), tree_id)], colour_by: Some("tree_id".into()), trees: Some(trees), dtm: None, note });
                if let Some(l) = id.and_then(|id| self.layer_mut(id)) {
                    l.labels_by_hand = by_hand;
                }
                (id, stored)
            }
            Outcome::Qsm { layer, set, note } => {
                let Some(l) = self.layer_mut(layer) else { return (None, gone(&note)) };
                l.forget_removed(Product::Models);
                l.qsm = Some(set);
                l.qsm_stale = true;
                l.mark(Product::Models);
                (Some(layer), note)
            }
            Outcome::Chart { layer, chart, note } => {
                let Some(l) = self.layer_mut(layer) else { return (None, gone(&note)) };
                l.set_chart(chart);
                (Some(layer), note)
            }
            Outcome::Crowns { layer, crowns, note } => {
                let Some(l) = self.layer_mut(layer) else { return (None, gone(&note)) };
                l.crowns = crowns.into_iter().collect();
                // They are columns of the tree table.
                l.mark(Product::Stems);
                (Some(layer), note)
            }
            Outcome::Quality { layer, residual, chart, note } => {
                let (id, stored) = self.apply(Outcome::Update { layer, attrs: vec![("stem_residual".into(), residual)], colour_by: None, trees: None, dtm: None, note });
                if let Some(l) = id.and_then(|id| self.layer_mut(id)) {
                    l.set_chart(chart);
                }
                (id, stored)
            }
            Outcome::Survey { survey, merged, note } => {
                let id = self.add_layer(format!("{} (coregistered)", survey.label), None, merged);
                let l = self.layer_mut(id).expect("the layer was just added");
                // A coregistration takes long to make again.
                l.unsaved = true;
                if l.cloud.attr("scan_id").is_some() {
                    l.set_source(crate::layer::Source::Attr("scan_id".into()));
                }
                l.survey = Some(survey);
                l.mark(Product::Survey);
                l.overlay_stale = true;
                (Some(id), note)
            }
            Outcome::Pulses { name, shots, note } => {
                let id = self.add_layer(name, None, shots.to_pointcloud());
                let l = self.layer_mut(id).expect("the layer was just added");
                l.scanners = crate::scanners::from_shots(&shots);
                l.shots = Some(Arc::new(*shots));
                (Some(id), note)
            }
            Outcome::Picture { layer, picture, note } => {
                let Some(l) = self.layer_mut(layer) else { return (None, gone(&note)) };
                l.pictures.retain(|p| p.title != picture.title);
                l.pictures.push(picture);
                l.mark(Product::Picture(0));
                (Some(layer), note)
            }
            Outcome::Voxels { source, name, cloud, grid, chart, note } => {
                if let Some(l) = self.layer_mut(source) {
                    l.set_chart(chart.clone());
                }
                let id = self.add_layer(name, None, cloud);
                let l = self.layer_mut(id).expect("the layer was just added");
                l.voxels = Some(grid);
                // Traced from the pulses, which takes long to do again.
                l.unsaved = true;
                l.set_chart(chart);
                l.set_source(crate::layer::Source::Attr("pad_fpl".into()));
                (Some(id), note)
            }
            Outcome::Leaves { layer, mesh, note } => {
                let Some(l) = self.layer_mut(layer) else { return (None, gone(&note)) };
                l.forget_removed(Product::Leaves);
                l.leaves = Some(Arc::new(*mesh));
                l.leaves_stale = true;
                l.mark(Product::Leaves);
                (Some(layer), note)
            }
            Outcome::Epochs { layer, change, note } => {
                let Some(l) = self.layer_mut(layer) else { return (None, gone(&note)) };
                l.forget_removed(Product::Change);
                l.epochs = Some(change);
                l.mark(Product::Change);
                (Some(layer), note)
            }
            Outcome::Many(outcomes) => {
                let mut last = (None, String::new());
                for outcome in outcomes {
                    let (id, note) = self.apply(outcome);
                    last = (id.or(last.0), if note.is_empty() { last.1 } else { note });
                }
                last
            }
            Outcome::Project(opened) => {
                let crate::project::Opened { project, path: _, note } = *opened;
                (self.restore(project), note)
            }
            Outcome::ProjectSaved { path: _, layers, note } => {
                for (id, written) in layers {
                    // A layer changed while the project was being written holds work that is not in it.
                    let Some(l) = self.layer_mut(id) else { continue };
                    if Arc::ptr_eq(&l.cloud, &written) {
                        l.unsaved = false;
                    }
                    l.end_save();
                }
                (None, note)
            }
            Outcome::Note(note) => (None, note),
            // Taken up by the coregistration workspace, if it is still open.
            Outcome::Align(done) => (None, done.note),
            Outcome::Scanners { layer, scanners, mut note } => {
                let Some(l) = self.layer_mut(layer) else { return (None, gone(&note)) };
                // A position far from every point is likely in other coordinates than the cloud.
                if let Some((lo, hi)) = l.bounds {
                    let far = scanners.iter().filter(|s| (0..2).any(|k| s.at[k] < lo[k] - 100.0 || s.at[k] > hi[k] + 100.0)).count();
                    if far > 0 {
                        note.push_str(&format!(". {far} of them lie more than 100 m outside the points: check that both are in the same coordinates"));
                    }
                }
                l.forget_removed(Product::Scanners);
                l.scanners = scanners;
                l.set_shown(Product::Scanners, true);
                l.overlay_stale = true;
                (Some(layer), note)
            }
            Outcome::Exported { layer, product, mark, note } => {
                if let Some(l) = self.layer_mut(layer) {
                    l.written(product, mark);
                }
                (None, note)
            }
            Outcome::Saved { layer, path, cloud, note } => {
                if let Some(l) = self.layer_mut(layer) {
                    // Points changed while they were being written hold work that is not in the file.
                    if Arc::ptr_eq(&l.cloud, &cloud) {
                        l.unsaved = false;
                    }
                    l.path = Some(path);
                }
                (None, note)
            }
        }
    }

    /// Put a project in the place of the scene: its layers with what they
    /// held, its camera and its origin. The id of the layer that was selected.
    pub fn restore(&mut self, project: crate::project::Project) -> Option<u64> {
        self.layers.clear();
        self.shapes.clear();
        self.origin = None;
        let mut ids = Vec::new();
        for state in project.layers {
            // The points go to the layer as they are: nothing is copied unless something else still holds them.
            let cloud = Arc::try_unwrap(state.cloud.clone()).unwrap_or_else(|shared| (*shared).clone());
            let id = self.add_layer(state.name.clone(), state.path.clone(), cloud);
            state.restore(self.layer_mut(id).expect("the layer was just added"));
            ids.push(id);
        }
        // The camera's pivot is an offset from the origin it was saved with.
        if project.origin.is_some() {
            self.origin = project.origin;
        }
        self.camera = project.camera;
        for l in &mut self.layers {
            l.gpu = None;
        }
        for shape in project.shapes {
            let id = self.add_shapes(shape.name.clone());
            *self.shape_layer_mut(id).expect("the layer was just added") = crate::shapes::ShapeLayer { id, ..shape };
        }
        self.section = project.section;
        self.bounds_stale = true;
        project.selected.and_then(|k| ids.get(k).copied()).or(ids.last().copied())
    }

    /// Most leaves drawn; more are thinned evenly for display.
    const MAX_LEAVES_DRAWN: usize = 1_500_000;

    /// The leaves of a layer as shaded triangles, in lists small enough for one buffer each.
    fn leaf_triangles(&self, layer: &Layer) -> Vec<Vec<LineVertex>> {
        let Some(mesh) = &layer.leaves else { return Vec::new() };
        let n = mesh.n_leaves().max(1);
        let per_leaf = mesh.faces.len() / n;
        let step = n.div_ceil(Self::MAX_LEAVES_DRAWN);
        let light = crate::camera::normalize([0.35, 0.25, 0.9]);
        let leaves: Vec<usize> = (0..n).step_by(step).collect();
        leaves
            .par_chunks(200_000)
            .map(|chunk| {
                let mut out = Vec::with_capacity(chunk.len() * per_leaf * 3);
                for &leaf in chunk {
                    // A little variation from leaf to leaf, so that a crown is not one flat green.
                    let tint = 0.85 + 0.3 * ((leaf as f32 * 0.618_034).fract());
                    let up = mesh.normals.get(leaf).map_or(1.0, |nrm| (nrm[0] as f32 * light[0] + nrm[1] as f32 * light[1] + nrm[2] as f32 * light[2]).abs());
                    let shade = (0.5 + 0.5 * up) * tint;
                    let color = [(52.0 * shade).min(255.0) as u8, (150.0 * shade).min(255.0) as u8, (62.0 * shade).min(255.0) as u8, 255];
                    for f in &mesh.faces[leaf * per_leaf..(leaf + 1) * per_leaf] {
                        out.extend(f.iter().map(|&v| LineVertex { pos: self.local(mesh.vertices[v as usize]), color }));
                    }
                }
                out
            })
            .collect()
    }

    /// The terrain model as a net of lines along its rows and columns, thinned
    /// to some 150 each way.
    fn terrain_lines(&self, layer: &Layer) -> Vec<LineVertex> {
        let Some(dtm) = &layer.dtm else { return Vec::new() };
        const COLOUR: [u8; 4] = [176, 142, 96, 255];
        let step = (dtm.nrows.max(dtm.ncols)).div_ceil(150).max(1);
        let at = |row: usize, col: usize| {
            let z = dtm.get(row, col);
            z.is_finite().then(|| LineVertex { pos: self.local([dtm.xmin + (col as f64 + 0.5) * dtm.resolution, dtm.ymin + (row as f64 + 0.5) * dtm.resolution, z]), color: COLOUR })
        };
        let mut out = Vec::new();
        let mut join = |a: Option<LineVertex>, b: Option<LineVertex>| {
            if let (Some(a), Some(b)) = (a, b) {
                out.push(a);
                out.push(b);
            }
        };
        let last = |n: usize, k: usize| (k + step).min(n - 1);
        for row in (0..dtm.nrows).step_by(step) {
            for col in (0..dtm.ncols.saturating_sub(1)).step_by(step) {
                join(at(row, col), at(row, last(dtm.ncols, col)));
            }
        }
        for col in (0..dtm.ncols).step_by(step) {
            for row in (0..dtm.nrows.saturating_sub(1)).step_by(step) {
                join(at(row, col), at(last(dtm.nrows, row), col));
            }
        }
        out
    }

    /// Scanner positions and pair links of a coregistered layer, as line segments.
    fn survey_lines(&self, layer: &Layer) -> Vec<LineVertex> {
        let Some(survey) = &layer.survey else { return Vec::new() };
        let mut out = Vec::new();
        for l in &survey.links {
            if let (Some(a), Some(b)) = (survey.scanners.get(l.i).copied().flatten(), survey.scanners.get(l.j).copied().flatten()) {
                let color = if l.accepted { [90, 220, 120, 255] } else { [200, 80, 70, 255] };
                out.push(LineVertex { pos: self.local(a), color });
                out.push(LineVertex { pos: self.local(b), color });
            }
        }
        out.extend(survey.scanners.iter().flatten().flat_map(|p| self.scanner_lines(*p)));
        out
    }

    /// The mark of a scanner position, as line segments.
    fn scanner_lines(&self, p: sylva_rs::Point) -> Vec<LineVertex> {
        crate::scanners::mark(p).into_iter().flat_map(|(a, b)| [a, b]).map(|v| LineVertex { pos: self.local(v), color: [255, 255, 255, 255] }).collect()
    }

    /// The structure models of a layer as shaded triangles, one list per tree.
    /// With `only`, the lists of the other trees are left empty.
    fn qsm_triangles(&self, layer: &Layer, only: Option<&[i64]>) -> Vec<Vec<LineVertex>> {
        let Some(set) = &layer.qsm else { return Vec::new() };
        let light = crate::camera::normalize([0.35, 0.25, 0.9]);
        let by_tree = self.settings.qsm_by_tree;
        let shaded = |vertices: &[sylva_rs::Point], faces: &[[u32; 3]], colour: &dyn Fn(usize) -> [u8; 3]| -> Vec<LineVertex> {
            let mut out = Vec::with_capacity(faces.len() * 3);
            for (k, f) in faces.iter().enumerate() {
                let p = [self.local(vertices[f[0] as usize]), self.local(vertices[f[1] as usize]), self.local(vertices[f[2] as usize])];
                let n = crate::camera::normalize(crate::camera::cross(crate::camera::sub(p[1], p[0]), crate::camera::sub(p[2], p[0])));
                // Lit from above and one side, on both faces, with enough ambient light to read the dark side.
                let shade = 0.45 + 0.55 * crate::camera::dot(n, light).abs();
                let c = colour(k);
                let color = [(c[0] as f32 * shade) as u8, (c[1] as f32 * shade) as u8, (c[2] as f32 * shade) as u8, 255];
                out.extend(p.iter().map(|pos| LineVertex { pos: *pos, color }));
            }
            out
        };
        let one = |id: &i64, rows: &Vec<sylva_rs::qsm::ops::Row>| -> Vec<LineVertex> {
            let (vertices, faces, owner) = sylva_rs::qsm::ops::mesh(rows, 8, false);
            let tree = crate::colour::label(*id);
            let orders = sylva_rs::qsm::ops::order_colors(rows, &owner).unwrap_or_default();
            // The model of the selected tree stands out in the colour its stem ring takes.
            let marked = layer.selected_tree == Some(*id);
            let mark = |c: [u8; 3]| if marked { [SELECTED_COLOUR[0], SELECTED_COLOUR[1], SELECTED_COLOUR[2]] } else { c };
            let mut out = shaded(&vertices, &faces, &|k| mark(if by_tree { tree } else { orders.get(k).copied().unwrap_or(tree) }));
            if let Some((_, b)) = set.models.buttresses.iter().find(|(t, _)| t == id) {
                out.extend(shaded(&b.vertices, &b.faces, &|_| mark(if by_tree { tree } else { sylva_rs::qsm::ops::BUTTRESS_COLOR })));
            }
            out
        };
        match only {
            Some(ids) => set.models.models.iter().map(|(id, rows)| if ids.contains(id) { one(id, rows) } else { Vec::new() }).collect(),
            None => set.models.models.par_iter().map(|(id, rows)| one(id, rows)).collect(),
        }
    }

    /// Corners of the visible layers in scene coordinates.
    pub fn scene_bounds(&self) -> Option<(Vec3, Vec3)> {
        let mut out: Option<(Vec3, Vec3)> = None;
        for (lo, hi) in self.layers.iter().filter(|l| l.visible).filter_map(|l| l.bounds) {
            let (lo, hi) = (self.local(lo), self.local(hi));
            out = Some(match out {
                None => (lo, hi),
                Some((a, b)) => ([a[0].min(lo[0]), a[1].min(lo[1]), a[2].min(lo[2])], [b[0].max(hi[0]), b[1].max(hi[1]), b[2].max(hi[2])]),
            });
        }
        out
    }

    /// Frame everything visible.
    pub fn fit(&mut self) {
        if let Some((lo, hi)) = self.scene_bounds() {
            self.camera.fit(lo, hi);
        }
    }

    /// Ground elevation under a stem: from the layer's terrain model, else the bottom of the cloud.
    fn ground_z(layer: &Layer, x: f64, y: f64) -> f64 {
        let z = layer.dtm.as_ref().map_or(f64::NAN, |d| d.sample(x, y));
        if z.is_finite() {
            z
        } else {
            layer.bounds.map_or(0.0, |b| b.0[2])
        }
    }

    /// Position of a tree's stem at breast height, in the cloud's frame.
    pub fn tree_position(layer: &Layer, tree: &sylva_rs::trees::Tree) -> [f64; 3] {
        [tree.x, tree.y, Self::ground_z(layer, tree.x, tree.y) + 1.3]
    }

    fn stem_lines(&self, layer: &Layer) -> Vec<LineVertex> {
        let mut out = Vec::new();
        const SEGMENTS: usize = 40;
        // While the segmentation is edited the stem records are out of date, and most trees are not on display.
        let trees: &[sylva_rs::trees::Tree] = if layer.review.is_some() { &[] } else { &layer.trees };
        for t in trees {
            let color = if layer.selected_tree == Some(t.tree_id) { SELECTED_COLOUR } else { STEM_COLOUR };
            let c = Self::tree_position(layer, t);
            let r = 0.5 * t.dbh;
            let ring = |k: usize| {
                let a = k as f64 / SEGMENTS as f64 * std::f64::consts::TAU;
                LineVertex { pos: self.local([c[0] + r * a.cos(), c[1] + r * a.sin(), c[2]]), color }
            };
            for k in 0..SEGMENTS {
                out.push(ring(k));
                out.push(ring(k + 1));
            }
            // The axis: to the top of the tree once its height is known, else a short tick.
            let top = if t.height.is_finite() && t.height > 1.3 { c[2] - 1.3 + t.height } else { c[2] + 0.5 };
            out.push(LineVertex { pos: self.local([c[0], c[1], c[2] - 1.3]), color });
            out.push(LineVertex { pos: self.local([c[0], c[1], top]), color });
        }
        out
    }

    fn box_lines(lo: Vec3, hi: Vec3) -> Vec<LineVertex> {
        let corner = |i: usize| [if i & 1 == 0 { lo[0] } else { hi[0] }, if i & 2 == 0 { lo[1] } else { hi[1] }, if i & 4 == 0 { lo[2] } else { hi[2] }];
        let mut out = Vec::new();
        for i in 0..8usize {
            for bit in [1usize, 2, 4] {
                if i & bit == 0 {
                    out.push(LineVertex { pos: corner(i), color: BOUNDS_COLOUR });
                    out.push(LineVertex { pos: corner(i | bit), color: BOUNDS_COLOUR });
                }
            }
        }
        out
    }

    /// Bring the GPU up to date with the layers; true if anything changed.
    pub fn sync(&mut self) -> bool {
        let Some(renderer) = self.renderer.take() else { return false };
        let origin = self.origin.unwrap_or([0.0; 3]);
        let mut changed = false;
        for i in 0..self.layers.len() {
            if self.layers[i].gpu.is_none() {
                let positions = self.layers[i].positions(origin);
                let colours = self.layers[i].colours();
                self.layers[i].gpu = Some(renderer.upload_cloud(&positions, &colours));
                self.layers[i].colours_stale = false;
                changed = true;
            } else if self.layers[i].colours_stale {
                let colours = self.layers[i].colours();
                renderer.update_colors(self.layers[i].gpu.as_ref().unwrap(), &colours);
                self.layers[i].colours_stale = false;
                changed = true;
            }
            if self.layers[i].qsm_stale {
                let meshes = self.qsm_triangles(&self.layers[i], None);
                self.layers[i].qsm_gpu = meshes.iter().filter_map(|m| renderer.upload_lines(m)).collect();
                self.layers[i].qsm_stale = false;
                self.layers[i].qsm_marked = self.layers[i].selected_tree;
                changed = true;
            } else if self.layers[i].qsm.is_some() && self.layers[i].qsm_marked != self.layers[i].selected_tree {
                // Another tree was selected: only its model and the one that was marked are made again.
                let layer = &self.layers[i];
                let ids: Vec<i64> = [layer.qsm_marked, layer.selected_tree].into_iter().flatten().collect();
                let n_models = layer.qsm.as_ref().map_or(0, |set| set.models.models.len());
                if layer.qsm_gpu.len() == n_models {
                    let meshes = self.qsm_triangles(layer, Some(&ids));
                    for (k, mesh) in meshes.iter().enumerate().filter(|(_, m)| !m.is_empty()) {
                        if let Some(gpu) = renderer.upload_lines(mesh) {
                            self.layers[i].qsm_gpu[k] = gpu;
                        }
                    }
                } else {
                    // A model without a mesh put the lists out of step: make them all.
                    let meshes = self.qsm_triangles(layer, None);
                    self.layers[i].qsm_gpu = meshes.iter().filter_map(|m| renderer.upload_lines(m)).collect();
                }
                self.layers[i].qsm_marked = self.layers[i].selected_tree;
                changed = true;
            }
            if self.layers[i].leaves_stale {
                let meshes = self.leaf_triangles(&self.layers[i]);
                self.layers[i].leaves_gpu = meshes.iter().filter_map(|m| renderer.upload_lines(m)).collect();
                self.layers[i].leaves_stale = false;
                changed = true;
            }
            if self.layers[i].overlay_stale {
                let layer = &self.layers[i];
                let mut lines = Vec::new();
                if layer.shown(Product::Terrain) {
                    lines.extend(self.terrain_lines(layer));
                }
                if layer.shown(Product::Stems) {
                    lines.extend(self.stem_lines(layer));
                }
                if layer.shown(Product::Survey) {
                    lines.extend(self.survey_lines(layer));
                }
                if layer.shown(Product::Scanners) {
                    lines.extend(layer.scanners.iter().flat_map(|s| self.scanner_lines(s.at)));
                }
                self.layers[i].overlay = renderer.upload_lines(&lines);
                self.layers[i].overlay_stale = false;
                changed = true;
            }
        }
        if self.bounds_stale {
            let lines: Vec<LineVertex> = self.layers.iter().filter_map(|l| l.bounds).flat_map(|(lo, hi)| Self::box_lines(self.local(lo), self.local(hi))).collect();
            self.bounds_lines = renderer.upload_lines(&lines);
            self.bounds_stale = false;
            changed = true;
        }
        self.renderer = Some(renderer);
        changed
    }

    /// Draw the scene at `size` pixels, with `fraction` of every layer's points.
    pub fn draw(&mut self, size: [u32; 2], fraction: f32) {
        self.sync();
        let section = self.clip();
        let Some(renderer) = &mut self.renderer else { return };
        renderer.resize(size);
        let [w, h] = renderer.size();
        let s = &self.settings;
        let mut lines: Vec<&GpuLines> = Vec::new();
        if s.show_stems {
            lines.extend(self.layers.iter().filter(|l| l.visible).filter_map(|l| l.overlay.as_ref()));
        }
        if s.show_bounds && self.layers.iter().any(|l| l.visible) {
            lines.extend(self.bounds_lines.as_ref());
        }
        renderer.render(&Scene {
            view: self.camera.view(w as f32 / h as f32),
            span: self.camera.span(),
            point_size: s.point_size,
            edl_strength: if s.edl { s.edl_strength } else { 0.0 },
            edl_radius: (s.point_size * 0.5).max(1.0),
            background: [s.background[0] as f32 / 255.0, s.background[1] as f32 / 255.0, s.background[2] as f32 / 255.0],
            clouds: self.layers.iter().filter(|l| l.visible && l.show_points).filter_map(|l| l.gpu.as_ref()).map(|g| (g, fraction, crate::camera::IDENTITY)).collect(),
            lines,
            section,
            meshes: if s.show_qsm { self.layers.iter().filter(|l| l.visible).flat_map(|l| l.qsm_gpu.iter().filter(|_| l.shown(Product::Models)).chain(l.leaves_gpu.iter().filter(|_| l.shown(Product::Leaves)))).collect() } else { Vec::new() },
        });
    }

    /// Build the structure model meshes afresh, after their colouring changed.
    pub fn restyle_qsm(&mut self) {
        for l in &mut self.layers {
            l.qsm_stale = l.qsm.is_some();
        }
    }

    /// Choose afresh which points are shown, after the budget changed.
    pub fn rebuild_display(&mut self) {
        for l in &mut self.layers {
            let want = l.cloud.len().min(self.settings.budget);
            if l.order.len() != want {
                l.order = crate::layer::display_order(l.cloud.len(), self.settings.budget, l.id);
                l.gpu = None;
            }
        }
    }

    /// Bounds outlines follow layer visibility only loosely: call when a layer is shown, hidden or changed.
    pub fn touch_bounds(&mut self) {
        self.bounds_stale = true;
    }

    /// The shown point under the pixel `at` of a view `size` pixels wide and
    /// high: of those within `radius` pixels, the one nearest the eye.
    pub fn pick(&self, at: [f32; 2], size: [f32; 2], radius: f32) -> Option<Pick> {
        self.pick_point(at, size, radius).map(|(_, p)| p)
    }

    /// What is under the pixel `at`: a point, or an object drawn over the
    /// points (a stem, a structure model, a leaf, a scan position, the
    /// terrain model). Of those within `radius` pixels, the one nearest the eye.
    pub fn pick_any(&self, at: [f32; 2], size: [f32; 2], radius: f32) -> Option<Target> {
        let point = self.pick_point(at, size, radius);
        let object = self.pick_object(at, size, radius);
        match (point, object) {
            (Some((dp, _)), Some((d, target))) if d <= dp => Some(target),
            (Some((_, p)), _) => Some(Target::Point(p)),
            (None, object) => object.map(|(_, target)| target),
        }
    }

    /// The object drawn over the points that lies under a pixel, with its depth along the view.
    fn pick_object(&self, at: [f32; 2], size: [f32; 2], radius: f32) -> Option<(f32, Target)> {
        let vp = self.camera.view(size[0] / size[1]).view_proj;
        let origin = self.origin.unwrap_or([0.0; 3]);
        let ortho = self.camera.ortho;
        // A position on the screen (pixels) and its depth along the view; None behind the eye.
        let screen = |p: [f64; 3]| -> Option<([f32; 2], f32)> {
            let c = project(&vp, [(p[0] - origin[0]) as f32, (p[1] - origin[1]) as f32, (p[2] - origin[2]) as f32]);
            if c[3] <= 0.0 || c[2] < 0.0 {
                return None;
            }
            Some(([(c[0] / c[3] * 0.5 + 0.5) * size[0], (0.5 - c[1] / c[3] * 0.5) * size[1]], if ortho { c[2] } else { c[3] }))
        };
        // Pixels a length of `r` metres takes at `p`, across the view: a step
        // along it changes the depth, and near the eye the place on the screen with it.
        let (right, up, forward) = self.camera.axes();
        let pixels = |p: [f64; 3], r: f64| -> f32 {
            let Some((a, _)) = screen(p) else { return 0.0 };
            [right, up].iter().filter_map(|d| screen([p[0] + r * d[0] as f64, p[1] + r * d[1] as f64, p[2] + r * d[2] as f64])).map(|(b, _)| (b[0] - a[0]).hypot(b[1] - a[1])).fold(0.0, f32::max)
        };
        // Distance on the screen from the pixel to a point, and to a segment with the depth where it comes nearest.
        let to_point = |p: [f64; 3]| screen(p).map(|(s, depth)| ((s[0] - at[0]).hypot(s[1] - at[1]), depth));
        let to_segment = |a: [f64; 3], b: [f64; 3]| -> Option<(f32, f32)> {
            let ((sa, da), (sb, db)) = (screen(a)?, screen(b)?);
            let (dx, dy) = (sb[0] - sa[0], sb[1] - sa[1]);
            let len2 = dx * dx + dy * dy;
            let t = if len2 > 0.0 { (((at[0] - sa[0]) * dx + (at[1] - sa[1]) * dy) / len2).clamp(0.0, 1.0) } else { 0.0 };
            Some(((sa[0] + t * dx - at[0]).hypot(sa[1] + t * dy - at[1]), da + t * (db - da)))
        };
        let mut best: Option<(f32, Target)> = None;
        let mut offer = |depth: f32, target: Target| {
            if best.as_ref().is_none_or(|(d, _)| depth < *d) {
                best = Some((depth, target));
            }
        };
        let s = &self.settings;
        for layer in self.layers.iter().filter(|l| l.visible) {
            let id = layer.id;
            if s.show_stems && layer.shown(Product::Stems) && layer.review.is_none() {
                for t in &layer.trees {
                    let c = Self::tree_position(layer, t);
                    let top = if t.height.is_finite() && t.height > 1.3 { c[2] - 1.3 + t.height } else { c[2] + 0.5 };
                    let axis = to_segment([c[0], c[1], c[2] - 1.3], [c[0], c[1], top]).filter(|(d, _)| *d <= radius);
                    let ring = to_point(c).filter(|(d, _)| *d <= radius.max(pixels(c, 0.5 * t.dbh)));
                    if let Some((_, depth)) = axis.or(ring) {
                        offer(depth, Target::Tree { layer: id, tree_id: t.tree_id, product: Product::Stems });
                    }
                }
            }
            if let (true, Some(set)) = (s.show_qsm && layer.shown(Product::Models), &layer.qsm) {
                let hit = set
                    .models
                    .models
                    .par_iter()
                    .filter_map(|(tree_id, rows)| {
                        rows.iter()
                            .filter_map(|r| {
                                let a = [r[0], r[1], r[2]];
                                let b = [r[0] + r[3] * r[6], r[1] + r[4] * r[6], r[2] + r[5] * r[6]];
                                let (d, _) = to_segment(a, b)?;
                                // What is seen is the near side of the cylinder, a radius in front of its axis:
                                // the line of a stem runs inside its model and is hidden by it.
                                let near = |p: [f64; 3]| [p[0] - r[7] * forward[0] as f64, p[1] - r[7] * forward[1] as f64, p[2] - r[7] * forward[2] as f64];
                                let depth = to_segment(near(a), near(b)).map_or(f32::INFINITY, |(_, depth)| depth);
                                // Within the cylinder as it is drawn, or a few pixels of a thin one.
                                (d <= pixels(a, r[7]).max(0.5 * radius) && depth.is_finite()).then_some(depth)
                            })
                            .min_by(f32::total_cmp)
                            .map(|depth| (depth, *tree_id))
                    })
                    .min_by(|a, b| a.0.total_cmp(&b.0));
                if let Some((depth, tree_id)) = hit {
                    offer(depth, Target::Tree { layer: id, tree_id, product: Product::Models });
                }
            }
            if let (true, Some(mesh)) = (s.show_qsm && layer.shown(Product::Leaves), &layer.leaves) {
                let n = mesh.n_leaves().max(1);
                let per_leaf = mesh.faces.len() / n;
                let step = n.div_ceil(Self::MAX_LEAVES_DRAWN);
                let hit = (0..n)
                    .into_par_iter()
                    .step_by(step)
                    .filter_map(|leaf| {
                        let f = mesh.faces.get(leaf * per_leaf)?;
                        let v = |k: usize| mesh.vertices[f[k] as usize];
                        let (a, b, c) = (v(0), v(1), v(2));
                        let (d, depth) = to_point([(a[0] + b[0] + c[0]) / 3.0, (a[1] + b[1] + c[1]) / 3.0, (a[2] + b[2] + c[2]) / 3.0])?;
                        (d <= radius).then_some(depth)
                    })
                    .min_by(f32::total_cmp);
                if let Some(depth) = hit {
                    offer(depth, Target::Product { layer: id, product: Product::Leaves });
                }
            }
            if let (true, Some(survey)) = (s.show_stems && layer.shown(Product::Survey), &layer.survey) {
                for (k, l) in survey.links.iter().enumerate() {
                    if let (Some(a), Some(b)) = (survey.scanners.get(l.i).copied().flatten(), survey.scanners.get(l.j).copied().flatten()) {
                        if let Some((_, depth)) = to_segment(a, b).filter(|(d, _)| *d <= radius) {
                            offer(depth, Target::Link { layer: id, link: k });
                        }
                    }
                }
                // A position is taken before the pairs that meet at it.
                for p in survey.scanners.iter().flatten() {
                    if let Some((_, depth)) = to_point(*p).filter(|(d, _)| *d <= radius.max(pixels(*p, 0.4))) {
                        offer(depth - 1e-3 * depth.abs(), Target::Product { layer: id, product: Product::Survey });
                    }
                }
            }
            if s.show_stems && layer.shown(Product::Scanners) {
                for scanner in &layer.scanners {
                    if let Some((_, depth)) = to_point(scanner.at).filter(|(d, _)| *d <= radius.max(pixels(scanner.at, 0.25))) {
                        offer(depth - 1e-3 * depth.abs(), Target::Product { layer: id, product: Product::Scanners });
                    }
                }
            }
            if let (true, Some(dtm)) = (s.show_stems && layer.shown(Product::Terrain), &layer.dtm) {
                // The lines of the net as it is drawn.
                let step = (dtm.nrows.max(dtm.ncols)).div_ceil(150).max(1);
                let node = |row: usize, col: usize| {
                    let z = dtm.get(row, col);
                    z.is_finite().then_some([dtm.xmin + (col as f64 + 0.5) * dtm.resolution, dtm.ymin + (row as f64 + 0.5) * dtm.resolution, z])
                };
                let mut line = |a: Option<[f64; 3]>, b: Option<[f64; 3]>| {
                    if let Some((_, depth)) = a.zip(b).and_then(|(a, b)| to_segment(a, b)).filter(|(d, _)| *d <= radius) {
                        offer(depth, Target::Product { layer: id, product: Product::Terrain });
                    }
                };
                for row in (0..dtm.nrows).step_by(step) {
                    for col in (0..dtm.ncols.saturating_sub(1)).step_by(step) {
                        line(node(row, col), node(row, (col + step).min(dtm.ncols - 1)));
                    }
                }
                for col in (0..dtm.ncols).step_by(step) {
                    for row in (0..dtm.nrows.saturating_sub(1)).step_by(step) {
                        line(node(row, col), node((row + step).min(dtm.nrows - 1), col));
                    }
                }
            }
        }
        best
    }

    /// The shown point under a pixel, with its depth along the view.
    fn pick_point(&self, at: [f32; 2], size: [f32; 2], radius: f32) -> Option<(f32, Pick)> {
        let vp = self.camera.view(size[0] / size[1]).view_proj;
        let origin = self.origin.unwrap_or([0.0; 3]);
        let mut best: Option<(f32, Pick)> = None;
        let section = self.section.filter(|s| s.thickness > 0.0 && s.length() > 0.0);
        for layer in self.layers.iter().filter(|l| l.visible && l.show_points) {
            let xyz = &layer.cloud.xyz;
            // Points left out of the view while the segmentation is edited cannot be picked.
            let shown = layer.review.as_deref().map(|r| r.shown.as_slice()).filter(|s| s.len() == xyz.len());
            let found = layer
                .order
                .par_iter()
                .filter_map(|&i| {
                    if shown.is_some_and(|s| !s[i as usize]) {
                        return None;
                    }
                    let p = xyz[i as usize];
                    // Nor can what the section leaves out, or the range of values on show.
                    if section.is_some_and(|s| !s.holds(p)) || layer.hidden_by_range(i as usize) {
                        return None;
                    }
                    let c = project(&vp, [(p[0] - origin[0]) as f32, (p[1] - origin[1]) as f32, (p[2] - origin[2]) as f32]);
                    if c[3] <= 0.0 || c[2] < 0.0 {
                        return None;
                    }
                    let px = [(c[0] / c[3] * 0.5 + 0.5) * size[0], (0.5 - c[1] / c[3] * 0.5) * size[1]];
                    let d = (px[0] - at[0]).hypot(px[1] - at[1]);
                    // Depth along the view: w in perspective, z in orthographic (where w is 1).
                    let depth = if self.camera.ortho { c[2] } else { c[3] };
                    (d <= radius).then_some((depth, i))
                })
                .min_by(|a, b| a.0.total_cmp(&b.0));
            if let Some((depth, i)) = found {
                if best.as_ref().is_none_or(|(d, _)| depth < *d) {
                    best = Some((depth, Pick { layer: layer.id, index: i as usize, point: xyz[i as usize] }));
                }
            }
        }
        best
    }

    /// Render the scene to RGBA pixels at `size`, with every point.
    pub fn image(&mut self, size: [u32; 2]) -> Result<([u32; 2], Vec<u8>), String> {
        if self.renderer.is_none() {
            return Err("no renderer".into());
        }
        self.draw(size, 1.0);
        let r = self.renderer.as_ref().unwrap();
        Ok((r.size(), r.read_pixels()?))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cloud() -> PointCloud {
        // A 5 m grid on the ground, far from the coordinate origin, and one point above its middle.
        let mut xyz: Vec<[f64; 3]> = (0..36).map(|i| [500_000.0 + (i % 6) as f64 * 5.0, 6_900_000.0 + (i / 6) as f64 * 5.0, 100.0]).collect();
        xyz.push([500_012.5, 6_900_012.5, 110.0]);
        PointCloud::new(xyz)
    }

    #[test]
    fn the_origin_is_local_and_the_first_layer_is_framed() {
        let mut v = Viewer::new(None);
        let id = v.add_layer("a".into(), None, cloud());
        let (lo, hi) = v.scene_bounds().unwrap();
        assert!(lo.iter().chain(hi.iter()).all(|c| c.abs() < 100.0), "{lo:?} {hi:?}");
        for corner in [lo, hi] {
            let (px, _) = v.camera.to_screen(corner, [800.0, 600.0]).unwrap();
            assert!((0.0..=800.0).contains(&px[0]) && (0.0..=600.0).contains(&px[1]));
        }
        v.remove_layer(id);
        assert!(v.scene_bounds().is_none());
    }

    #[test]
    fn the_terrain_net_is_taken_along_its_lines() {
        for ortho in [false, true] {
            let mut v = Viewer::new(None);
            let id = v.add_layer("a".into(), None, cloud());
            v.camera.ortho = ortho;
            let size = [800.0, 600.0];
            // A flat terrain of 5 m cells under the grid of points, 2 m below them.
            let l = v.layer_mut(id).unwrap();
            l.dtm = Some(sylva_rs::Raster::filled(6, 6, 499_997.5, 6_899_997.5, 5.0, 98.0));
            l.set_shown(Product::Points, false);
            let at = |v: &Viewer, p: [f64; 3]| v.camera.to_screen(v.local(p), size).unwrap().0;
            // Half way along a line of the net, between two of its nodes.
            let on_line = [500_002.5, 6_900_000.0, 98.0];
            assert_eq!(v.pick_any(at(&v, on_line), size, 6.0), None, "hidden at first");
            v.layer_mut(id).unwrap().set_shown(Product::Terrain, true);
            assert_eq!(v.pick_any(at(&v, on_line), size, 6.0), Some(Target::Product { layer: id, product: Product::Terrain }), "ortho {ortho}");
            // In the middle of a cell of the net there is nothing to take.
            let in_cell = [500_002.5, 6_900_002.5, 98.0];
            let far = at(&v, in_cell);
            let near = at(&v, on_line);
            if (far[0] - near[0]).hypot(far[1] - near[1]) > 20.0 {
                assert_eq!(v.pick_any(far, size, 6.0), None, "ortho {ortho}");
            }
        }
    }

    #[test]
    fn picking_finds_the_point_under_the_cursor() {
        for ortho in [false, true] {
            let mut v = Viewer::new(None);
            let id = v.add_layer("a".into(), None, cloud());
            v.camera.ortho = ortho;
            let size = [800.0, 600.0];
            let target = [500_012.5, 6_900_012.5, 110.0];
            let (px, _) = v.camera.to_screen(v.local(target), size).unwrap();
            let hit = v.pick(px, size, 4.0).unwrap();
            assert_eq!((hit.layer, hit.index, hit.point), (id, 36, target));
            // From straight above it hides the ground beneath it: the nearer point wins.
            v.camera.top();
            let (px, _) = v.camera.to_screen(v.local(target), size).unwrap();
            assert_eq!(v.pick(px, size, 30.0).unwrap().index, 36);
            assert!(v.pick([2.0, 2.0], size, 4.0).is_none());
            v.layers[0].visible = false;
            assert!(v.pick(px, size, 30.0).is_none());
        }
    }

    #[test]
    fn results_are_attached_to_their_layer() {
        let mut v = Viewer::new(None);
        let id = v.add_layer("a".into(), None, cloud());
        let n = v.layer(id).unwrap().cloud.len();
        let (hit, _) = v.apply(Outcome::Update { layer: id, attrs: vec![("height".into(), sylva_rs::Attr::F64(vec![1.0; n]))], colour_by: Some("height".into()), trees: None, dtm: None, note: "ok".into() });
        assert_eq!(hit, Some(id));
        let l = v.layer(id).unwrap();
        assert!(l.cloud.attr("height").is_some());
        assert_eq!(l.style.source, crate::layer::Source::Attr("height".into()));
        // A result of the wrong length is refused and the cloud is kept.
        let (_, note) = v.apply(Outcome::Update { layer: id, attrs: vec![("bad".into(), sylva_rs::Attr::F64(vec![1.0; 3]))], colour_by: None, trees: None, dtm: None, note: "ok".into() });
        assert!(note.contains("could not store"), "{note}");
        assert_eq!(v.layer(id).unwrap().cloud.len(), n);
        // A result for a layer that has gone is dropped.
        let (hit, _) = v.apply(Outcome::Update { layer: 99, attrs: Vec::new(), colour_by: None, trees: None, dtm: None, note: "ok".into() });
        assert_eq!(hit, None);
    }

    #[test]
    fn a_frame_is_drawn_without_a_window() {
        let Ok(renderer) = Renderer::headless() else {
            eprintln!("no graphics adapter: skipped");
            return;
        };
        let mut v = Viewer::new(Some(renderer));
        v.settings.point_size = 6.0;
        v.add_layer("a".into(), None, cloud());
        let (size, px) = v.image([320, 240]).unwrap();
        assert_eq!((size, px.len()), ([320, 240], 320 * 240 * 4));
        let bg = v.settings.background;
        let drawn = px.chunks(4).filter(|p| p[..3] != bg).count();
        assert!(drawn > 37 * 9, "{drawn} pixels differ from the background");
        assert!(px.chunks(4).any(|p| p[..3] == bg), "the background is gone");
        // Hidden layers leave only the background.
        v.layers[0].visible = false;
        let (_, px) = v.image([320, 240]).unwrap();
        assert!(px.chunks(4).all(|p| p[..3] == bg));
    }
}
