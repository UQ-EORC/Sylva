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
use crate::layer::Layer;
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
}

impl Default for Settings {
    fn default() -> Self {
        Settings { point_size: 2.0, edl: true, edl_strength: 1.0, background: [24, 26, 30], budget: 20_000_000, show_bounds: true, show_stems: true }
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

pub struct Viewer {
    pub renderer: Option<Renderer>,
    pub layers: Vec<Layer>,
    pub camera: Camera,
    pub settings: Settings,
    /// Scene origin in the clouds' frame; the GPU holds offsets from it.
    pub origin: Option<[f64; 3]>,
    next_id: u64,
    bounds_lines: Option<GpuLines>,
    bounds_stale: bool,
}

const STEM_COLOUR: [u8; 4] = [255, 214, 64, 255];
const SELECTED_COLOUR: [u8; 4] = [255, 64, 200, 255];
const BOUNDS_COLOUR: [u8; 4] = [120, 124, 132, 255];

impl Viewer {
    pub fn new(renderer: Option<Renderer>) -> Viewer {
        Viewer { renderer, layers: Vec::new(), camera: Camera::default(), settings: Settings::default(), origin: None, next_id: 1, bounds_lines: None, bounds_stale: true }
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

    /// Apply the result of a processing step; the id of the layer it concerns and a line for the log.
    pub fn apply(&mut self, outcome: Outcome) -> (Option<u64>, String) {
        match outcome {
            Outcome::Layer { name, path, cloud, note } => (Some(self.add_layer(name, path, cloud)), note),
            Outcome::Update { layer, attrs, colour_by, trees, dtm, note } => {
                let budget = self.settings.budget;
                let Some(l) = self.layer_mut(layer) else {
                    return (None, format!("{note} (the layer was removed meanwhile; result discarded)"));
                };
                if !attrs.is_empty() {
                    let mut cloud = Arc::unwrap_or_clone(std::mem::take(&mut l.cloud));
                    for (name, attr) in attrs {
                        if let Err(e) = cloud.set_attr(name, attr) {
                            l.cloud = Arc::new(cloud);
                            return (Some(layer), format!("could not store the result: {e}"));
                        }
                    }
                    l.set_cloud(Arc::new(cloud), budget);
                }
                if let Some(name) = colour_by {
                    l.set_source(crate::layer::Source::Attr(name));
                }
                if let Some(trees) = trees {
                    l.trees = trees;
                    l.selected_tree = None;
                    l.overlay_stale = true;
                }
                if let Some(dtm) = dtm {
                    l.dtm = Some(dtm);
                    l.overlay_stale = true;
                }
                (Some(layer), note)
            }
            Outcome::Note(note) => (None, note),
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
        for t in &layer.trees {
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
            if self.layers[i].overlay_stale {
                let lines = self.stem_lines(&self.layers[i]);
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
            clouds: self.layers.iter().filter(|l| l.visible).filter_map(|l| l.gpu.as_ref()).map(|g| (g, fraction)).collect(),
            lines,
        });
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
        let vp = self.camera.view(size[0] / size[1]).view_proj;
        let origin = self.origin.unwrap_or([0.0; 3]);
        let mut best: Option<(f32, Pick)> = None;
        for layer in self.layers.iter().filter(|l| l.visible) {
            let xyz = &layer.cloud.xyz;
            let found = layer
                .order
                .par_iter()
                .filter_map(|&i| {
                    let p = xyz[i as usize];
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
        best.map(|(_, p)| p)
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
