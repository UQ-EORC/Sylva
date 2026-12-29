// Sylva: LiDAR processing for forest ecology and remote sensing research.
// Copyright (C) 2026 Tim Devereux, The University of Queensland.
// Free software under the GNU General Public License v3.0 or later;
// see the LICENSE file. There is no warranty, to the extent permitted by law.
//! The tools of the view, in a bar of their own: what a click in the view
//! does. One tool is in hand at a time. With none of the others, a click on
//! a point makes it the centre the view turns about and nothing more; the
//! coordinates and attributes of a point are shown with the point tool only.

use eframe::egui::{self, Color32, Pos2, Rect, Stroke};

use super::{crop, App};
use crate::shapes::{self, Outline, Section, Tiling};
use crate::viewer::Target;

/// What the pointer does in the view.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub(super) enum ViewTool {
    /// Turn, slide and zoom; a click on a point makes it the centre of rotation.
    #[default]
    Navigate,
    /// A click on a point shows its coordinates and attributes.
    Pick,
    /// Two clicks give the distance between two points.
    Measure,
    /// Clicks place the corners of a polygon, which joins a layer of polygons.
    Polygon,
    /// A box is placed by its faces, to crop to.
    Box,
    /// Two clicks place a section: only a slab of the scene stays in view.
    Section,
    /// A grid of tiles over the selected layer, to cut it into.
    Tiling,
}

impl ViewTool {
    pub const ALL: [ViewTool; 7] = [ViewTool::Navigate, ViewTool::Pick, ViewTool::Measure, ViewTool::Polygon, ViewTool::Box, ViewTool::Section, ViewTool::Tiling];

    fn label(self) -> &'static str {
        match self {
            ViewTool::Navigate => "Navigate",
            ViewTool::Pick => "Point",
            ViewTool::Measure => "Measure",
            ViewTool::Polygon => "Polygon",
            ViewTool::Box => "Box",
            ViewTool::Section => "Section",
            ViewTool::Tiling => "Tiles",
        }
    }

    fn tip(self) -> &'static str {
        match self {
            ViewTool::Navigate => "Turn, slide and zoom the view. A click on a point makes it the centre the view turns about; a click on a stem, a structure model or another drawn product selects it",
            ViewTool::Pick => "Click a point to see its coordinates and attributes and to select its tree; a stem can be added there",
            ViewTool::Measure => "Click two points to measure the distance between them",
            ViewTool::Polygon => "Draw polygons on the map, corner by corner. They are kept as a layer of polygons, which a cloud can be cropped to and which is exported as GeoJSON",
            ViewTool::Box => "Place a box in the view by its faces and crop the selected layer to it",
            ViewTool::Section => "Click the two ends of a line: only the slab of the scene along it stays in view, to look at a profile",
            ViewTool::Tiling => "Lay a grid of square tiles over the selected layer and cut it into them, as layers or as files",
        }
    }
}

/// What the tools hold between frames.
pub(super) struct State {
    pub tool: ViewTool,
    /// The corners placed of the polygon being drawn.
    pub ring: Vec<[f64; 3]>,
    /// The layer of polygons chosen in the list: new polygons join it.
    pub chosen: Option<u64>,
    /// Cropping to a layer of polygons keeps what is outside them.
    pub outside: bool,
    /// The first end of a section line, while the second is awaited.
    pub section_start: Option<[f64; 3]>,
    /// Thickness of a new section (m).
    pub thickness: f64,
    pub tiles: Tiling,
}

impl Default for State {
    fn default() -> Self {
        State { tool: ViewTool::Navigate, ring: Vec::new(), chosen: None, outside: false, section_start: None, thickness: 1.0, tiles: Tiling { size: 20.0, buffer: 0.0 } }
    }
}

pub(super) const HINT: Color32 = Color32::from_rgb(160, 164, 172);

impl App {
    /// Take a tool in hand, putting away what the one before had under way.
    pub(super) fn take_tool(&mut self, tool: ViewTool) {
        if self.editing.is_some() {
            return;
        }
        self.tools.ring.clear();
        self.tools.section_start = None;
        if tool != ViewTool::Measure {
            self.measure.clear();
        }
        if tool != ViewTool::Pick {
            self.pick = None;
        }
        self.crop = None;
        self.tools.tool = tool;
        if tool == ViewTool::Box {
            match self.selected_layer().and_then(|l| l.bounds) {
                Some((lo, hi)) => self.crop = Some(crop::Tool { shape: crop::starting_box(lo, hi), grab: None, anchor: None }),
                None => {
                    self.note(false, "The box is placed on the selected layer: open a point cloud first".into());
                    self.tools.tool = ViewTool::Navigate;
                }
            }
        }
    }

    /// The bar of tools, with what the tool in hand offers beside it.
    pub(super) fn toolbar(&mut self, ui: &mut egui::Ui) {
        // The box is put away when its crop is asked for, and a shape drawn from the tools panel takes the pointer.
        if (self.tools.tool == ViewTool::Box) != matches!(self.crop, Some(crop::Tool { shape: crop::Shape::Box { .. }, .. })) && self.tools.tool == ViewTool::Box {
            self.tools.tool = ViewTool::Navigate;
        }
        if self.crop_takes_clicks() && self.tools.tool != ViewTool::Navigate {
            let lasso = self.crop.take();
            self.take_tool(ViewTool::Navigate);
            self.crop = lasso;
        }
        let editing = self.editing.is_some();
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 3.0;
            ui.add_enabled_ui(!editing, |ui| {
                for tool in ViewTool::ALL {
                    let on = self.tools.tool == tool && !editing;
                    if ui.add(egui::Button::selectable(on, tool.label())).on_hover_text(tool.tip()).on_disabled_hover_text("The segmentation editor has the pointer: finish editing first").clicked() {
                        self.take_tool(if on { ViewTool::Navigate } else { tool });
                    }
                }
            });
            ui.separator();
            if editing {
                ui.colored_label(HINT, "Editing the segmentation: its tools are in the panel on the right");
            } else {
                self.tool_options(ui);
            }
        });
    }

    /// What the tool in hand offers: its settings and what it can do now.
    fn tool_options(&mut self, ui: &mut egui::Ui) {
        ui.spacing_mut().item_spacing.x = 6.0;
        let idle = !self.jobs.busy();
        let selected = self.selected_layer().map(|l| (l.id, l.name.clone(), l.cloud.clone(), l.bounds));
        match self.tools.tool {
            ViewTool::Navigate => {
                ui.colored_label(HINT, "Drag to turn, right-drag to slide, scroll to zoom. A click on a point makes it the centre of rotation.");
            }
            ViewTool::Pick => match &self.pick {
                Some(p) => {
                    ui.monospace(format!("{:.3}  {:.3}  {:.3}", p.point[0], p.point[1], p.point[2]));
                    ui.colored_label(HINT, "its attributes are under the layers");
                    if ui.button("Clear").clicked() {
                        self.pick = None;
                    }
                }
                None => {
                    ui.colored_label(HINT, "Click a point to see its coordinates and attributes.");
                }
            },
            ViewTool::Measure => {
                match self.measure.as_slice() {
                    [a, b] => {
                        let (dx, dy, dz) = (b[0] - a[0], b[1] - a[1], b[2] - a[2]);
                        ui.monospace(format!("{:.3} m", (dx * dx + dy * dy + dz * dz).sqrt()));
                        ui.label(format!("horizontal {:.3} m, vertical {:.3} m", dx.hypot(dy), dz.abs()));
                    }
                    points => {
                        ui.colored_label(HINT, format!("Click the {} point.", if points.is_empty() { "first" } else { "second" }));
                    }
                }
                if ui.add_enabled(!self.measure.is_empty(), egui::Button::new("Clear")).clicked() {
                    self.measure.clear();
                }
            }
            ViewTool::Polygon => {
                let name = self.tools.chosen.and_then(|id| self.viewer.shape_layer(id)).map(|l| l.name.clone());
                ui.label("into");
                egui::ComboBox::from_id_salt("polygon layer").selected_text(name.unwrap_or_else(|| "a new layer".into())).show_ui(ui, |ui| {
                    ui.selectable_value(&mut self.tools.chosen, None, "a new layer");
                    for layer in &self.viewer.shapes {
                        ui.selectable_value(&mut self.tools.chosen, Some(layer.id), &layer.name);
                    }
                });
                let corners = self.tools.ring.len();
                if ui.add_enabled(corners >= 3, egui::Button::new("Close")).on_hover_text("Join the last corner to the first and keep the polygon (Enter, or a double click on the last corner)").clicked() {
                    self.finish_polygon();
                }
                if ui.add_enabled(corners > 0, egui::Button::new("Undo corner")).on_hover_text("Backspace").clicked() {
                    self.tools.ring.pop();
                }
                if ui.button("Import…").on_hover_text("Read polygons from a shapefile or a GeoJSON file as a layer").clicked() {
                    self.import_polygons();
                }
                ui.colored_label(HINT, if corners == 0 { "Click to place corners; from above (Top) they fall where they are seen.".to_string() } else { format!("{corners} corners") });
            }
            ViewTool::Box => {
                let Some(crop::Tool { shape: crop::Shape::Box { min, max }, .. }) = self.crop.as_mut() else { return };
                let mut apply = false;
                if ui.add_enabled(idle, egui::Button::new("Crop to box")).on_disabled_hover_text("Wait for the running step to finish").clicked() {
                    apply = true;
                }
                ui.checkbox(&mut self.crop_outside, "keep what is outside").on_hover_text("Cut the box out of the cloud instead of keeping what is in it");
                if ui.button("Whole layer").on_hover_text("Set the box to the bounds of the selected layer").clicked() {
                    if let Some((lo, hi)) = selected.as_ref().and_then(|s| s.3) {
                        (*min, *max) = (lo, hi);
                    }
                }
                ui.menu_button("Corners…", |ui| {
                    egui::Grid::new("box corners").num_columns(3).show(ui, |ui| {
                        for (k, axis) in ["x", "y", "z"].into_iter().enumerate() {
                            ui.label(axis);
                            ui.add(egui::DragValue::new(&mut min[k]).speed(0.05).max_decimals(2).prefix("from "));
                            ui.add(egui::DragValue::new(&mut max[k]).speed(0.05).max_decimals(2).prefix("to "));
                            ui.end_row();
                            if max[k] < min[k] + 0.01 {
                                max[k] = min[k] + 0.01;
                            }
                        }
                    });
                });
                ui.colored_label(HINT, format!("{:.2} × {:.2} × {:.2} m; drag the squares on its faces", max[0] - min[0], max[1] - min[1], max[2] - min[2]));
                if apply {
                    self.apply_crop();
                }
            }
            ViewTool::Section => {
                ui.label("thickness");
                let mut thickness = self.viewer.section.map_or(self.tools.thickness, |s| s.thickness);
                if ui.add(egui::DragValue::new(&mut thickness).range(0.01..=1000.0).speed(0.02).max_decimals(2).suffix(" m")).on_hover_text("How much of the scene stays in view across the line").changed() {
                    self.tools.thickness = thickness;
                    if let Some(s) = self.viewer.section.as_mut() {
                        s.thickness = thickness;
                    }
                }
                match self.viewer.section {
                    Some(section) => {
                        if ui.button("<").on_hover_text("Move the section across itself by its thickness, to the right of its line").clicked() {
                            self.viewer.section = Some(section.stepped(-1.0));
                        }
                        if ui.button(">").on_hover_text("Move the section across itself by its thickness, to the left of its line").clicked() {
                            self.viewer.section = Some(section.stepped(1.0));
                        }
                        if ui.button("Side view").on_hover_text("Look square at the section, without perspective").clicked() {
                            self.face_section(&section);
                        }
                        if let Some((_, name, cloud, _)) = selected.clone() {
                            if ui.add_enabled(idle, egui::Button::new("As a layer")).on_hover_text("The points of the selected layer that lie in the section, as a layer of their own").on_disabled_hover_text("Wait for the running step to finish").clicked() {
                                self.jobs.push("Extracting a section", move || shapes::extract_section(&name, &cloud, &section));
                            }
                        }
                        if ui.button("Clear").on_hover_text("Show the whole scene again").clicked() {
                            self.viewer.section = None;
                            self.tools.section_start = None;
                        }
                        ui.colored_label(HINT, format!("{:.2} m long; two more clicks place another", section.length()));
                    }
                    None => {
                        ui.colored_label(HINT, format!("Click the {} end of the section line; from above (Top) it falls where it is seen.", if self.tools.section_start.is_none() { "first" } else { "second" }));
                    }
                }
            }
            ViewTool::Tiling => {
                let grid = &mut self.tools.tiles;
                ui.label("size");
                ui.add(egui::DragValue::new(&mut grid.size).range(0.5..=100_000.0).speed(0.5).max_decimals(2).suffix(" m")).on_hover_text("Edge of a tile. The grid stands on whole multiples of it, so the tiles of two clouds are the same tiles");
                ui.label("buffer");
                ui.add(egui::DragValue::new(&mut grid.buffer).range(0.0..=grid.size * 0.99).speed(0.1).max_decimals(2).suffix(" m")).on_hover_text("Each tile also takes the points within this distance of it, marked 1 in a buffer attribute, so that what is computed near its edge has its neighbours; 0 for none");
                let grid = *grid;
                let Some((_, name, cloud, bounds)) = selected else {
                    ui.colored_label(HINT, "Select a layer to tile.");
                    return;
                };
                let count = bounds.map(|(lo, hi)| grid.span(lo, hi)).map(|(x, y)| ((x.1 - x.0 + 1) as usize, (y.1 - y.0 + 1) as usize));
                let many = count.is_some_and(|(nx, ny)| nx * ny > shapes::MAX_TILE_LAYERS);
                if ui.add_enabled(idle && !many, egui::Button::new("As layers")).on_hover_text("Cut the selected layer into its tiles, each a layer").on_disabled_hover_text(if many { "Too many tiles for layers: write them to files, or take larger tiles" } else { "Wait for the running step to finish" }).clicked() {
                    let (name, cloud) = (name.clone(), cloud.clone());
                    self.jobs.push("Cutting into tiles", move || shapes::tile_layers(&name, &cloud, &grid));
                }
                if ui.add_enabled(idle, egui::Button::new("Write files…")).on_hover_text("Cut the selected layer into its tiles and write each to a folder as <x>_<y>.laz, named by its lower left corner").on_disabled_hover_text("Wait for the running step to finish").clicked() {
                    if let Some(dir) = rfd::FileDialog::new().pick_folder() {
                        self.jobs.push("Writing tiles", move || shapes::write_tiles(&name, &cloud, &grid, &dir));
                    }
                }
                if let Some((nx, ny)) = count {
                    ui.colored_label(HINT, format!("{nx} × {ny} tiles over the layer"));
                }
            }
        }
    }

    /// Where a click in the view lands in the clouds' frame: on the point
    /// under it, or else on the level of the last place clicked (the level
    /// of the centre of rotation for a first click).
    pub(super) fn world_at(&self, at: [f32; 2], size: [f32; 2]) -> Option<[f64; 3]> {
        if let Some(p) = self.viewer.pick(at, size, 8.0) {
            return Some(p.point);
        }
        let o = self.viewer.origin.unwrap_or([0.0; 3]);
        let level = self.tools.ring.last().or(self.tools.section_start.as_ref()).map_or(self.viewer.camera.target[2], |p| (p[2] - o[2]) as f32);
        self.viewer.camera.on_plane(at, size, level).map(|p| [p[0] as f64 + o[0], p[1] as f64 + o[1], p[2] as f64 + o[2]])
    }

    /// Keep the polygon being drawn, in the layer chosen or a new one.
    pub(super) fn finish_polygon(&mut self) {
        if self.tools.ring.len() < 3 {
            self.note(false, "A polygon needs three corners: click in the view to place them".into());
            return;
        }
        let id = match self.tools.chosen.filter(|id| self.viewer.shape_layer(*id).is_some()) {
            Some(id) => id,
            None => {
                let name = (1..).map(|k| format!("Polygons {k}")).find(|n| self.viewer.shapes.iter().all(|s| s.name != *n)).expect("some number is free");
                self.viewer.add_shapes(name)
            }
        };
        self.tools.chosen = Some(id);
        let outline = Outline { exterior: std::mem::take(&mut self.tools.ring), holes: Vec::new() };
        let (area, perimeter) = (outline.area(), outline.perimeter());
        if let Some(layer) = self.viewer.shape_layer_mut(id) {
            layer.polygons.push(outline);
            layer.visible = true;
            let text = format!("{}: polygon {} of {:.2} m², {:.2} m round", layer.name, layer.polygons.len(), area, perimeter);
            self.note(false, text);
        }
    }

    /// Read polygons from a file into a layer of their own.
    fn import_polygons(&mut self) {
        let Some(path) = rfd::FileDialog::new().add_filter("Polygons", &["shp", "geojson", "json"]).pick_file() else { return };
        self.open_polygons(&path);
    }

    /// Read the polygons of a file into a layer of their own, drawn at the
    /// foot of the selected layer.
    pub(super) fn open_polygons(&mut self, path: &std::path::Path) {
        let level = self.selected_layer().and_then(|l| l.bounds).map_or(0.0, |(lo, _)| lo[2]);
        match shapes::read(path, level) {
            Ok(polygons) => {
                let id = self.viewer.add_shapes(crate::ops::file_name(path));
                let n = polygons.len();
                if let Some(layer) = self.viewer.shape_layer_mut(id) {
                    layer.polygons = polygons;
                    layer.path = Some(path.to_path_buf());
                }
                self.tools.chosen = Some(id);
                self.note(false, format!("Read {n} polygons from {}", path.display()));
            }
            Err(e) => self.note(true, e),
        }
    }

    /// Turn the camera square to a section, without perspective.
    fn face_section(&mut self, section: &Section) {
        let (c, n) = (section.centre(), section.across());
        let cam = &mut self.viewer.camera;
        let level = cam.target[2];
        // The eye stands on the side the section's normal points to.
        cam.yaw = (n[1] as f32).atan2(n[0] as f32);
        cam.pitch = 0.0;
        cam.ortho = true;
        let o = self.viewer.origin.unwrap_or([0.0; 3]);
        cam.target = [(c[0] - o[0]) as f32, (c[1] - o[1]) as f32, level];
        cam.distance = cam.distance.max(section.length() as f32 * 0.5 / (cam.fov * 0.5).tan());
    }

    /// What the tool in hand does with a click in the view and with the keys.
    pub(super) fn tool_input(&mut self, ui: &egui::Ui, response: &egui::Response, rect: Rect) {
        let size = [rect.width().max(1.0), rect.height().max(1.0)];
        let at = response.interact_pointer_pos().map(|pos| [pos.x - rect.left(), pos.y - rect.top()]);
        let keys = !ui.ctx().text_edit_focused();
        let (enter, backspace, escape) = ui.input(|i| (i.key_pressed(egui::Key::Enter), i.key_pressed(egui::Key::Backspace), i.key_pressed(egui::Key::Escape)));
        let clicked = response.clicked() && !response.double_clicked();
        match self.tools.tool {
            ViewTool::Polygon => {
                if keys && backspace {
                    self.tools.ring.pop();
                }
                if keys && escape {
                    // The polygon under way first, then the tool.
                    if self.tools.ring.is_empty() {
                        self.take_tool(ViewTool::Navigate);
                    } else {
                        self.tools.ring.clear();
                    }
                }
                if clicked {
                    if let Some(p) = at.and_then(|at| self.world_at(at, size)) {
                        self.tools.ring.push(p);
                    }
                }
                if (response.double_clicked() || (keys && enter)) && self.tools.ring.len() >= 3 {
                    self.finish_polygon();
                }
            }
            ViewTool::Section => {
                if keys && escape {
                    if self.tools.section_start.take().is_none() {
                        self.take_tool(ViewTool::Navigate);
                    }
                }
                if clicked {
                    if let Some(p) = at.and_then(|at| self.world_at(at, size)) {
                        match self.tools.section_start.take() {
                            Some(a) if (a[0] - p[0]).hypot(a[1] - p[1]) > 1e-3 => self.viewer.section = Some(Section { a: [a[0], a[1]], b: [p[0], p[1]], thickness: self.tools.thickness }),
                            Some(a) => self.tools.section_start = Some(a),
                            None => self.tools.section_start = Some(p),
                        }
                    }
                }
            }
            ViewTool::Measure => {
                if keys && escape {
                    if self.measure.is_empty() {
                        self.take_tool(ViewTool::Navigate);
                    } else {
                        self.measure.clear();
                    }
                }
                // A distance is measured between points, whatever is drawn over them.
                if clicked {
                    if let Some(p) = at.and_then(|at| self.viewer.pick(at, size, 8.0)) {
                        if self.measure.len() >= 2 {
                            self.measure.clear();
                        }
                        self.measure.push(p.point);
                    }
                }
            }
            ViewTool::Pick => {
                if keys && escape {
                    if self.pick.take().is_none() {
                        self.take_tool(ViewTool::Navigate);
                    }
                }
                if response.double_clicked() {
                    self.turn_about(at, size);
                } else if clicked {
                    let target = at.and_then(|at| self.viewer.pick_any(at, size, 8.0));
                    self.click_target(target);
                }
            }
            ViewTool::Navigate | ViewTool::Box | ViewTool::Tiling => {
                if keys && escape && self.tools.tool != ViewTool::Navigate {
                    self.take_tool(ViewTool::Navigate);
                }
                if response.clicked() {
                    match at.and_then(|at| self.viewer.pick_any(at, size, 8.0)) {
                        // A point is turned about and no more.
                        Some(Target::Point(p)) => self.viewer.camera.target = self.viewer.local(p.point),
                        // What is drawn over the points is selected.
                        Some(other) => self.click_target(Some(other)),
                        None => {}
                    }
                }
            }
        }
    }

    /// Make the point under the pointer the centre the view turns about.
    fn turn_about(&mut self, at: Option<[f32; 2]>, size: [f32; 2]) {
        if let Some(p) = at.and_then(|at| self.viewer.pick(at, size, 8.0)) {
            self.viewer.camera.target = self.viewer.local(p.point);
        }
    }

    /// What the tools draw over the scene: the polygons, the one being
    /// drawn, the section and the grid of tiles.
    pub(super) fn tool_overlays(&self, painter: &egui::Painter, rect: Rect, pointer: Option<Pos2>) {
        let size = [rect.width().max(1.0), rect.height().max(1.0)];
        let cam = &self.viewer.camera;
        let screen = |p: [f64; 3]| cam.to_screen(self.viewer.local(p), size).map(|(px, _)| Pos2::new(rect.left() + px[0], rect.top() + px[1]));
        let dark = Stroke::new(3.0, Color32::from_black_alpha(150));
        // A line between two places, where both are in front of the eye.
        let line = |a: [f64; 3], b: [f64; 3], stroke: Stroke| {
            if let (Some(p), Some(q)) = (screen(a), screen(b)) {
                painter.line_segment([p, q], dark);
                painter.line_segment([p, q], stroke);
            }
        };
        let closed = |ring: &[[f64; 3]], stroke: Stroke| {
            for k in 0..ring.len() {
                line(ring[k], ring[(k + 1) % ring.len()], stroke);
            }
        };

        for layer in self.viewer.shapes.iter().filter(|l| l.visible) {
            let chosen = self.tools.chosen == Some(layer.id);
            let colour = Color32::from_rgb(layer.colour[0], layer.colour[1], layer.colour[2]);
            for outline in &layer.polygons {
                closed(&outline.exterior, Stroke::new(if chosen { 2.5 } else { 1.5 }, colour));
                for hole in &outline.holes {
                    closed(hole, Stroke::new(1.0, colour));
                }
            }
        }

        let bright = Color32::from_rgb(255, 235, 120);
        let on_pointer = pointer.filter(|p| rect.contains(*p)).and_then(|p| self.world_at([p.x - rect.left(), p.y - rect.top()], size));
        if self.tools.tool == ViewTool::Polygon && !self.tools.ring.is_empty() {
            let ring = &self.tools.ring;
            for pair in ring.windows(2) {
                line(pair[0], pair[1], Stroke::new(1.5, bright));
            }
            // To the pointer and back to the first corner: the polygon as it would close now.
            if let Some(p) = on_pointer {
                line(ring[ring.len() - 1], p, Stroke::new(1.0, bright));
                if ring.len() >= 2 {
                    line(p, ring[0], Stroke::new(1.0, bright.gamma_multiply(0.5)));
                }
            }
            for p in ring.iter().filter_map(|p| screen(*p)) {
                painter.circle_filled(p, 4.5, Color32::from_black_alpha(200));
                painter.circle_filled(p, 3.0, bright);
            }
        }

        // The section: its outline on the level of the centre of rotation, and its line.
        let level = self.viewer.origin.map_or(0.0, |o| o[2]) + cam.target[2] as f64;
        if let Some(section) = &self.viewer.section {
            let colour = Color32::from_rgb(120, 220, 255);
            let corners = section.corners().map(|c| [c[0], c[1], level]);
            closed(&corners, Stroke::new(1.5, colour));
            line([section.a[0], section.a[1], level], [section.b[0], section.b[1], level], Stroke::new(1.0, colour.gamma_multiply(0.6)));
        }
        if let (ViewTool::Section, Some(a)) = (self.tools.tool, self.tools.section_start) {
            if let Some(p) = on_pointer {
                line(a, [p[0], p[1], a[2]], Stroke::new(1.5, bright));
            }
            if let Some(p) = screen(a) {
                painter.circle_filled(p, 4.5, Color32::from_black_alpha(200));
                painter.circle_filled(p, 3.0, bright);
            }
        }

        // The grid of tiles over the selected layer, at its foot.
        if self.tools.tool == ViewTool::Tiling {
            if let Some((lo, hi)) = self.selected_layer().and_then(|l| l.bounds) {
                let grid = self.tools.tiles;
                let ((x0, x1), (y0, y1)) = grid.span(lo, hi);
                let colour = Color32::from_rgb(255, 170, 90);
                let (west, south) = (x0 as f64 * grid.size, y0 as f64 * grid.size);
                let (east, north) = ((x1 + 1) as f64 * grid.size, (y1 + 1) as f64 * grid.size);
                // The lines of the grid while they can be told apart; its outline beyond that.
                let few = (x1 - x0 + y1 - y0 + 2) <= 400;
                for x in (x0..=x1 + 1).filter(|x| few || *x == x0 || *x == x1 + 1) {
                    line([x as f64 * grid.size, south, lo[2]], [x as f64 * grid.size, north, lo[2]], Stroke::new(1.0, colour));
                }
                for y in (y0..=y1 + 1).filter(|y| few || *y == y0 || *y == y1 + 1) {
                    line([west, y as f64 * grid.size, lo[2]], [east, y as f64 * grid.size, lo[2]], Stroke::new(1.0, colour));
                }
            }
        }
    }

    /// The layers of polygons, listed under the clouds.
    pub(super) fn shapes_panel(&mut self, ui: &mut egui::Ui) {
        if self.viewer.shapes.is_empty() {
            return;
        }
        ui.add_space(8.0);
        ui.heading("Polygons");
        let (mut remove, mut zoom) = (None, None);
        for layer in &mut self.viewer.shapes {
            ui.horizontal(|ui| {
                ui.checkbox(&mut layer.visible, "");
                let colour = Color32::from_rgb(layer.colour[0], layer.colour[1], layer.colour[2]);
                let (dot, _) = ui.allocate_exact_size(egui::vec2(10.0, 10.0), egui::Sense::hover());
                ui.painter().rect_filled(dot, 2.0, colour);
                let label = format!("{}  ({})", layer.name, layer.polygons.len());
                let tip = format!("{} polygons, {:.2} m² in all{}\nNew polygons join the layer that is chosen. Double-click to fit the view to it", layer.polygons.len(), layer.area(), layer.path.as_ref().map_or(String::new(), |p| format!("\n{}", p.display())));
                let r = ui.selectable_label(self.tools.chosen == Some(layer.id), label).on_hover_text(tip);
                if r.clicked() {
                    self.tools.chosen = Some(layer.id);
                }
                if r.double_clicked() {
                    zoom = layer.bounds();
                }
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if ui.small_button("×").on_hover_text("Remove this layer of polygons").clicked() {
                        remove = Some(layer.id);
                    }
                });
            });
        }
        if let Some((lo, hi)) = zoom {
            // A flat layer still has an extent to frame.
            let pad = 0.05 * ((hi[0] - lo[0]).max(hi[1] - lo[1])).max(1.0);
            self.viewer.camera.fit(self.viewer.local([lo[0] - pad, lo[1] - pad, lo[2]]), self.viewer.local([hi[0] + pad, hi[1] + pad, hi[2]]));
        }
        if let Some(id) = remove {
            self.viewer.shapes.retain(|s| s.id != id);
            if self.tools.chosen == Some(id) {
                self.tools.chosen = None;
            }
        }
        let Some(layer) = self.tools.chosen.and_then(|id| self.viewer.shape_layer(id)).cloned() else { return };
        ui.horizontal(|ui| {
            ui.add_space(18.0);
            let cloud = self.selected_layer().map(|l| (l.name.clone(), l.cloud.clone()));
            let ready = cloud.is_some() && !layer.polygons.is_empty() && !self.jobs.busy();
            if ui.add_enabled(ready, egui::Button::new("Crop the cloud").small()).on_hover_text("Keep the points of the selected point layer that lie within these polygons on the map, as a new layer").on_disabled_hover_text("Needs a selected point layer, a polygon, and no step running").clicked() {
                if let Some((name, cloud)) = cloud {
                    let (polygons, of, outside) = (layer.polygons.clone(), layer.name.clone(), self.tools.outside);
                    self.jobs.push("Cropping to polygons", move || shapes::crop(&name, &cloud, &polygons, &of, outside));
                }
            }
            ui.checkbox(&mut self.tools.outside, "outside").on_hover_text("Keep what lies outside the polygons instead");
            if ui.add_enabled(!layer.polygons.is_empty(), egui::Button::new("Export…").small()).on_hover_text("Write the polygons as GeoJSON, the heights of their corners as the third coordinate").clicked() {
                if let Some(path) = rfd::FileDialog::new().set_file_name(format!("{}.geojson", layer.name)).add_filter("GeoJSON", &["geojson"]).save_file() {
                    let id = layer.id;
                    match shapes::export(&layer, &path) {
                        Ok(_) => {
                            self.note(false, format!("Wrote {} polygons to {}", layer.polygons.len(), path.display()));
                            if let Some(l) = self.viewer.shape_layer_mut(id) {
                                l.path = Some(path);
                            }
                        }
                        Err(e) => self.note(true, e),
                    }
                }
            }
        });
    }
}

#[cfg(test)]
mod tests {
    use super::super::tests::{act, click, headless_app, settle};
    use super::*;
    use crate::ops;

    fn key(key: egui::Key) -> egui::Event {
        egui::Event::Key { key, physical_key: None, pressed: true, repeat: false, modifiers: Default::default() }
    }

    /// The synthetic plot seen from straight above without perspective, and
    /// the place in the window of a fraction of the view.
    fn plot_from_above() -> Option<(App, egui::Context, u64)> {
        let (mut app, ctx) = headless_app()?;
        app.jobs.push("Synthetic plot", ops::synthetic_plot);
        settle(&mut app, &ctx);
        let id = app.selected.expect("the plot is selected");
        app.viewer.camera.ortho = true;
        app.viewer.camera.top();
        app.viewer.fit();
        settle(&mut app, &ctx);
        Some((app, ctx, id))
    }

    /// A click at a fraction of the view.
    fn press(app: &mut App, ctx: &egui::Context, fx: f32, fy: f32) {
        let pos = at(app, fx, fy);
        act(app, ctx, click(pos));
    }

    fn at(app: &App, fx: f32, fy: f32) -> Pos2 {
        let view = app.view_rect;
        Pos2::new(view.left() + fx * view.width(), view.top() + fy * view.height())
    }

    #[test]
    fn a_click_turns_the_view_about_a_point_and_the_point_tool_shows_it() {
        let Some((mut app, ctx, id)) = plot_from_above() else { return };
        assert_eq!(app.tools.tool, ViewTool::Navigate);
        // With no tool in hand a click on a point makes it the centre of rotation, and no more.
        let before = app.viewer.camera.target;
        press(&mut app, &ctx, 0.3, 0.4);
        let turned = app.viewer.camera.target;
        assert!(turned != before, "the view turns about the point clicked");
        assert!(app.pick.is_none() && app.measure.is_empty(), "nothing is shown of the point");
        assert!(app.viewer.layer(id).unwrap().selected_tree.is_none());
        // The point lies under the pointer: seen from above, the centre moved there on the map.
        let size = [app.view_rect.width(), app.view_rect.height()];
        let (px, _) = app.viewer.camera.to_screen(turned, size).unwrap();
        assert!((px[0] - 0.5 * size[0]).abs() < 1.0 && (px[1] - 0.5 * size[1]).abs() < 1.0, "the point clicked is now the middle of the view: {px:?}");

        // With the point tool the same click shows the point and leaves the view alone.
        app.take_tool(ViewTool::Pick);
        press(&mut app, &ctx, 0.6, 0.55);
        let pick = app.pick.clone().expect("the point is shown");
        assert_eq!((pick.layer, app.viewer.camera.target), (id, turned));
        assert_eq!(app.viewer.layer(id).unwrap().cloud.xyz[pick.index], pick.point);
        // Escape puts the point away, and again the tool; taking another tool puts the point away too.
        act(&mut app, &ctx, vec![key(egui::Key::Escape)]);
        assert!(app.pick.is_none() && app.tools.tool == ViewTool::Pick);
        act(&mut app, &ctx, vec![key(egui::Key::Escape)]);
        assert_eq!(app.tools.tool, ViewTool::Navigate);
        app.take_tool(ViewTool::Pick);
        press(&mut app, &ctx, 0.6, 0.55);
        assert!(app.pick.is_some());
        app.take_tool(ViewTool::Measure);
        assert!(app.pick.is_none());

        // Two clicks with the measure tool are a distance; a third begins another.
        press(&mut app, &ctx, 0.4, 0.5);
        press(&mut app, &ctx, 0.6, 0.5);
        assert_eq!(app.measure.len(), 2);
        let (a, b) = (app.measure[0], app.measure[1]);
        assert!((b[0] - a[0]).abs() > 1.0 && (b[1] - a[1]).abs() < 1.0, "across the view from above is along x: {a:?} to {b:?}");
        assert_eq!(app.viewer.camera.target, turned, "measuring does not turn the view");
        press(&mut app, &ctx, 0.55, 0.52);
        assert_eq!(app.measure.len(), 1);
        app.take_tool(ViewTool::Navigate);
        assert!(app.measure.is_empty());
        assert!(app.log.iter().all(|(error, _)| !error), "{:?}", app.log);
    }

    #[test]
    fn polygons_are_drawn_into_a_layer_and_cropped_to() {
        let Some((mut app, ctx, id)) = plot_from_above() else { return };
        let n = app.viewer.layer(id).unwrap().cloud.len();
        app.take_tool(ViewTool::Polygon);
        let camera = app.viewer.camera.clone();
        // Four corners, one taken back and placed again, closed with Enter.
        for corner in [(0.35, 0.3), (0.65, 0.3), (0.65, 0.7), (0.5, 0.9)] {
            press(&mut app, &ctx, corner.0, corner.1);
        }
        assert_eq!(app.tools.ring.len(), 4);
        act(&mut app, &ctx, vec![key(egui::Key::Backspace)]);
        press(&mut app, &ctx, 0.35, 0.7);
        assert!(app.viewer.shapes.is_empty() && app.tools.ring.len() == 4);
        act(&mut app, &ctx, vec![key(egui::Key::Enter)]);
        assert_eq!(app.viewer.camera, camera, "placing corners does not turn the view");
        let [layer] = app.viewer.shapes.clone().try_into().unwrap_or_else(|_| panic!("the polygon made a layer: {:?}", app.log.last()));
        let layer: shapes::ShapeLayer = layer;
        assert_eq!((layer.name.as_str(), layer.polygons.len(), app.tools.chosen), ("Polygons 1", 1, Some(layer.id)));
        // A rectangle on the map, three tenths of the view wide and four tenths high.
        let scale = app.viewer.camera.span() as f64 / app.view_rect.height() as f64;
        let (w, h) = (0.3 * app.view_rect.width() as f64 * scale, 0.4 * app.view_rect.height() as f64 * scale);
        assert!((layer.polygons[0].area() - w * h).abs() < 0.02 * w * h, "{} m² drawn, {} m² on screen", layer.polygons[0].area(), w * h);
        assert!(app.tools.ring.is_empty() && app.tools.tool == ViewTool::Polygon, "the tool stays in hand for the next polygon");

        // A second polygon joins the same layer; one of two corners is not kept.
        for corner in [(0.1, 0.1), (0.2, 0.1), (0.15, 0.2)] {
            press(&mut app, &ctx, corner.0, corner.1);
        }
        act(&mut app, &ctx, vec![key(egui::Key::Enter)]);
        press(&mut app, &ctx, 0.8, 0.8);
        press(&mut app, &ctx, 0.9, 0.8);
        act(&mut app, &ctx, vec![key(egui::Key::Enter)]);
        assert_eq!((app.viewer.shapes.len(), app.viewer.shapes[0].polygons.len(), app.tools.ring.len()), (1, 2, 2));
        // Escape drops the corners placed, and again puts the tool away.
        act(&mut app, &ctx, vec![key(egui::Key::Escape)]);
        assert!(app.tools.ring.is_empty() && app.tools.tool == ViewTool::Polygon);
        act(&mut app, &ctx, vec![key(egui::Key::Escape)]);
        assert_eq!(app.tools.tool, ViewTool::Navigate);

        // The cloud cropped to the first polygon holds what lies within it on the map.
        let first = app.viewer.shapes[0].polygons[0].clone();
        let (lo, hi) = ring_bounds(&first.exterior);
        let (name, cloud) = (app.viewer.layer(id).unwrap().name.clone(), app.viewer.layer(id).unwrap().cloud.clone());
        app.jobs.push("Cropping to polygons", move || shapes::crop(&name, &cloud, &[first], "Polygons 1", false));
        settle(&mut app, &ctx);
        let cropped = app.selected_layer().unwrap();
        assert!(cropped.name.contains("Polygons 1") && cropped.cloud.len() > 1000 && cropped.cloud.len() < 3 * n / 4, "{}: {} of {n}", cropped.name, cropped.cloud.len());
        assert!(cropped.cloud.xyz.iter().all(|p| p[0] >= lo[0] && p[0] <= hi[0] && p[1] >= lo[1] && p[1] <= hi[1]));
        assert!(app.log.iter().all(|(error, _)| !error), "{:?}", app.log);
    }

    fn ring_bounds(ring: &[[f64; 3]]) -> ([f64; 2], [f64; 2]) {
        ring.iter().fold(([f64::INFINITY; 2], [f64::NEG_INFINITY; 2]), |(lo, hi), p| ([lo[0].min(p[0]), lo[1].min(p[1])], [hi[0].max(p[0]), hi[1].max(p[1])]))
    }

    #[test]
    fn a_section_leaves_a_slab_in_view_and_the_other_tools_lay_out() {
        let Some((mut app, ctx, id)) = plot_from_above() else { return };
        let n = app.viewer.layer(id).unwrap().cloud.len();
        app.take_tool(ViewTool::Section);
        app.tools.thickness = 2.0;
        press(&mut app, &ctx, 0.3, 0.5);
        assert!(app.viewer.section.is_none() && app.tools.section_start.is_some());
        press(&mut app, &ctx, 0.7, 0.5);
        let section = app.viewer.section.expect("two clicks place a section");
        assert!(app.tools.section_start.is_none() && section.thickness == 2.0);
        assert!((section.a[1] - section.b[1]).abs() < 0.5 && section.length() > 5.0, "a level line across the view runs along x: {section:?}");
        settle(&mut app, &ctx);

        // What the section leaves out is not picked; what it holds is.
        let size = [app.view_rect.width(), app.view_rect.height()];
        let local = |app: &App, fx: f32, fy: f32| [fx * size[0], fy * size[1]];
        assert!(app.viewer.pick(local(&app, 0.5, 0.2), size, 8.0).is_none(), "away from the line nothing is in view");
        let hit = app.viewer.pick(local(&app, 0.5, 0.5), size, 8.0).expect("on the line the points are in view");
        assert!(section.holds(hit.point));
        // Stepped across by its thickness, it holds the next slab and none of the same points.
        app.viewer.section = Some(section.stepped(1.0));
        assert!(!app.viewer.section.unwrap().holds(hit.point) || (hit.point[1] - section.centre()[1]).abs() == 1.0);
        app.viewer.section = Some(section);

        // Its points as a layer of their own.
        let (name, cloud) = (app.viewer.layer(id).unwrap().name.clone(), app.viewer.layer(id).unwrap().cloud.clone());
        app.jobs.push("Extracting a section", move || shapes::extract_section(&name, &cloud, &section));
        settle(&mut app, &ctx);
        let slab = app.selected_layer().unwrap();
        assert!(slab.name.ends_with("(section)") && slab.cloud.len() > 100 && slab.cloud.len() < n / 3, "{} of {n}", slab.cloud.len());
        assert!(slab.cloud.xyz.iter().all(|p| section.holds(*p)));
        // The side view looks square at it.
        app.face_section(&section);
        let (_, _, forward) = app.viewer.camera.axes();
        let across = section.across();
        assert!((forward[0] as f64 + across[0]).abs() < 1e-5 && (forward[1] as f64 + across[1]).abs() < 1e-5 && forward[2].abs() < 1e-6 && app.viewer.camera.ortho);

        // Every tool lays out its options and what it draws, the grid of tiles and the box among them.
        app.selected = Some(id);
        for tool in ViewTool::ALL {
            app.take_tool(tool);
            settle(&mut app, &ctx);
            assert_eq!(app.tools.tool, tool);
        }
        app.take_tool(ViewTool::Box);
        assert!(matches!(app.crop, Some(crop::Tool { shape: crop::Shape::Box { .. }, .. })));
        // The crop puts the box away, and the tool with it.
        app.apply_crop();
        settle(&mut app, &ctx);
        assert!(app.crop.is_none() && app.tools.tool == ViewTool::Navigate);
        assert!(app.selected_layer().unwrap().name.contains("box"));
        // The grid cut into layers: every point of the plot in one of them.
        app.selected = Some(id);
        let grid = Tiling { size: 15.0, buffer: 0.0 };
        let (name, cloud) = (app.viewer.layer(id).unwrap().name.clone(), app.viewer.layer(id).unwrap().cloud.clone());
        let before = app.viewer.layers.len();
        app.jobs.push("Cutting into tiles", move || shapes::tile_layers(&name, &cloud, &grid));
        settle(&mut app, &ctx);
        let tiles = &app.viewer.layers[before..];
        assert!(tiles.len() >= 4 && tiles.iter().map(|l| l.cloud.len()).sum::<usize>() == n, "{} tiles", tiles.len());
        // While the segmentation is edited the tools of the view are put down.
        app.selected = Some(id);
        app.take_tool(ViewTool::Measure);
        app.start_editing(id);
        assert_eq!(app.tools.tool, ViewTool::Navigate);
        app.take_tool(ViewTool::Polygon);
        assert_eq!(app.tools.tool, ViewTool::Navigate, "no tool is taken while the editor has the pointer");
        settle(&mut app, &ctx);
        app.finish_editing();
        assert!(app.log.iter().all(|(error, _)| !error), "{:?}", app.log);
    }
}
