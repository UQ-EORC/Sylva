// Sylva: LiDAR processing for forest ecology and remote sensing research.
// Copyright (C) 2026 Tim Devereux, The University of Queensland.
// Free software under the GNU General Public License v3.0 or later;
// see the LICENSE file. There is no warranty, to the extent permitted by law.
//! What makes the window easier to find one's way in: the welcome shown
//! while nothing is open, the buttons and scale bar over the view, the
//! banner of a failed step, the questions asked before unsaved work is
//! thrown away, the keyboard shortcuts and the list of controls.

use eframe::egui::{self, Color32, Pos2, Rect, Stroke};

use super::{App, CLOUD_EXTENSIONS};
use crate::ops;

/// Something that would throw unsaved work away, waiting for a yes or no.
#[derive(Debug, Clone, PartialEq)]
pub enum Confirm {
    /// Another survey in the coregistration workspace, in the place of one that was worked on.
    ReplaceSurvey,
    RemoveLayer(u64),
    Quit,
    /// Open this project in the place of a session that holds unsaved work.
    OpenProject(std::path::PathBuf),
    /// Run steps that make the trees of a layer anew, discarding what is listed.
    ReplaceTrees { layer: u64, steps: Vec<super::Next>, lost: Vec<String> },
}

/// The longest round length (1, 2 or 5 times a power of ten) not above `max`.
pub fn round_length(max: f64) -> f64 {
    if !(max.is_finite() && max > 0.0) {
        return 1.0;
    }
    let power = 10f64.powf(max.log10().floor());
    let m = max / power;
    power * if m >= 5.0 { 5.0 } else if m >= 2.0 { 2.0 } else { 1.0 }
}

/// A length in metres, in the unit that reads best.
pub fn length_label(metres: f64) -> String {
    if metres >= 1000.0 {
        format!("{} km", metres / 1000.0)
    } else if metres >= 1.0 {
        format!("{metres} m")
    } else if metres >= 0.01 {
        format!("{} cm", (metres * 100.0).round())
    } else {
        format!("{} mm", (metres * 1000.0 * 100.0).round() / 100.0)
    }
}

const CONTROLS: [(&str, &[(&str, &str)]); 5] = [
    (
        "The view",
        &[
            ("Drag", "turn the view about the pivot"),
            ("Right-drag, middle-drag, Shift-drag", "slide the view"),
            ("Scroll, pinch", "zoom"),
            ("Click a point", "make it the centre the view turns about"),
            ("Click a point with the Point tool", "show its coordinates and attributes; select its tree"),
            ("Click a stem or a structure model", "select its tree, in the view and in the table"),
            ("Click a leaf, a scan position, the terrain net", "select that product of its layer"),
            ("F", "fit everything"),
            ("T", "look straight down"),
            ("Esc", "put away what the tool in hand has under way; again, the tool"),
            ("Enter, Backspace", "with the Polygon tool: close the polygon, take back its last corner"),
        ],
    ),
    (
        "Files",
        &[
            ("Ctrl+O", "open point clouds"),
            ("Ctrl+S", "save the selected layer"),
            ("Ctrl+Shift+S", "save the project: the whole session in one file"),
            ("Drop files on the window", "open them"),
            ("Double-click a layer", "fit the view to it"),
            ("Delete", "delete what is selected: the tree, its structure model, or the product chosen in the layer list"),
            ("Ctrl+Z", "undo the last tree, structure model or product added or removed by hand"),
            ("Ctrl+Shift+Z, Ctrl+Y", "redo it"),
        ],
    ),
    (
        "Coregistering scans",
        &[
            ("Drag a handle", "move the scan in hand along an arrow, over the ground by the middle, or turn it by a ring (Shift: ten times finer)"),
            ("Arrows, Page up, Page down", "move it one step (Shift: a tenth of one)"),
            ("Q / E", "turn it one step about the vertical"),
            ("I", "fit it to the scans round it from where it stands"),
            ("Space, held", "take it out of sight"),
            ("N / B, double-click a scan", "take the next scan in hand, the one before, or that one"),
            ("P, then a click in each of two scans", "tie them together there"),
            ("Enter", "align the scan in hand by its tie points"),
            ("G", "back from tie points to moving"),
            ("V", "one view or two"),
            ("Esc", "forget the pick under way; again, the tool"),
            ("Ctrl+Z, Ctrl+Shift+Z", "undo, redo"),
        ],
    ),
    (
        "Editing the segmentation: tools",
        &[
            ("Q", "lasso (Shift adds to the selection)"),
            ("W", "lasso within the tree under review"),
            ("E", "cluster: click a connected patch; click again to grow it"),
            ("R / T", "tighten / loosen the cluster gap"),
            ("B", "invert the selection"),
            ("Esc", "back to turning the view; again, clear the selection"),
            ("F", "show or hide unassigned and noise points"),
            ("G / Shift+G", "hide / fade the other trees"),
            ("C", "cross section"),
            ("Shift+Q / Shift+C", "draw a section outline / turn it on or off"),
        ],
    ),
    (
        "Editing the segmentation: edits",
        &[
            ("Space", "mark the tree done and move to the next"),
            ("Z / V", "previous / next tree"),
            ("A", "add the selection to the tree under review"),
            ("1 to 5", "move the selection into a neighbouring tree"),
            ("S", "split the selection off as a new tree"),
            ("D", "unassign the selection, or the whole tree"),
            ("X, Delete", "mark the selection, or the whole tree, as noise"),
            ("Ctrl+Z / Ctrl+Shift+Z", "undo / redo"),
        ],
    ),
];

impl App {
    /// Ask for point clouds to open.
    pub(super) fn open_dialog(&mut self) {
        if let Some(paths) = rfd::FileDialog::new().add_filter("Point clouds", &CLOUD_EXTENSIONS).add_filter("Sylva project", &[crate::project::EXTENSION]).add_filter("All files", &["*"]).pick_files() {
            for p in paths {
                self.open(p);
            }
        }
    }

    /// Ask where to save the selected layer and save it there.
    pub(super) fn save_dialog(&mut self) {
        let Some((id, cloud, name, path)) = self.selected_layer().map(|l| (l.id, l.cloud.clone(), l.name.clone(), l.path.clone())) else { return };
        let stem = name.rsplit_once('.').map_or(name.as_str(), |s| s.0).to_string();
        let mut dialog = rfd::FileDialog::new().set_file_name(format!("{stem}.laz")).add_filter("LAS/LAZ", &["laz", "las"]).add_filter("PLY", &["ply"]).add_filter("Text", &["xyz", "txt", "csv"]);
        if let Some(dir) = path.as_deref().and_then(std::path::Path::parent) {
            dialog = dialog.set_directory(dir);
        }
        if let Some(path) = dialog.save_file() {
            self.jobs.push(format!("Saving {name}"), move || ops::save(id, &cloud, &path));
        }
    }

    /// The shortcuts that work wherever the pointer is.
    pub(super) fn shortcuts(&mut self, ctx: &egui::Context) {
        use egui::{Key, KeyboardShortcut, Modifiers};
        if ctx.input_mut(|i| i.consume_shortcut(&KeyboardShortcut::new(Modifiers::COMMAND, Key::O))) {
            self.open_dialog();
        }
        // The longer shortcut first: the shorter one matches it too.
        if ctx.input_mut(|i| i.consume_shortcut(&KeyboardShortcut::new(Modifiers::COMMAND | Modifiers::SHIFT, Key::S))) {
            self.save_project(false);
        } else if ctx.input_mut(|i| i.consume_shortcut(&KeyboardShortcut::new(Modifiers::COMMAND, Key::S))) {
            self.save_dialog();
        }
        // Stems added and deleted by hand; the segmentation editor has its own undo on the same keys.
        if self.editing.is_none() && !self.show_coreg && !ctx.egui_wants_keyboard_input() {
            if ctx.input_mut(|i| i.consume_key(Modifiers::NONE, Key::Delete)) {
                self.delete_selected();
            }
            let redo = ctx.input_mut(|i| i.consume_shortcut(&KeyboardShortcut::new(Modifiers::COMMAND | Modifiers::SHIFT, Key::Z)) || i.consume_shortcut(&KeyboardShortcut::new(Modifiers::COMMAND, Key::Y)));
            if redo {
                self.stem_history(false);
            } else if ctx.input_mut(|i| i.consume_shortcut(&KeyboardShortcut::new(Modifiers::COMMAND, Key::Z))) {
                self.stem_history(true);
            }
        }
    }

    /// Remove a layer and everything that pointed at it.
    pub(super) fn remove_layer(&mut self, id: u64) {
        if self.editing == Some(id) {
            self.editing = None;
            self.lasso.clear();
        }
        self.viewer.remove_layer(id);
        self.workflow.retain(|(l, _)| *l != id);
        if self.selected == Some(id) {
            self.selected = self.viewer.layers.last().map(|l| l.id);
            // Not a choice of the user's: what is running may still take the selection.
            self.selected_before = self.selected;
        }
        if self.pick.as_ref().is_some_and(|p| p.layer == id) {
            self.pick = None;
        }
    }

    /// Remove a layer, asking first if it holds work that was not saved.
    pub(super) fn ask_remove_layer(&mut self, id: u64) {
        if self.viewer.layer(id).is_some_and(|l| l.holds_unsaved()) {
            self.confirm = Some(Confirm::RemoveLayer(id));
        } else {
            self.remove_layer(id);
        }
    }

    /// The names of the layers that hold unsaved work.
    pub fn unsaved_layers(&self) -> Vec<String> {
        self.viewer.layers.iter().filter(|l| l.holds_unsaved()).map(|l| l.name.clone()).collect()
    }

    /// Each layer that holds unsaved work with what it holds, for the questions.
    fn unsaved_list(&self) -> String {
        self.viewer.layers.iter().filter(|l| l.holds_unsaved()).map(|l| format!("  {}: {}", l.name, l.unsaved_work().join(", "))).collect::<Vec<_>>().join("\n")
    }

    /// Closing the window with unsaved work asks first.
    pub(super) fn guard_close(&mut self, ctx: &egui::Context) {
        if ctx.input(|i| i.viewport().close_requested()) && !self.closing && (!self.unsaved_layers().is_empty() || self.coreg.bench.as_ref().is_some_and(|b| b.unsaved)) {
            ctx.send_viewport_cmd(egui::ViewportCommand::CancelClose);
            self.confirm = Some(Confirm::Quit);
        }
    }

    /// The question that stands in the way of throwing unsaved work away.
    pub(super) fn confirm_window(&mut self, ctx: &egui::Context) {
        let Some(confirm) = self.confirm.clone() else { return };
        let (title, text, yes) = match &confirm {
            Confirm::RemoveLayer(id) => {
                let Some(layer) = self.viewer.layer(*id) else {
                    self.confirm = None;
                    return;
                };
                ("Remove the layer?", format!("Removing {} discards what is in no file:\n{}", layer.name, layer.unsaved_work().iter().map(|w| format!("  {w}")).collect::<Vec<_>>().join("\n")), "Remove without saving")
            }
            Confirm::Quit => {
                let mut text = String::new();
                if !self.unsaved_layers().is_empty() {
                    text = format!("These layers hold results that are in no file. File > Save project keeps all of them.\n{}", self.unsaved_list());
                }
                if let Some(b) = self.coreg.bench.as_ref().filter(|b| b.unsaved) {
                    text.push_str(&format!("{}The scans of {} were moved, and neither merged nor their transforms saved.", if text.is_empty() { "" } else { "\n" }, b.label));
                }
                ("Quit Sylva?", text, "Quit without saving")
            }
            Confirm::ReplaceSurvey => ("Open another survey?", "The scans of the survey that is open were moved, and neither merged nor their transforms saved.".to_string(), "Open without saving"),
            Confirm::OpenProject(path) => ("Open the project?", format!("{} takes the place of what is open. These layers hold results that are in no file:\n{}", ops::file_name(path), self.unsaved_list()), "Open without saving"),
            Confirm::ReplaceTrees { layer, lost, .. } => {
                let name = self.viewer.layer(*layer).map_or("the layer", |l| l.name.as_str());
                ("Replace the trees?", format!("This makes the trees of {name} anew and discards:\n{}\nThis cannot be undone. To keep them, save the project under another name first.", lost.iter().map(|w| format!("  {w}")).collect::<Vec<_>>().join("\n")), "Replace the trees")
            }
        };
        let mut answer = None;
        let modal = egui::Modal::new(egui::Id::unique("confirm")).show(ctx, |ui| {
            ui.set_width(380.0);
            ui.heading(title);
            ui.add_space(4.0);
            ui.label(text);
            ui.add_space(10.0);
            ui.horizontal(|ui| {
                if ui.button("Cancel").clicked() {
                    answer = Some(false);
                }
                if ui.button(egui::RichText::new(yes).color(Color32::from_rgb(240, 130, 110))).clicked() {
                    answer = Some(true);
                }
            });
        });
        if modal.should_close() {
            answer = answer.or(Some(false));
        }
        match answer {
            Some(true) => {
                self.confirm = None;
                match confirm {
                    Confirm::RemoveLayer(id) => self.remove_layer(id),
                    Confirm::Quit => {
                        self.closing = true;
                        ctx.send_viewport_cmd(egui::ViewportCommand::Close);
                    }
                    Confirm::OpenProject(path) => self.load_project(path),
                    Confirm::ReplaceSurvey => {
                        if let Some(source) = self.coreg.waiting.take() {
                            self.take_survey(source);
                        }
                    }
                    Confirm::ReplaceTrees { layer, steps, .. } => self.run_steps(layer, steps),
                }
            }
            Some(false) => self.confirm = None,
            None => {}
        }
    }

    /// Shown in the view while nothing is open: where to begin.
    pub(super) fn welcome(&mut self, ui: &mut egui::Ui, rect: Rect) {
        let width = 300.0;
        let column = Rect::from_center_size(rect.center(), egui::vec2(width, 420.0));
        ui.scope_builder(egui::UiBuilder::new().max_rect(column).layout(egui::Layout::top_down(egui::Align::Center)), |ui| {
            ui.label(egui::RichText::new("Sylva").size(30.0).strong());
            ui.label(egui::RichText::new("Laser scanning of forests: view, process, measure").weak());
            ui.add_space(16.0);
            let size = egui::vec2(width, 32.0);
            if ui.add_sized(size, egui::Button::new("Open point clouds…").shortcut_text("Ctrl+O")).on_hover_text("LAS, LAZ, PLY, XYZ, CSV, PTS, RXP, RDBX; shots files open as pulses").clicked() {
                self.open_dialog();
            }
            if ui.add_sized(size, egui::Button::new("Open a project…")).on_hover_text("A session saved with File > Save project, as it was left").clicked() {
                self.open_project_dialog();
            }
            if ui.add_sized(size, egui::Button::new("Coregister the scans of a survey…")).on_hover_text("Register scan positions to one another and merge them").clicked() {
                self.open_coreg();
            }
            if ui.add_sized(size, egui::Button::new("Read RIEGL scans as pulses…")).on_hover_text("For gap probability, hemispherical images and ray-traced voxels").clicked() {
                self.show_rxp = true;
            }
            if ui.add_sized(size, egui::Button::new("Try it on a synthetic plot")).on_hover_text("A small simulated plot, to see what the tools do").clicked() {
                self.jobs.push("Synthetic plot", ops::synthetic_plot);
            }
            ui.add_space(12.0);
            ui.label(egui::RichText::new("or drop files anywhere on the window").weak());
            let recent: Vec<std::path::PathBuf> = self.recent.iter().filter(|p| p.exists()).take(5).cloned().collect();
            if !recent.is_empty() {
                ui.add_space(10.0);
                ui.label(egui::RichText::new("Opened lately").weak());
                for path in recent {
                    if ui.link(ops::file_name(&path)).on_hover_text(path.display().to_string()).clicked() {
                        self.open(path);
                    }
                }
            }
            if ui.link("Controls and keys").clicked() {
                self.show_controls = true;
            }
        });
    }

    /// Over the view while files are dragged over the window.
    pub(super) fn drop_hint(&self, ui: &egui::Ui, rect: Rect) {
        if ui.ctx().input(|i| i.raw.hovered_files.is_empty()) {
            return;
        }
        let painter = ui.painter_at(rect);
        painter.rect_filled(rect, 0.0, Color32::from_black_alpha(150));
        painter.rect_stroke(rect.shrink(12.0), 8.0, Stroke::new(2.0, Color32::from_rgb(110, 190, 255)), egui::StrokeKind::Inside);
        painter.text(rect.center(), egui::Align2::CENTER_CENTER, "Drop to open", egui::FontId::proportional(24.0), Color32::WHITE);
    }

    /// The buttons at the top left of the view: the usual directions to look from.
    pub(super) fn view_buttons(&mut self, ctx: &egui::Context, rect: Rect) {
        egui::Area::new(egui::Id::unique("view buttons")).order(egui::Order::Middle).fixed_pos(rect.left_top() + egui::vec2(8.0, 8.0)).show(ctx, |ui| {
            egui::Frame::NONE.fill(Color32::from_black_alpha(120)).corner_radius(4.0).inner_margin(3.0).show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 2.0;
                    let on_tree = self.editing.is_some();
                    if ui.small_button("Fit").on_hover_text(if on_tree { "Fit the tree under review" } else { "Fit everything (F)" }).clicked() {
                        if on_tree {
                            self.focus_current();
                        } else {
                            self.viewer.fit();
                        }
                    }
                    if ui.small_button("Top").on_hover_text("Look straight down, north up").clicked() {
                        self.viewer.camera.top();
                    }
                    for (name, yaw, tip) in [("S", 270.0, "Look from the south"), ("E", 0.0, "Look from the east"), ("N", 90.0, "Look from the north"), ("W", 180.0, "Look from the west")] {
                        if ui.small_button(name).on_hover_text(tip).clicked() {
                            self.viewer.camera.side(yaw);
                        }
                    }
                    if ui.small_button("3D").on_hover_text("An oblique view").clicked() {
                        let fresh = crate::camera::Camera::default();
                        (self.viewer.camera.yaw, self.viewer.camera.pitch) = (fresh.yaw, fresh.pitch);
                    }
                    let ortho = self.viewer.camera.ortho;
                    if ui.add(egui::Button::selectable(ortho, "Ortho").small()).on_hover_text("Orthographic projection: no perspective, so lengths compare across the view").clicked() {
                        self.viewer.camera.ortho = !ortho;
                    }
                });
            });
        });
    }

    /// A scale bar at the bottom of the view. In perspective a length on
    /// screen depends on depth, and the bar holds at the pivot.
    pub(super) fn scale_bar(&self, painter: &egui::Painter, rect: Rect) {
        let cam = &self.viewer.camera;
        let per_pixel = cam.span() as f64 / rect.height().max(1.0) as f64;
        let length = round_length(per_pixel * 140.0);
        let pixels = (length / per_pixel) as f32;
        if !(pixels.is_finite() && pixels > 8.0) {
            return;
        }
        let left = Pos2::new(rect.left() + 100.0, rect.bottom() - 22.0);
        let right = left + egui::vec2(pixels, 0.0);
        for (stroke, grow) in [(Stroke::new(4.0, Color32::from_black_alpha(160)), 1.0), (Stroke::new(1.5, Color32::WHITE), 0.0)] {
            painter.line_segment([left - egui::vec2(grow, 0.0), right + egui::vec2(grow, 0.0)], stroke);
            for end in [left, right] {
                painter.line_segment([end - egui::vec2(0.0, 5.0 + grow), end + egui::vec2(0.0, 5.0 + grow)], stroke);
            }
        }
        let label = if cam.ortho { length_label(length) } else { format!("{} at the pivot", length_label(length)) };
        let at = Pos2::new(0.5 * (left.x + right.x), left.y - 7.0);
        let font = egui::FontId::proportional(12.0);
        for o in [egui::vec2(1.0, 1.0), egui::vec2(-1.0, 1.0), egui::vec2(1.0, -1.0), egui::vec2(-1.0, -1.0)] {
            painter.text(at + o, egui::Align2::CENTER_BOTTOM, &label, font.clone(), Color32::from_black_alpha(200));
        }
        painter.text(at, egui::Align2::CENTER_BOTTOM, label, font, Color32::WHITE);
    }

    /// The step that is running, named over the view where it is seen.
    pub(super) fn busy_chip(&self, painter: &egui::Painter, rect: Rect) {
        let more = self.jobs.queued();
        let text = match (self.jobs.current(), self.jobs.letting_go()) {
            (Some((name, t)), _) => {
                let share = match self.jobs.progress() {
                    Some((_, Some(fraction))) => format!("  {:.0} %", 100.0 * fraction),
                    _ => String::new(),
                };
                format!("{name}…  {:.0} s{share}{}", t.as_secs_f64(), if more > 0 { format!("   +{more} queued") } else { String::new() })
            }
            // A step started after a cancel waits for the cancelled computation to let go.
            (None, Some((name, t))) if more > 0 => format!("Waiting for {name} to stop…  {:.0} s   +{more} queued", t.as_secs_f64()),
            _ => return,
        };
        let galley = painter.layout_no_wrap(text, egui::FontId::proportional(13.0), Color32::WHITE);
        let frame = Rect::from_min_size(rect.left_top() + egui::vec2(8.0, 40.0), galley.size() + egui::vec2(16.0, 8.0));
        painter.rect_filled(frame, 4.0, Color32::from_rgba_unmultiplied(20, 70, 110, 220));
        painter.galley(frame.min + egui::vec2(8.0, 4.0), galley, Color32::WHITE);
    }

    /// A step that failed, said over the view until it is dismissed: the
    /// status bar shows only the last message, and the next one would hide it.
    pub(super) fn alert_banner(&mut self, ctx: &egui::Context, rect: Rect) {
        let Some(text) = self.alert.clone() else { return };
        let width = (rect.width() - 40.0).clamp(200.0, 620.0);
        egui::Area::new(egui::Id::unique("alert")).order(egui::Order::Foreground).fixed_pos(Pos2::new(rect.center().x - 0.5 * width, rect.top() + 44.0)).show(ctx, |ui| {
            egui::Frame::NONE.fill(Color32::from_rgb(88, 30, 28)).stroke(Stroke::new(1.0, Color32::from_rgb(240, 110, 100))).corner_radius(6.0).inner_margin(10.0).show(ui, |ui| {
                ui.set_width(width - 20.0);
                ui.label(egui::RichText::new("This did not work").strong().color(Color32::WHITE));
                ui.add(egui::Label::new(egui::RichText::new(&text).color(Color32::from_rgb(255, 215, 210))).wrap());
                ui.add_space(4.0);
                ui.horizontal(|ui| {
                    if ui.button("Dismiss").clicked() {
                        self.alert = None;
                    }
                    if ui.button("All messages").clicked() {
                        self.show_log = true;
                        self.alert = None;
                    }
                });
            });
        });
    }

    /// The list of mouse controls and keys.
    pub(super) fn controls_window(&mut self, ctx: &egui::Context) {
        let mut open = self.show_controls;
        egui::Window::new("Controls and keys").open(&mut open).default_width(470.0).default_height(520.0).show(ctx, |ui| {
            egui::ScrollArea::vertical().show(ui, |ui| {
                for (k, (title, rows)) in CONTROLS.iter().enumerate() {
                    if k > 0 {
                        ui.add_space(8.0);
                    }
                    ui.strong(*title);
                    egui::Grid::new(*title).num_columns(2).striped(true).min_col_width(170.0).show(ui, |ui| {
                        for (keys, what) in *rows {
                            ui.monospace(*keys);
                            ui.label(*what);
                            ui.end_row();
                        }
                    });
                }
            });
        });
        self.show_controls = open;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scale_bars_are_round() {
        for (max, want) in [(1.0, 1.0), (1.9, 1.0), (2.0, 2.0), (4.99, 2.0), (7.3, 5.0), (0.034, 0.02), (1400.0, 1000.0)] {
            assert!((round_length(max) - want).abs() < want * 1e-9, "{max}: {} not {want}", round_length(max));
        }
        assert_eq!(round_length(0.0), 1.0);
        assert_eq!(round_length(f64::NAN), 1.0);
        assert_eq!(length_label(5.0), "5 m");
        assert_eq!(length_label(0.2), "20 cm");
        assert_eq!(length_label(2000.0), "2 km");
        assert_eq!(length_label(0.005), "5 mm");
    }
}
