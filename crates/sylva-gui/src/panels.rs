// Sylva: LiDAR processing for forest ecology and remote sensing research.
// Copyright (C) 2026 Tim Devereux, The University of Queensland.
// Free software under the GNU General Public License v3.0 or later;
// see the LICENSE file. There is no warranty, to the extent permitted by law.
//! The panels of the analyses beyond the plot workflow: their tools, the
//! coregistration window, and the tables and charts of their results.

use std::sync::Arc;

use eframe::egui::{self, Color32, Pos2, Rect, Sense, Stroke};

use super::{row, App, Next, Tab};
use crate::analysis::{self, Chart};
use crate::ops::{self, Outcome};
use crate::survey;

impl App {
    // ----------------------------------------------------------------- tools

    /// A drop-down of the layers other than `id`, for the tools that take two.
    fn other_layer(&mut self, ui: &mut egui::Ui, id: u64, label: &str) -> Option<(u64, String, Arc<sylva_rs::PointCloud>)> {
        let others: Vec<(u64, String)> = self.viewer.layers.iter().filter(|l| l.id != id).map(|l| (l.id, l.name.clone())).collect();
        if !others.iter().any(|(o, _)| Some(*o) == self.other) {
            self.other = others.first().map(|(o, _)| *o);
        }
        let current = others.iter().find(|(o, _)| Some(*o) == self.other).map_or("no other layer".to_string(), |(_, n)| n.clone());
        egui::ComboBox::from_label(label).selected_text(current).width(150.0).show_ui(ui, |ui| {
            for (o, name) in &others {
                ui.selectable_value(&mut self.other, Some(*o), name);
            }
        });
        self.other.and_then(|o| self.viewer.layer(o)).map(|l| (l.id, l.name.clone(), l.cloud.clone()))
    }

    pub(super) fn analysis_tools(&mut self, ui: &mut egui::Ui, id: u64) {
        let Some((name, cloud, has_height, has_trees, segmented)) = self.viewer.layer(id).map(|l| (l.name.clone(), l.cloud.clone(), l.cloud.attr("height").is_some(), !l.trees.is_empty(), l.cloud.attr("tree_id").is_some())) else { return };
        let idle = !self.jobs.busy();
        let mut step = None;

        egui::CollapsingHeader::new("Structure models (QSM)").show(ui, |ui| {
            let p = &mut self.params.qsm;
            ui.label(if segmented { "A cylinder model of every segmented tree, anchored on its stem diameter." } else { "The layer has no tree labels: it is modelled as a single tree." });
            egui::Grid::new("qsm").num_columns(2).show(ui, |ui| {
                row(ui, "Thin each tree to (m)", egui::DragValue::new(&mut p.voxel_size).range(0.0..=0.5).speed(0.001));
                row(ui, "Fewest points per tree", egui::DragValue::new(&mut p.min_points).range(100.0..=1e7).speed(100.0));
            });
            ui.checkbox(&mut p.wood, "Filter the wood first");
            ui.add_enabled(has_height, egui::Checkbox::new(&mut p.buttress, "Mesh buttresses")).on_disabled_hover_text("Needs heights: run Ground and heights first");
            if ui.add_enabled(idle, egui::Button::new("Build structure models")).clicked() {
                step = Some(Next::Qsm);
            }
        });

        egui::CollapsingHeader::new("Leaves and wood").show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.add(egui::DragValue::new(&mut self.params.leaf_voxel).range(0.0..=0.2).speed(0.001).suffix(" m"));
                if ui.add_enabled(idle, egui::Button::new("Separate leaves and wood")).on_hover_text("Graph-based separation, tree by tree; writes the attribute 'wood'").clicked() {
                    step = Some(Next::LeafWood);
                }
            });
            ui.horizontal(|ui| {
                ui.add(egui::DragValue::new(&mut self.params.leaf_neighbours).range(3..=100).prefix("k "));
                if ui.add_enabled(idle, egui::Button::new("Leaf angle distribution")).on_hover_text("Inclination of the leaf points' local surface, with its beta and de Wit summaries").clicked() {
                    step = Some(Next::LeafAngles);
                }
            });
        });

        egui::CollapsingHeader::new("Canopy").show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.add(egui::DragValue::new(&mut self.params.pad_voxel).range(0.05..=5.0).speed(0.01).suffix(" m"));
                if ui.add_enabled(idle && has_height, egui::Button::new("Plant area profile")).on_disabled_hover_text("Needs heights: run Ground and heights first").clicked() {
                    step = Some(Next::Pad);
                }
            });
            if ui.add_enabled(idle && has_height && segmented, egui::Button::new("Crown metrics")).on_disabled_hover_text("Needs segmented trees").on_hover_text("Crown area, width and base height, added to the tree table").clicked() {
                step = Some(Next::Crowns);
            }
        });

        egui::CollapsingHeader::new("Register and merge").show(ui, |ui| {
            if ui.button("Coregister scan positions…").on_hover_text("Marker-free coregistration of the scans of a survey").clicked() {
                self.show_coreg = true;
            }
            ui.separator();
            let target = self.other_layer(ui, id, "Target");
            egui::Grid::new("icp").num_columns(2).show(ui, |ui| {
                let p = &mut self.params.icp;
                row(ui, "Farthest pair (m)", egui::DragValue::new(&mut p.max_correspondence_distance).range(0.01..=50.0).speed(0.01));
                row(ui, "Share of pairs kept", egui::DragValue::new(&mut p.trim).range(0.1..=1.0).speed(0.01));
                row(ui, "Work at spacing (m)", egui::DragValue::new(&mut self.params.icp_voxel).range(0.0..=1.0).speed(0.005));
            });
            ui.horizontal(|ui| {
                let mut plane = self.params.icp.method == "plane";
                ui.selectable_value(&mut plane, true, "Point to plane");
                ui.selectable_value(&mut plane, false, "Point to point");
                self.params.icp.method = if plane { "plane" } else { "point" }.into();
            });
            if ui.add_enabled(idle && target.is_some(), egui::Button::new("Align to target (ICP)")).on_hover_text("Fine registration: the two layers must already be roughly aligned").clicked() {
                if let Some((_, _, target)) = target.clone() {
                    let (cloud, name, p, voxel) = (cloud.clone(), name.clone(), self.params.icp.clone(), self.params.icp_voxel);
                    self.jobs.push("Aligning", move || analysis::icp_align(&name, &cloud, &target, &p, voxel));
                }
            }
            ui.horizontal(|ui| {
                if ui.add_enabled(idle, egui::Button::new("Apply matrix file…")).on_hover_text("Move the layer by a 4x4 matrix (RiSCAN .DAT, a coregistration's .dat)").clicked() {
                    if let Some(path) = rfd::FileDialog::new().add_filter("Matrix", &["dat", "DAT", "txt"]).pick_file() {
                        let (cloud, name) = (cloud.clone(), name.clone());
                        self.jobs.push("Transforming", move || analysis::apply_matrix(&name, &cloud, &path));
                    }
                }
                let visible: Vec<_> = self.viewer.layers.iter().filter(|l| l.visible).map(|l| l.cloud.clone()).collect();
                if ui.add_enabled(idle && visible.len() >= 2, egui::Button::new("Merge visible layers")).on_hover_text("One cloud with a 'scan_id' attribute").clicked() {
                    self.jobs.push("Merging", move || analysis::merge_layers(&visible));
                }
            });
        });

        egui::CollapsingHeader::new("Change").show(ui, |ui| {
            ui.label("Between this layer and another epoch of it, registered to it.");
            let other = self.other_layer(ui, id, "Other epoch");
            ui.horizontal(|ui| {
                ui.add(egui::DragValue::new(&mut self.params.distance_limit).range(0.0..=100.0).speed(0.01).prefix("within ").suffix(" m"));
                if ui.add_enabled(idle && other.is_some(), egui::Button::new("Cloud distance")).on_hover_text("Distance of every point to the nearest point of the other layer; writes 'c2c_distance'").clicked() {
                    if let Some((_, other_name, other)) = other.clone() {
                        let (cloud, limit) = (cloud.clone(), self.params.distance_limit);
                        self.jobs.push("Cloud distance", move || analysis::cloud_distance(id, &cloud, &other, &other_name, limit));
                    }
                }
            });
            egui::Grid::new("m3c2").num_columns(2).show(ui, |ui| {
                let p = &mut self.params.m3c2;
                row(ui, "Normal scale (m)", egui::DragValue::new(&mut p.normal_scale).range(0.02..=20.0).speed(0.01));
                row(ui, "Projection scale (m)", egui::DragValue::new(&mut p.projection_scale).range(0.02..=20.0).speed(0.01));
                row(ui, "Search depth (m)", egui::DragValue::new(&mut p.max_depth).range(0.05..=50.0).speed(0.01));
                row(ui, "Registration error (m)", egui::DragValue::new(&mut p.registration_sigma).range(0.0..=1.0).speed(0.001));
            });
            if ui.add_enabled(idle && other.is_some(), egui::Button::new("M3C2")).on_hover_text("Signed change along the surface normal with its level of detection; writes 'm3c2_distance', 'm3c2_lod' and 'm3c2_significant'").clicked() {
                if let Some((_, other_name, other)) = other {
                    let (cloud, p) = (cloud.clone(), self.params.m3c2.clone());
                    self.jobs.push("M3C2", move || analysis::m3c2_change(id, &cloud, &other, &other_name, &p));
                }
            }
        });

        egui::CollapsingHeader::new("Scan quality").show(ui, |ui| {
            ui.label("Range noise and the offset of each scan, from circles fitted to the stems.");
            if ui.add_enabled(idle && has_height && has_trees, egui::Button::new("Measure on the stems")).on_disabled_hover_text("Needs heights and stems").clicked() {
                step = Some(Next::Quality);
            }
        });

        if let Some(next) = step {
            self.queue_step(id, next);
        }
    }

    // --------------------------------------------------------- coregistration

    /// Queue the coregistration of the chosen scans.
    pub(super) fn run_survey(&mut self) {
        let Some(source) = self.survey_source.clone() else { return };
        let (settings, progress) = (self.params.survey.clone(), self.progress.clone());
        self.jobs.push(format!("Coregistering {}", source.label), move || {
            let log = |line: &str| progress.lock().unwrap().push(line.to_string());
            let (survey, merged) = survey::run(&source, &settings, &log)?;
            let note = format!("{} of {} scans registered; {} points merged", survey.n_registered(), survey.scans.len(), merged.len());
            Ok(Outcome::Survey { survey: Box::new(survey), merged, note })
        });
    }

    pub(super) fn coreg_window(&mut self, ctx: &egui::Context) {
        let mut open = self.show_coreg;
        egui::Window::new("Coregister scan positions").open(&mut open).default_width(430.0).resizable(false).show(ctx, |ui| {
            ui.label("Registers the scans of a survey to one another from their stems and terrain, with reflective targets where the project lists them, and merges them.");
            ui.add_space(4.0);
            ui.horizontal(|ui| {
                if ui.button("Project folder…").on_hover_text("A RiSCAN PRO project or a scanner .PROJ folder").clicked() {
                    if let Some(dir) = rfd::FileDialog::new().pick_folder() {
                        match survey::from_project(&dir) {
                            Ok(source) => self.survey_source = Some(Arc::new(source)),
                            Err(e) => self.note(true, e),
                        }
                    }
                }
                if ui.button("Scan files…").on_hover_text("One file per scan position, each in its scanner's own frame").clicked() {
                    if let Some(paths) = rfd::FileDialog::new().add_filter("Scans", &super::CLOUD_EXTENSIONS).pick_files() {
                        self.survey_source = Some(Arc::new(survey::from_files(&paths)));
                    }
                }
                if ui.button("Synthetic survey").on_hover_text("Five simulated scans of a synthetic plot, to try the tool").clicked() {
                    self.survey_source = Some(Arc::new(survey::synthetic(5, 3)));
                }
            });
            let source = self.survey_source.clone();
            match &source {
                Some(s) => {
                    ui.label(format!("{}: {} scans{}{}", s.label, s.len(), if s.n_reflectors() > 0 { format!(", {} reflective targets", s.n_reflectors()) } else { String::new() }, if s.has_priors() { ", with scanner poses" } else { "" }));
                }
                None => {
                    ui.weak("No scans chosen.");
                }
            }
            ui.separator();
            let p = &mut self.params.survey;
            egui::Grid::new("coreg").num_columns(2).show(ui, |ui| {
                row(ui, "Farthest pair of positions (m)", egui::DragValue::new(&mut p.max_pair_distance).range(1.0..=1000.0).speed(0.5));
                row(ui, "Merged cloud spacing (m, 0 = every point)", egui::DragValue::new(&mut p.merged_voxel).range(0.0..=1.0).speed(0.005));
                row(ui, "Threads (0 = automatic)", egui::DragValue::new(&mut p.workers).range(0..=256));
            });
            ui.checkbox(&mut p.use_reflectors, "Use reflective targets where scans share them");
            ui.checkbox(&mut p.refine_multiview, "Refine all scans jointly afterwards");
            ui.add_enabled(source.as_ref().is_some_and(|s| s.has_priors()), egui::Checkbox::new(&mut p.use_priors, "Start from the project's scanner poses"));
            ui.add_space(4.0);
            if ui.add_enabled(source.as_ref().is_some_and(|s| s.len() >= 2) && !self.jobs.busy(), egui::Button::new("Coregister")).clicked() {
                self.run_survey();
            }
        });
        self.show_coreg = open && self.show_coreg;
    }

    // ---------------------------------------------------------------- results

    /// The lower panel: the tables and charts of the selected layer.
    pub(super) fn results(&mut self, ui: &mut egui::Ui) {
        let Some(layer) = self.selected_layer() else { return };
        let have = [(Tab::Trees, "Trees", !layer.trees.is_empty()), (Tab::Models, "Structure models", layer.qsm.is_some()), (Tab::Charts, "Charts", !layer.charts.is_empty()), (Tab::Survey, "Coregistration", layer.survey.is_some())];
        if !have.iter().any(|(t, _, on)| *t == self.tab && *on) {
            self.tab = have.iter().find(|(_, _, on)| *on).map_or(Tab::Trees, |(t, _, _)| *t);
        }
        ui.horizontal(|ui| {
            for (tab, name, on) in have {
                if on {
                    ui.selectable_value(&mut self.tab, tab, name);
                }
            }
        });
        ui.separator();
        match self.tab {
            Tab::Trees => self.tree_table(ui),
            Tab::Models => self.models_table(ui),
            Tab::Charts => self.charts(ui),
            Tab::Survey => self.survey_table(ui),
        }
    }

    fn models_table(&mut self, ui: &mut egui::Ui) {
        let Some(id) = self.selected else { return };
        let Some(set) = self.viewer.layer(id).and_then(|l| l.qsm.clone()) else { return };
        let selected = self.viewer.layer(id).and_then(|l| l.selected_tree);
        let idle = !self.jobs.busy();
        ui.horizontal(|ui| {
            ui.strong(format!("{} models", set.table.len()));
            ui.label(format!("{:.3} m³ of wood{}", set.volume, if set.models.skipped.is_empty() { String::new() } else { format!(", {} trees skipped", set.models.skipped.len()) }));
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui.add_enabled(idle, egui::Button::new("Export meshes…")).on_hover_text("One PLY mesh per tree, into a folder").clicked() {
                    if let Some(dir) = rfd::FileDialog::new().pick_folder() {
                        let set = set.clone();
                        self.jobs.push("Exporting meshes", move || analysis::export_qsm_meshes(&set, &dir));
                    }
                }
                if ui.add_enabled(idle, egui::Button::new("Export cylinders…")).on_hover_text("One cylinder table per tree, into a folder").clicked() {
                    if let Some(dir) = rfd::FileDialog::new().pick_folder() {
                        let set = set.clone();
                        self.jobs.push("Exporting cylinders", move || analysis::export_qsm_cylinders(&set, &dir));
                    }
                }
                if ui.add_enabled(idle, egui::Button::new("Export table…")).clicked() {
                    if let Some(path) = rfd::FileDialog::new().set_file_name("qsm.csv").add_filter("CSV", &["csv"]).save_file() {
                        let set = set.clone();
                        self.jobs.push("Exporting the model table", move || analysis::export_qsm_table(&set, &path));
                    }
                }
            });
        });
        let mut clicked = None;
        egui_extras::TableBuilder::new(ui)
            .striped(true)
            .sense(Sense::click())
            .cell_layout(egui::Layout::right_to_left(egui::Align::Center))
            .columns(egui_extras::Column::auto().at_least(70.0), 8)
            .header(20.0, |mut h| {
                for name in ["Tree", "Points", "Volume (m³)", "DBH (cm)", "Height (m)", "Cylinders", "Measured volume", "Buttress (m³)"] {
                    h.col(|ui| {
                        ui.strong(name);
                    });
                }
            })
            .body(|body| {
                body.rows(18.0, set.table.len(), |mut r| {
                    let t = &set.table[r.index()];
                    r.set_selected(selected == Some(t.tree_id));
                    let cells = [
                        t.tree_id.to_string(),
                        t.points.map_or("–".into(), |n| n.to_string()),
                        format!("{:.3}", t.volume_m3),
                        format!("{:.1}", t.dbh_m * 100.0),
                        if t.height_m.is_finite() { format!("{:.1}", t.height_m) } else { "–".into() },
                        t.n_cylinders.to_string(),
                        format!("{:.0} %", t.measured_volume * 100.0),
                        t.buttress_m3.map_or("–".into(), |v| format!("{v:.3}")),
                    ];
                    for text in cells {
                        r.col(|ui| {
                            ui.monospace(text);
                        });
                    }
                    if r.response().clicked() {
                        clicked = Some(t.tree_id);
                    }
                });
            });
        if let Some(tree_id) = clicked {
            // A model's tree may have no stem record (a single-tree layer): select what there is.
            self.select_tree(id, tree_id, true);
        }
    }

    fn charts(&mut self, ui: &mut egui::Ui) {
        let Some(layer) = self.selected_layer() else { return };
        let charts = layer.charts.clone();
        self.chart = self.chart.min(charts.len().saturating_sub(1));
        let Some(chart) = charts.get(self.chart) else { return };
        let mut export = false;
        ui.horizontal(|ui| {
            for (k, c) in charts.iter().enumerate() {
                ui.selectable_value(&mut self.chart, k, &c.title);
            }
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                export = ui.button("Export CSV…").clicked();
            });
        });
        ui.horizontal_top(|ui| {
            let size = egui::vec2((ui.available_width() * 0.5).clamp(260.0, 620.0), ui.available_height().max(120.0));
            let (rect, _) = ui.allocate_exact_size(size, Sense::hover());
            draw_chart(&ui.painter_at(rect), rect, chart);
            ui.vertical(|ui| {
                egui::ScrollArea::vertical().show(ui, |ui| {
                    for line in &chart.summary {
                        ui.label(line);
                    }
                });
            });
        });
        if export {
            if let Some(path) = rfd::FileDialog::new().set_file_name("chart.csv").add_filter("CSV", &["csv"]).save_file() {
                let (text, title) = (chart.csv(), chart.title.clone());
                self.jobs.push("Exporting chart", move || ops::write_text(&path, &text, &format!("the values of '{title}'")));
            }
        }
    }

    fn survey_table(&mut self, ui: &mut egui::Ui) {
        let Some(survey) = self.selected_layer().and_then(|l| l.survey.clone()) else { return };
        ui.horizontal(|ui| {
            ui.strong(format!("{} of {} scans registered", survey.n_registered(), survey.scans.len()));
            let accepted = survey.links.iter().filter(|l| l.accepted).count();
            ui.label(format!("{accepted} of {} pairs accepted, in {:.0} s; reference {}", survey.links.len(), survey.result.seconds, survey.scans.get(survey.result.reference).map_or("?", |s| s.name.as_str())));
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui.button("Save transforms…").on_hover_text("transforms.json, report.txt and one matrix per scan, into a folder").clicked() {
                    if let Some(dir) = rfd::FileDialog::new().pick_folder() {
                        let survey = survey.clone();
                        self.jobs.push("Saving transforms", move || survey::save(&survey, &dir).map(Outcome::Note));
                    }
                }
            });
        });
        ui.columns(2, |cols| {
            egui::ScrollArea::vertical().id_salt("scans").show(&mut cols[0], |ui| {
                egui::Grid::new("scans").striped(true).num_columns(4).show(ui, |ui| {
                    for h in ["Scan", "Points", "Stems", "Status"] {
                        ui.strong(h);
                    }
                    ui.end_row();
                    for (k, s) in survey.scans.iter().enumerate() {
                        ui.monospace(&s.name);
                        ui.monospace(s.n_points.to_string());
                        ui.monospace(s.n_stems.to_string());
                        if !s.error.is_empty() {
                            ui.colored_label(Color32::from_rgb(240, 110, 100), format!("set aside: {}", s.error));
                        } else if survey.result.registered[k] {
                            ui.colored_label(Color32::from_rgb(110, 210, 130), "registered");
                        } else {
                            ui.colored_label(Color32::from_rgb(240, 170, 80), "not registered");
                        }
                        ui.end_row();
                    }
                });
            });
            egui::ScrollArea::both().id_salt("report").show(&mut cols[1], |ui| {
                ui.add(egui::Label::new(egui::RichText::new(&survey.report).monospace().size(11.0)).extend());
            });
        });
    }
}

/// A step that divides the axis into a readable number of round intervals.
fn tick_step(span: f64) -> f64 {
    if !(span.is_finite() && span > 0.0) {
        return 1.0;
    }
    let raw = span / 5.0;
    let power = 10f64.powf(raw.log10().floor());
    let m = raw / power;
    power * if m < 1.5 { 1.0 } else if m < 3.5 { 2.0 } else if m < 7.5 { 5.0 } else { 10.0 }
}

fn tick_label(v: f64, step: f64) -> String {
    let decimals = (-step.log10().floor()).clamp(0.0, 6.0) as usize;
    format!("{v:.decimals$}")
}

/// Draw a chart into `rect`: axes with round ticks and each series as a line or as marks.
fn draw_chart(painter: &egui::Painter, rect: Rect, chart: &Chart) {
    let fg = Color32::from_gray(200);
    let font = egui::FontId::proportional(11.0);
    let plot = Rect::from_min_max(rect.min + egui::vec2(52.0, 8.0), rect.max - egui::vec2(12.0, 34.0));
    let points = || chart.series.iter().flat_map(|(_, p)| p.iter()).filter(|p| p[0].is_finite() && p[1].is_finite());
    if plot.width() < 40.0 || plot.height() < 30.0 || points().next().is_none() {
        painter.text(rect.center(), egui::Align2::CENTER_CENTER, "nothing to draw", font, fg);
        return;
    }
    let mut lo = [f64::INFINITY; 2];
    let mut hi = [f64::NEG_INFINITY; 2];
    for p in points() {
        for k in 0..2 {
            lo[k] = lo[k].min(p[k]);
            hi[k] = hi[k].max(p[k]);
        }
    }
    for k in 0..2 {
        // Quantities that cannot be negative start at zero; a flat series gets some room.
        if lo[k] > 0.0 {
            lo[k] = 0.0;
        }
        if chart.centred {
            let reach = lo[k].abs().max(hi[k].abs()).max(1e-9) * 1.15;
            (lo[k], hi[k]) = (-reach, reach);
        }
        if hi[k] - lo[k] < 1e-12 {
            hi[k] = lo[k] + 1.0;
        }
    }
    let to_screen = |p: [f64; 2]| Pos2::new(plot.left() + ((p[0] - lo[0]) / (hi[0] - lo[0])) as f32 * plot.width(), plot.bottom() - ((p[1] - lo[1]) / (hi[1] - lo[1])) as f32 * plot.height());
    let grid = Stroke::new(1.0, Color32::from_gray(60));
    for k in 0..2 {
        let step = tick_step(hi[k] - lo[k]);
        let mut v = (lo[k] / step).ceil() * step;
        while v <= hi[k] + step * 1e-9 {
            let v0 = if v.abs() < step * 1e-9 { 0.0 } else { v };
            if k == 0 {
                let x = to_screen([v0, lo[1]]).x;
                painter.line_segment([Pos2::new(x, plot.top()), Pos2::new(x, plot.bottom())], grid);
                painter.text(Pos2::new(x, plot.bottom() + 3.0), egui::Align2::CENTER_TOP, tick_label(v0, step), font.clone(), fg);
            } else {
                let y = to_screen([lo[0], v0]).y;
                painter.line_segment([Pos2::new(plot.left(), y), Pos2::new(plot.right(), y)], grid);
                painter.text(Pos2::new(plot.left() - 4.0, y), egui::Align2::RIGHT_CENTER, tick_label(v0, step), font.clone(), fg);
            }
            v += step;
        }
    }
    painter.rect_stroke(plot, 0.0, Stroke::new(1.0, fg), egui::StrokeKind::Inside);
    painter.text(Pos2::new(plot.center().x, rect.bottom() - 2.0), egui::Align2::CENTER_BOTTOM, &chart.x_label, font.clone(), fg);
    // The y label reads upwards along the axis.
    let galley = painter.layout_no_wrap(chart.y_label.clone(), font.clone(), fg);
    let at = Pos2::new(rect.left() + 2.0, plot.center().y + galley.size().x * 0.5);
    painter.add(egui::epaint::TextShape::new(at, galley, fg).with_angle(-std::f32::consts::FRAC_PI_2));
    let colours = [Color32::from_rgb(110, 190, 255), Color32::from_rgb(255, 170, 80), Color32::from_rgb(130, 220, 130)];
    let clip = painter.with_clip_rect(plot.expand(4.0));
    for (k, (_, series)) in chart.series.iter().enumerate() {
        let colour = colours[k % colours.len()];
        let pts: Vec<Pos2> = series.iter().filter(|p| p[0].is_finite() && p[1].is_finite()).map(|p| to_screen(*p)).collect();
        if chart.scatter {
            for p in &pts {
                clip.circle_filled(*p, 3.5, colour);
            }
        } else {
            clip.add(egui::Shape::line(pts, Stroke::new(2.0, colour)));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ticks_are_round() {
        for (span, step) in [(1.0, 0.2), (7.0, 1.0), (23.0, 5.0), (90.0, 20.0), (0.04, 0.01), (1300.0, 200.0)] {
            assert!((tick_step(span) - step).abs() < step * 1e-9, "span {span}: {} not {step}", tick_step(span));
        }
        assert_eq!(tick_step(0.0), 1.0);
        assert_eq!(tick_step(f64::NAN), 1.0);
        assert_eq!(tick_label(0.25, 0.05), "0.25");
        assert_eq!(tick_label(20.0, 5.0), "20");
    }
}
