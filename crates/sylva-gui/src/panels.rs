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
            ui.separator();
            let (has_models, has_wood, leaves) = self.viewer.layer(id).map_or((false, false, None), |l| (l.qsm.is_some(), l.cloud.attr("wood").is_some(), l.leaves.clone()));
            let p = &mut self.params.leaves;
            ui.horizontal(|ui| {
                ui.label("Leaf");
                ui.add(egui::DragValue::new(&mut p.length).range(0.005..=1.0).speed(0.001).suffix(" m long"));
                ui.add(egui::DragValue::new(&mut p.width).range(0.002..=1.0).speed(0.001).suffix(" m wide"));
            });
            ui.checkbox(&mut p.measured_angles, "Leaf angles as measured").on_hover_text("Off: a spherical distribution");
            ui.horizontal(|ui| {
                if ui.add_enabled(idle && has_models && has_wood, egui::Button::new("Place leaves on the models")).on_disabled_hover_text("Needs structure models and the 'wood' attribute of Separate leaves and wood").clicked() {
                    step = Some(Next::Leaves);
                }
                if ui.add_enabled(idle && leaves.is_some(), egui::Button::new("Export leaves…")).clicked() {
                    if let (Some(mesh), Some(path)) = (leaves, rfd::FileDialog::new().set_file_name("leaves.obj").add_filter("OBJ", &["obj"]).save_file()) {
                        self.jobs.push("Exporting leaves", move || analysis::export_leaves(&mesh, &path));
                    }
                }
            });
        });

        egui::CollapsingHeader::new("Pulse data").show(ui, |ui| {
            let (shots, grid) = self.viewer.layer(id).map_or((None, None), |l| (l.shots.clone(), l.voxels.clone()));
            if let Some(grid) = grid {
                ui.label("This layer holds the sampled voxels of a ray-traced grid.");
                if ui.add_enabled(idle, egui::Button::new("Export voxel file…")).clicked() {
                    if let Some(path) = rfd::FileDialog::new().set_file_name("plot.vox").add_filter("Voxel file", &["vox"]).save_file() {
                        self.jobs.push("Exporting voxels", move || crate::pulses::export_vox(&grid, &path));
                    }
                }
            }
            match shots {
                Some(shots) => {
                    let misses = shots.echo_count.iter().filter(|c| **c == 0).count();
                    ui.label(format!("{} pulses, {} with no return.", shots.n_shots(), misses));
                    if misses == 0 {
                        ui.colored_label(Color32::from_rgb(240, 170, 80), "Without the pulses that returned nothing, gap probabilities are biased low.");
                    }
                    let p = &mut self.params;
                    egui::Grid::new("gap").num_columns(2).show(ui, |ui| {
                        row(ui, "Canopy starts at (m)", egui::DragValue::new(&mut p.gap_min_height).range(0.0..=20.0).speed(0.05));
                        row(ui, "Height bin (m)", egui::DragValue::new(&mut p.gap_height_bin).range(0.1..=5.0).speed(0.05));
                    });
                    if ui.add_enabled(idle && has_height, egui::Button::new("Gap probability and plant area")).on_disabled_hover_text("Needs heights: run Ground and heights first").on_hover_text("Gap probability by zenith and height, effective PAI three ways, clumping and cover").clicked() {
                        step = Some(Next::Gap);
                    }
                    ui.horizontal(|ui| {
                        ui.add(egui::DragValue::new(&mut p.hemi_size).range(100..=4000).speed(10.0).suffix(" px"));
                        egui::ComboBox::from_id_salt("lens").selected_text(format!("{:?}", p.hemi_lens)).show_ui(ui, |ui| {
                            use sylva_rs::canopy::hemi::Lens;
                            for lens in [Lens::Equidistant, Lens::EquisolidAngle, Lens::Orthographic, Lens::Stereographic] {
                                ui.selectable_value(&mut p.hemi_lens, lens, format!("{lens:?}"));
                            }
                        });
                    });
                    if ui.add_enabled(idle, egui::Button::new("Hemispherical image")).clicked() {
                        step = Some(Next::Hemi);
                    }
                    ui.horizontal_wrapped(|ui| {
                        ui.label("Within");
                        ui.add(egui::DragValue::new(&mut p.ray_range).range(0.0..=2000.0).speed(0.5).suffix(" m")).on_hover_text("The voxel grid covers the echoes within this range of the scanner; 0 takes every echo, which on a real scan stretches the grid to stray echoes far away");
                        ui.label("voxels of");
                        ui.add(egui::DragValue::new(&mut p.ray_voxel).range(0.05..=10.0).speed(0.01).suffix(" m"));
                        if ui.add_enabled(idle, egui::Button::new("Ray-traced voxels")).on_hover_text("Path lengths and plant area density per voxel; the sampled voxels become a layer").clicked() {
                            step = Some(Next::Voxels);
                        }
                    });
                    if ui.add_enabled(idle, egui::Button::new("Save pulses…")).on_hover_text("A shots file (.parquet), which keeps the pulses that returned nothing").clicked() {
                        if let Some(path) = rfd::FileDialog::new().set_file_name("pulses.parquet").add_filter("Shots file", &["parquet"]).save_file() {
                            self.jobs.push("Saving pulses", move || crate::pulses::save(&shots, &path));
                        }
                    }
                }
                None => {
                    ui.label("This layer holds points only. Pulses can be read from a RIEGL scan, a shots file or a ray cloud (File menu), or made from this layer:");
                    let p = &mut self.params;
                    ui.horizontal(|ui| {
                        ui.label("Scanner at");
                        for (k, axis) in ["x ", "y ", "z "].iter().enumerate() {
                            ui.add(egui::DragValue::new(&mut p.scan_origin[k]).speed(0.05).prefix(*axis));
                        }
                    });
                    ui.horizontal(|ui| {
                        if ui.add_enabled(idle, egui::Button::new("Treat as one scan")).on_hover_text("Every point an echo of a pulse from the scanner position; for a single scan in its scanner's frame. Pulses with no return stay unknown").clicked() {
                            let (cloud, name, origin) = (cloud.clone(), name.clone(), p.scan_origin);
                            self.jobs.push("Making pulses", move || crate::pulses::from_scan(&name, &cloud, origin));
                        }
                        ui.add(egui::DragValue::new(&mut p.scan_step).range(0.02..=5.0).speed(0.01).suffix("°"));
                        if ui.add_enabled(idle, egui::Button::new("Simulate a scan")).on_hover_text("A scan of this cloud on an angular grid, with the pulses that meet nothing kept").clicked() {
                            let (cloud, name, origin, step) = (cloud.clone(), name.clone(), p.scan_origin, p.scan_step);
                            self.jobs.push("Simulating a scan", move || crate::pulses::simulate_scan(&name, &cloud, origin, step));
                        }
                    });
                }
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
            ui.separator();
            ui.label("Tree by tree, with this layer as the earlier epoch:");
            egui::Grid::new("epochs").num_columns(2).show(ui, |ui| {
                let p = &mut self.params.epochs;
                row(ui, "Farthest match (m)", egui::DragValue::new(&mut p.max_distance).range(0.05..=10.0).speed(0.01));
                row(ui, "Plot area (m²)", egui::DragValue::new(&mut p.area).range(1.0..=1e7).speed(10.0));
                row(ui, "Years between", egui::DragValue::new(&mut p.years).range(0.01..=200.0).speed(0.05));
                row(ui, "Registration error (m)", egui::DragValue::new(&mut p.registration_sigma).range(0.0..=1.0).speed(0.001));
            });
            if ui.add_enabled(idle && other.is_some() && has_trees && segmented, egui::Button::new("Tree change")).on_disabled_hover_text("Both layers need heights, stems and segmented trees").on_hover_text("Survivors, deaths and recruits, increments with their uncertainty, the plot summary and, where both layers have structure models, their change").clicked() {
                if let (Some((other_id, _, _)), Some(a)) = (other.clone(), self.viewer.layer(id)) {
                    if let Some(b) = self.viewer.layer(other_id) {
                        let (ca, ta, qa, na) = (a.cloud.clone(), a.trees.clone(), a.qsm.clone(), a.name.clone());
                        let (cb, tb, qb, nb) = (b.cloud.clone(), b.trees.clone(), b.qsm.clone(), b.name.clone());
                        let p = self.params.epochs.clone();
                        self.jobs.push("Tree change", move || {
                            let a = crate::epochs::Epoch { name: &na, cloud: &ca, trees: &ta, qsm: qa.as_deref() };
                            let b = crate::epochs::Epoch { name: &nb, cloud: &cb, trees: &tb, qsm: qb.as_deref() };
                            crate::epochs::compare(id, &a, &b, &p)
                        });
                    }
                }
            }
            ui.separator();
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

    pub(super) fn rxp_window(&mut self, ctx: &egui::Context) {
        let mut open = self.show_rxp;
        egui::Window::new("Read RIEGL scans as pulses").open(&mut open).default_width(430.0).resizable(false).show(ctx, |ui| {
            ui.label("Reads .rxp scans as pulses rather than points: every pulse fired with its echoes, including those that returned nothing, which gap probability and ray-traced voxels need. RiVLib must be installed.");
            ui.add_space(4.0);
            ui.horizontal(|ui| {
                if ui.button("Scan files…").clicked() {
                    if let Some(paths) = rfd::FileDialog::new().add_filter("RIEGL scans", &["rxp"]).pick_files() {
                        self.rxp_files = paths;
                    }
                }
                match self.rxp_files.as_slice() {
                    [] => ui.weak("No scan chosen."),
                    [one] => ui.label(ops::file_name(one)),
                    many => ui.label(format!("{} scans", many.len())),
                };
            });
            ui.separator();
            let p = &mut self.rxp;
            ui.checkbox(&mut p.misses, "Recover the pulses that returned nothing").on_hover_text("From the timing and geometry of the pulses that did return. Without them gap probabilities are biased low");
            ui.add_enabled_ui(p.misses, |ui| {
                ui.horizontal(|ui| {
                    ui.checkbox(&mut self.rxp_sweep.0, "Sweep from zenith").on_hover_text("The first and last zenith of the mirror sweep, from the scan pattern. Left out, each line is taken to end at its outermost return, and the pulses into open sky beyond it are lost");
                    ui.add_enabled(self.rxp_sweep.0, egui::DragValue::new(&mut self.rxp_sweep.1).range(0.0..=180.0).speed(0.5).suffix("°"));
                    ui.label("to");
                    ui.add_enabled(self.rxp_sweep.0, egui::DragValue::new(&mut self.rxp_sweep.2).range(0.0..=180.0).speed(0.5).suffix("°"));
                });
            });
            ui.horizontal(|ui| {
                ui.label("Keep every");
                ui.add(egui::DragValue::new(&mut p.stride).range(1..=1000));
                ui.label("pulse fired (1 = all)");
            });
            ui.horizontal(|ui| {
                if ui.button("Matrix file…").on_hover_text("A 4x4 matrix that places the scan: its SOP from the project, or the .dat of a coregistration. Without one the pulses stay in the scanner's own frame, which is level only if the scanner was").clicked() {
                    if let Some(path) = rfd::FileDialog::new().add_filter("Matrix", &["dat", "DAT", "txt"]).add_filter("All files", &["*"]).pick_file() {
                        p.matrix = Some(path);
                    }
                }
                match &p.matrix {
                    Some(path) => {
                        ui.label(ops::file_name(path));
                        if ui.small_button("x").on_hover_text("Leave the scan in the scanner's own frame").clicked() {
                            p.matrix = None;
                        }
                    }
                    None => {
                        ui.weak("Scanner's own frame.");
                    }
                }
            });
            if p.matrix.is_some() && self.rxp_files.len() > 1 {
                ui.colored_label(ui.visuals().warn_fg_color, "The one matrix is applied to every scan chosen.");
            }
            ui.add_space(4.0);
            if ui.add_enabled(!self.rxp_files.is_empty(), egui::Button::new("Read")).clicked() {
                let mut settings = self.rxp.clone();
                settings.zenith = (settings.misses && self.rxp_sweep.0).then_some((self.rxp_sweep.1, self.rxp_sweep.2));
                let files = self.rxp_files.clone();
                self.read_pulses(&files, &settings);
                self.show_rxp = false;
            }
        });
        self.show_rxp = open && self.show_rxp;
    }

    // ---------------------------------------------------------------- results

    /// The lower panel: the tables and charts of the selected layer.
    pub(super) fn results(&mut self, ui: &mut egui::Ui) {
        let Some(layer) = self.selected_layer() else { return };
        let have = [
            (Tab::Trees, "Trees", !layer.trees.is_empty()),
            (Tab::Models, "Structure models", layer.qsm.is_some()),
            (Tab::Charts, "Charts", !layer.charts.is_empty()),
            (Tab::Pictures, "Images", !layer.pictures.is_empty()),
            (Tab::Epochs, "Tree change", layer.epochs.is_some()),
            (Tab::Survey, "Coregistration", layer.survey.is_some()),
        ];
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
            Tab::Pictures => self.pictures(ui),
            Tab::Epochs => self.epochs_table(ui),
        }
    }

    fn pictures(&mut self, ui: &mut egui::Ui) {
        let Some((id, pictures)) = self.selected_layer().map(|l| (l.id, l.pictures.clone())) else { return };
        self.picture = self.picture.min(pictures.len().saturating_sub(1));
        let Some(picture) = pictures.get(self.picture) else { return };
        let mut save = false;
        ui.horizontal(|ui| {
            for (k, p) in pictures.iter().enumerate() {
                ui.selectable_value(&mut self.picture, k, &p.title);
            }
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                save = ui.button("Save PNG…").clicked();
            });
        });
        // The texture is rebuilt only when another picture is shown.
        let key = (id, picture.title.clone(), picture.rgba.len() ^ picture.rgba.iter().step_by(997).fold(0usize, |a, b| a.wrapping_mul(31).wrapping_add(*b as usize)));
        if self.picture_texture.as_ref().is_none_or(|(k, _)| *k != key) {
            let image = egui::ColorImage::from_rgba_unmultiplied(picture.size, &picture.rgba);
            self.picture_texture = Some((key, ui.ctx().load_texture("picture", image, egui::TextureOptions::LINEAR)));
        }
        ui.horizontal_top(|ui| {
            let side = ui.available_height().max(100.0).min(ui.available_width() * 0.5);
            let (rect, _) = ui.allocate_exact_size(egui::vec2(side * picture.size[0] as f32 / picture.size[1] as f32, side), Sense::hover());
            if let Some((_, texture)) = &self.picture_texture {
                ui.painter().image(texture.id(), rect, Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)), Color32::WHITE);
            }
            ui.vertical(|ui| {
                for line in &picture.summary {
                    ui.label(line);
                }
            });
        });
        if save {
            if let Some(path) = rfd::FileDialog::new().set_file_name("image.png").add_filter("PNG", &["png"]).save_file() {
                let p = picture.clone();
                self.jobs.push("Saving image", move || ops::write_png(&path, [p.size[0] as u32, p.size[1] as u32], &p.rgba).map(|()| Outcome::Note(format!("Wrote '{}' to {}", p.title, path.display()))));
            }
        }
    }

    fn epochs_table(&mut self, ui: &mut egui::Ui) {
        let Some(change) = self.selected_layer().and_then(|l| l.epochs.clone()) else { return };
        let count = |s: &str| change.rows.iter().filter(|r| r.status == s).count();
        ui.horizontal(|ui| {
            ui.strong(format!("To {}", change.other));
            ui.label(format!("{} survivors, {} dead, {} recruits", count("survivor"), count("dead"), count("recruit")));
            if !change.models.is_empty() {
                ui.selectable_value(&mut self.epoch_models, false, "Trees");
                ui.selectable_value(&mut self.epoch_models, true, "Structure models");
            }
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui.button("Export…").on_hover_text("The tree table, the plot summary and the model change, as CSV files into a folder").clicked() {
                    if let Some(dir) = rfd::FileDialog::new().pick_folder() {
                        let change = change.clone();
                        self.jobs.push("Exporting change", move || crate::epochs::export(&change, &dir));
                    }
                }
            });
        });
        let dash = |v: f64, d: usize| if v.is_finite() { format!("{v:.d$}") } else { "–".to_string() };
        let ident = |v: Option<i64>| v.map_or("–".to_string(), |v| v.to_string());
        ui.columns(2, |cols| {
            egui::ScrollArea::vertical().id_salt("plot summary").show(&mut cols[0], |ui| {
                if self.epoch_models {
                    if let Some(t) = &change.model_totals {
                        ui.label(format!("{} survivors, {} deaths, {} recruits modelled; {} without a model in one epoch", t.n_survivors, t.n_deaths, t.n_recruits, t.n_unmodelled));
                        ui.label(format!("net trusted volume change {:+.3} m³", t.net_trusted));
                        ui.weak("The trusted part of a change is the part both models measured rather than extrapolated.");
                    }
                } else {
                    egui::Grid::new("quantities").striped(true).num_columns(3).show(ui, |ui| {
                        for q in &change.summary {
                            ui.label(q.name.replace('_', " "));
                            ui.monospace(if q.low.is_finite() && q.high.is_finite() { format!("{:.4} [{:.4}, {:.4}]", q.estimate, q.low, q.high) } else { format!("{:.4}", q.estimate) });
                            ui.weak(q.unit);
                            ui.end_row();
                        }
                    });
                }
            });
            let ui = &mut cols[1];
            let builder = egui_extras::TableBuilder::new(ui).striped(true).cell_layout(egui::Layout::right_to_left(egui::Align::Center)).id_salt(self.epoch_models);
            if self.epoch_models {
                builder
                    .columns(egui_extras::Column::auto().at_least(60.0), 7)
                    .header(20.0, |mut h| {
                        for name in ["Fate", "Tree (first)", "Tree (second)", "Volume first (m³)", "Volume second (m³)", "Change (m³)", "Trusted (m³)"] {
                            h.col(|ui| {
                                ui.strong(name);
                            });
                        }
                    })
                    .body(|body| {
                        body.rows(18.0, change.models.len(), |mut r| {
                            let m = &change.models[r.index()];
                            for text in [m.fate.as_str().to_string(), ident(m.id_a), ident(m.id_b), dash(m.volume_a, 3), dash(m.volume_b, 3), dash(m.change, 3), dash(m.trusted_change, 3)] {
                                r.col(|ui| {
                                    ui.monospace(text);
                                });
                            }
                        });
                    });
            } else {
                builder
                    .columns(egui_extras::Column::auto().at_least(60.0), 9)
                    .header(20.0, |mut h| {
                        for name in ["Status", "Tree (first)", "Tree (second)", "DBH first (cm)", "DBH second (cm)", "DBH change (mm)", "s.e. (mm)", "Height change (m)", "DBH change"] {
                            h.col(|ui| {
                                ui.strong(name);
                            });
                        }
                    })
                    .body(|body| {
                        body.rows(18.0, change.rows.len(), |mut r| {
                            let t = &change.rows[r.index()];
                            let cells = [t.status.to_string(), ident(t.id_a), ident(t.id_b), dash(t.dbh_a * 100.0, 1), dash(t.dbh_b * 100.0, 1), dash(t.d_dbh * 1000.0, 1), dash(t.d_dbh_se * 1000.0, 1), dash(t.d_height, 2), t.dbh_change.replace('_', " ")];
                            for text in cells {
                                r.col(|ui| {
                                    ui.monospace(text);
                                });
                            }
                        });
                    });
            }
        });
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
                if ui.button("Save HTML report…").on_hover_text("A single HTML file with the map of the survey, the scans and the pairs").clicked() {
                    if let Some(path) = rfd::FileDialog::new().set_file_name("coregistration.html").add_filter("HTML", &["html"]).save_file() {
                        let survey = survey.clone();
                        self.jobs.push("Saving the report", move || survey::save_html(&survey, &path).map(Outcome::Note));
                    }
                }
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

// ------------------------------------------------- editing the segmentation

impl App {
    /// Begin correcting the tree labels of a layer by hand.
    pub fn start_editing(&mut self, id: u64) {
        self.finish_editing();
        let Some(layer) = self.viewer.layer_mut(id) else { return };
        layer.labels_mut();
        let next = next_tree(layer);
        layer.set_source(crate::layer::Source::Attr("tree_id".into()));
        self.edit_target = layer.selected_tree.map_or(next, |t| t as i32);
        self.editing = Some(id);
        self.selected = Some(id);
        self.measuring = false;
        self.pick = None;
    }

    /// End the editing: bring the tree records up to date with the labels
    /// and clear the results that were computed from the labels as they were.
    pub fn finish_editing(&mut self) {
        let Some(id) = self.editing.take() else { return };
        self.lasso.clear();
        let Some(layer) = self.viewer.layer_mut(id) else { return };
        layer.selection.clear();
        layer.isolate.clear();
        layer.colours_stale = true;
        if !layer.labels_edited {
            return;
        }
        layer.labels_edited = false;
        let heights = layer.cloud.attr_f64("height");
        let labels = layer.labels().map(<[i32]>::to_vec).unwrap_or_default();
        let before = layer.trees.len();
        layer.trees = crate::segedit::refresh_trees(&layer.cloud.xyz, heights.as_deref(), &labels, &layer.trees);
        layer.selected_tree = None;
        layer.overlay_stale = true;
        let mut cleared = Vec::new();
        if layer.qsm.take().is_some() {
            layer.qsm_gpu.clear();
            cleared.push("structure models");
        }
        if layer.leaves.take().is_some() {
            layer.leaves_gpu.clear();
            cleared.push("leaves");
        }
        if !layer.crowns.is_empty() {
            layer.crowns.clear();
            cleared.push("crown metrics");
        }
        if layer.epochs.take().is_some() {
            cleared.push("tree change");
        }
        let stale = if layer.cloud.attr("wood").is_some() { " The 'wood' attribute was separated tree by tree and should be computed again." } else { "" };
        let (edits, after, name) = (layer.history.len(), layer.trees.len(), layer.name.clone());
        let cleared = if cleared.is_empty() { String::new() } else { format!(" Cleared, to be computed again from the corrected trees: {}.", cleared.join(", ")) };
        self.note(false, format!("Segmentation of {name} edited ({edits} changes): {before} trees before, {after} now.{cleared}{stale}"));
    }

    fn restrict(&self) -> crate::segedit::Restrict {
        match self.edit_restrict {
            1 => crate::segedit::Restrict::Unassigned,
            2 => crate::segedit::Restrict::Tree(self.edit_from),
            _ => crate::segedit::Restrict::Any,
        }
    }

    /// Select the points under a lasso drawn in a view of `size` pixels; `add` keeps what was selected.
    pub(super) fn select_lasso(&mut self, polygon: &[[f32; 2]], size: [f32; 2], add: bool) {
        let Some(id) = self.editing else { return };
        let restrict = self.restrict();
        let vp = self.viewer.camera.view(size[0] / size[1]).view_proj;
        let origin = self.viewer.origin.unwrap_or([0.0; 3]);
        let Some(layer) = self.viewer.layer_mut(id) else { return };
        let Some(labels) = layer.labels() else { return };
        let mut hit = crate::segedit::lasso(&layer.cloud.xyz, labels, origin, &vp, size, polygon, restrict, &layer.isolate);
        if add {
            hit.extend_from_slice(&layer.selection);
            hit.sort_unstable();
            hit.dedup();
        }
        layer.selection = hit;
        layer.colours_stale = true;
    }

    /// Give the selected points to tree `id` (0 for none).
    pub(super) fn assign_selection(&mut self, tree: i32) {
        let Some(layer) = self.editing.and_then(|id| self.viewer.layer_mut(id)) else { return };
        let selection = std::mem::take(&mut layer.selection);
        if let Some(edit) = crate::segedit::assign(layer.labels_mut(), &selection, tree.max(0)) {
            layer.history.push(edit);
            layer.labels_edited = true;
        }
        layer.colours_stale = true;
    }

    fn merge_trees(&mut self, from: i32, into: i32) {
        let Some(layer) = self.editing.and_then(|id| self.viewer.layer_mut(id)) else { return };
        if let Some(edit) = crate::segedit::merge(layer.labels_mut(), from, into) {
            layer.history.push(edit);
            layer.labels_edited = true;
            layer.selection.clear();
            layer.colours_stale = true;
        }
    }

    pub(super) fn undo_edit(&mut self) {
        let Some(layer) = self.editing.and_then(|id| self.viewer.layer_mut(id)) else { return };
        let mut history = std::mem::take(&mut layer.history);
        if history.undo(layer.labels_mut()) {
            layer.labels_edited = true;
            layer.selection.clear();
            layer.colours_stale = true;
        }
        layer.history = history;
    }

    pub(super) fn redo_edit(&mut self) {
        let Some(layer) = self.editing.and_then(|id| self.viewer.layer_mut(id)) else { return };
        let mut history = std::mem::take(&mut layer.history);
        if history.redo(layer.labels_mut()) {
            layer.labels_edited = true;
            layer.selection.clear();
            layer.colours_stale = true;
        }
        layer.history = history;
    }

    /// Show only the target tree (and, with it, the points of no tree), or everything.
    fn set_isolate(&mut self) {
        let (on, target) = (self.edit_isolate, self.edit_target);
        let Some(layer) = self.editing.and_then(|id| self.viewer.layer_mut(id)) else { return };
        layer.isolate = if on { vec![target, 0] } else { Vec::new() };
        layer.colours_stale = true;
    }

    /// The mouse and keyboard of the view while editing.
    pub(super) fn edit_input(&mut self, ui: &egui::Ui, response: &egui::Response, rect: Rect) {
        let Some(id) = self.editing else { return };
        let at = |pos: Pos2| [pos.x - rect.left(), pos.y - rect.top()];
        let size = [rect.width().max(1.0), rect.height().max(1.0)];
        let (shift, command) = ui.input(|i| (i.modifiers.shift, i.modifiers.command));
        if response.dragged_by(egui::PointerButton::Primary) {
            if let Some(pos) = response.interact_pointer_pos() {
                let p = at(pos);
                if self.lasso.last().is_none_or(|q| (q[0] - p[0]).hypot(q[1] - p[1]) > 2.0) {
                    self.lasso.push(p);
                }
            }
        } else if !self.lasso.is_empty() {
            let polygon = std::mem::take(&mut self.lasso);
            self.select_lasso(&polygon, size, shift);
        }
        if response.clicked() {
            // A click names a tree: the one to take points from, or with Ctrl (Cmd) the one to give them to.
            let hit = response.interact_pointer_pos().and_then(|pos| self.viewer.pick(at(pos), size, 8.0)).filter(|p| p.layer == id);
            if let Some(label) = hit.and_then(|p| self.viewer.layer(id).and_then(|l| l.labels().map(|v| v[p.index]))) {
                if command {
                    self.edit_target = label.max(1);
                    self.set_isolate();
                } else {
                    self.edit_from = label;
                }
            }
        }
        if response.hovered() && !ui.ctx().text_edit_focused() {
            let key = |k: egui::Key| ui.input(|i| i.key_pressed(k));
            if key(egui::Key::Enter) {
                self.assign_selection(self.edit_target);
            } else if key(egui::Key::Delete) || key(egui::Key::Backspace) {
                self.assign_selection(0);
            } else if command && key(egui::Key::Z) {
                self.undo_edit();
            } else if command && key(egui::Key::Y) {
                self.redo_edit();
            } else if key(egui::Key::Escape) {
                if let Some(layer) = self.viewer.layer_mut(id) {
                    layer.selection.clear();
                    layer.colours_stale = true;
                }
            }
        }
    }

    pub(super) fn edit_window(&mut self, ctx: &egui::Context) {
        let Some(id) = self.editing else { return };
        let Some((name, selected, can_undo, can_redo, changes, next)) = self.viewer.layer(id).map(|l| (l.name.clone(), l.selection.len(), l.history.can_undo(), l.history.can_redo(), l.history.len(), next_tree(l))) else {
            self.editing = None;
            return;
        };
        let mut finish = false;
        egui::Window::new("Edit segmentation").collapsible(true).resizable(false).default_pos([300.0, 60.0]).default_width(300.0).show(ctx, |ui| {
            ui.weak(format!("{name}: {changes} changes"));
            ui.label("Draw round points with the left button to select them (Shift adds). The right button turns the view, the middle one slides it.");
            ui.separator();
            ui.horizontal(|ui| {
                ui.label("Target tree");
                if ui.add(egui::DragValue::new(&mut self.edit_target).range(1..=i32::MAX)).changed() {
                    self.set_isolate();
                }
                if ui.button("New tree").on_hover_text("The first number no tree has").clicked() {
                    self.edit_target = next;
                    self.set_isolate();
                }
            });
            ui.weak("Ctrl-click a point to take its tree as the target.");
            if ui.checkbox(&mut self.edit_isolate, "Show only the target and unassigned points").changed() {
                self.set_isolate();
            }
            ui.separator();
            ui.label("A lasso takes");
            ui.horizontal(|ui| {
                ui.selectable_value(&mut self.edit_restrict, 0, "any point");
                ui.selectable_value(&mut self.edit_restrict, 1, "unassigned");
                ui.selectable_value(&mut self.edit_restrict, 2, "tree");
                ui.add_enabled(self.edit_restrict == 2, egui::DragValue::new(&mut self.edit_from).range(0..=i32::MAX));
            });
            ui.weak("Click a point to take its tree as this one.");
            ui.separator();
            ui.label(format!("{selected} points selected"));
            ui.horizontal(|ui| {
                if ui.add_enabled(selected > 0, egui::Button::new(format!("Assign to tree {}", self.edit_target))).on_hover_text("Enter").clicked() {
                    self.assign_selection(self.edit_target);
                }
                if ui.add_enabled(selected > 0, egui::Button::new("Unassign")).on_hover_text("Delete: the points belong to no tree").clicked() {
                    self.assign_selection(0);
                }
            });
            if ui.add_enabled(self.edit_from > 0 && self.edit_from != self.edit_target, egui::Button::new(format!("Merge tree {} into tree {}", self.edit_from, self.edit_target))).clicked() {
                self.merge_trees(self.edit_from, self.edit_target);
            }
            ui.horizontal(|ui| {
                if ui.add_enabled(can_undo, egui::Button::new("Undo")).on_hover_text("Ctrl+Z").clicked() {
                    self.undo_edit();
                }
                if ui.add_enabled(can_redo, egui::Button::new("Redo")).on_hover_text("Ctrl+Y").clicked() {
                    self.redo_edit();
                }
            });
            ui.separator();
            ui.label("Finishing brings the tree table up to date and clears the results computed from the old labels.");
            finish = ui.button("Finish editing").clicked();
        });
        if finish {
            self.finish_editing();
        }
    }
}

/// The first number that neither a point nor a tree record carries: a tree
/// that lost all its points still has its record until the editing ends.
fn next_tree(layer: &crate::layer::Layer) -> i32 {
    let recorded = layer.trees.iter().map(|t| t.tree_id as i32).max().unwrap_or(0);
    layer.labels().map_or(1, crate::segedit::next_id).max(recorded + 1)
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
