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
use crate::layer::Product;
use crate::ops::{self, Outcome};
use crate::settings;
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
        let Some((name, cloud, has_height, has_trees, segmented, outdated)) = self.viewer.layer(id).map(|l| (l.name.clone(), l.cloud.clone(), l.cloud.attr("height").is_some(), !l.trees.is_empty(), l.cloud.attr("tree_id").is_some(), l.labels_outdated)) else { return };
        let idle = !self.jobs.busy();
        let mut step = None;
        const AGAIN: &str = "The stems were detected again: run Segment trees again first";

        super::tool_rule(ui, "Structure models (QSM)");

        super::tool_section("Structure models (QSM)").show(ui, |ui| {
            let p = &mut self.params.qsm;
            ui.label(if segmented { "A cylinder model of every segmented tree, anchored on its stem diameter." } else { "The layer has no tree labels: it is modelled as a single tree." });
            egui::Grid::new("qsm").num_columns(2).show(ui, |ui| {
                row(ui, "Thin each tree to (m)", egui::DragValue::new(&mut p.plot.voxel_size).range(0.0..=0.5).speed(0.001));
                row(ui, "Fewest points per tree", egui::DragValue::new(&mut p.plot.min_points).range(100.0..=1e7).speed(100.0));
                row(ui, "Lowest tree modelled (m)", egui::DragValue::new(&mut p.min_height).range(0.0..=50.0).speed(0.1));
                row(ui, "Widest cylinder (radius / DBH)", egui::DragValue::new(&mut p.plot.max_radius_dbh).range(0.0..=5.0).speed(0.01));
            });
            ui.checkbox(&mut p.plot.wood, "Filter the wood first");
            ui.add_enabled(has_height, egui::Checkbox::new(&mut p.plot.buttress, "Mesh buttresses")).on_disabled_hover_text("Needs heights: run Ground and heights first");
            if settings::section(ui, "models", |ui| settings::plot_params(ui, &mut p.plot)) {
                p.plot = Default::default();
            }
            ui.horizontal(|ui| {
                if ui.add_enabled(idle && !outdated, egui::Button::new("Build structure models")).on_disabled_hover_text(if outdated { AGAIN } else { "Wait for the running step to finish" }).clicked() {
                    step = Some(Next::Qsm);
                }
                super::command_button(ui, &mut self.copy_command, super::commands::Tool::Qsm);
            });
            ui.separator();
            let (has_models, has_wood, leaves) = self.viewer.layer(id).map_or((false, false, None), |l| (l.qsm.is_some(), l.cloud.attr("wood").is_some(), l.leaves.clone()));
            let p = &mut self.params.leaves;
            ui.horizontal(|ui| {
                ui.label("Leaf");
                ui.add(egui::DragValue::new(&mut p.add.shape.length).range(0.005..=1.0).speed(0.001).suffix(" m long")).on_hover_text("Length of one leaf. With the width it sets the area of a leaf, and so how many leaves the leaf points stand for");
                ui.add(egui::DragValue::new(&mut p.add.shape.width).range(0.002..=1.0).speed(0.001).suffix(" m wide")).on_hover_text("Width of one leaf");
            });
            ui.checkbox(&mut p.measured_angles, "Leaf angles as measured").on_hover_text("Off: the de Wit distribution named in All settings, spherical at first");
            if settings::section(ui, "leaves", |ui| settings::leaf_settings(ui, p)) {
                *p = Default::default();
            }
            ui.horizontal(|ui| {
                if ui.add_enabled(idle && has_models && has_wood && !outdated, egui::Button::new("Place leaves on the models")).on_disabled_hover_text("Needs structure models and the 'wood' attribute of Separate leaves and wood").clicked() {
                    step = Some(Next::Leaves);
                }
                if ui.add_enabled(idle && leaves.is_some(), egui::Button::new("Export leaves…")).clicked() {
                    if let (Some(mesh), Some(path)) = (leaves, rfd::FileDialog::new().set_file_name("leaves.obj").add_filter("OBJ", &["obj"]).save_file()) {
                        let mark = self.viewer.layer(id).and_then(|l| l.marked(Product::Leaves));
                        self.jobs.push("Exporting leaves", move || ops::exported(analysis::export_leaves(&mesh, &path), id, Product::Leaves, mark));
                    }
                }
            });
        });

        super::tool_rule(ui, "Pulse data");

        super::tool_section("Pulse data").show(ui, |ui| {
            let (shots, grid) = self.viewer.layer(id).map_or((None, None), |l| (l.shots.clone(), l.voxels.clone()));
            if let Some(grid) = grid {
                ui.label("This layer holds the sampled voxels of a ray-traced grid.");
                if ui.add_enabled(idle, egui::Button::new("Export voxel file…")).clicked() {
                    if let Some(path) = rfd::FileDialog::new().set_file_name("plot.vox").add_filter("Voxel file", &["vox"]).save_file() {
                        let options = self.params.vox_file;
                        self.jobs.push("Exporting voxels", move || crate::pulses::export_vox(&grid, &path, options));
                    }
                }
                if settings::section(ui, "vox file", |ui| settings::write_options(ui, &mut self.params.vox_file)) {
                    self.params.vox_file = Default::default();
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
                        row(ui, "Canopy starts at (m)", egui::DragValue::new(&mut p.gap.min_height).range(0.0..=20.0).speed(0.05));
                        row(ui, "Height bin (m)", egui::DragValue::new(&mut p.gap.height_bin).range(0.1..=5.0).speed(0.05));
                    });
                    if settings::section(ui, "gap", |ui| settings::gap_settings(ui, &mut p.gap)) {
                        p.gap = Default::default();
                    }
                    if ui.add_enabled(idle && has_height, egui::Button::new("Gap probability and plant area")).on_disabled_hover_text("Needs heights: run Ground and heights first").on_hover_text("Gap probability by zenith and height, effective PAI three ways, clumping and cover").clicked() {
                        step = Some(Next::Gap);
                    }
                    ui.horizontal(|ui| {
                        ui.add(egui::DragValue::new(&mut p.hemi.size).range(100..=4000).speed(10.0).suffix(" px")).on_hover_text("Width and height of the hemispherical image in pixels");
                        egui::ComboBox::from_id_salt("lens").selected_text(format!("{:?}", p.hemi.lens)).show_ui(ui, |ui| {
                            use sylva_rs::canopy::hemi::Lens;
                            for lens in [Lens::Equidistant, Lens::EquisolidAngle, Lens::Orthographic, Lens::Stereographic] {
                                ui.selectable_value(&mut p.hemi.lens, lens, format!("{lens:?}"));
                            }
                        });
                    });
                    if settings::section(ui, "hemi", |ui| settings::hemi_settings(ui, &mut p.hemi)) {
                        p.hemi = Default::default();
                    }
                    if ui.add_enabled(idle, egui::Button::new("Hemispherical image")).clicked() {
                        step = Some(Next::Hemi);
                    }
                    ui.horizontal_wrapped(|ui| {
                        ui.label("Within");
                        ui.add(egui::DragValue::new(&mut p.voxels.max_range).range(0.0..=2000.0).speed(0.5).suffix(" m")).on_hover_text("The voxel grid covers the echoes within this range of the scanner; 0 takes every echo, which on a real scan stretches the grid to stray echoes far away");
                        ui.label("voxels of");
                        ui.add(egui::DragValue::new(&mut p.voxels.params.voxel_size).range(0.05..=10.0).speed(0.01).suffix(" m")).on_hover_text("Edge of the voxels. Smaller resolves finer structure, but each voxel is crossed by fewer pulses and its plant area density is less certain");
                        if ui.add_enabled(idle, egui::Button::new("Ray-traced voxels")).on_hover_text("Path lengths and plant area density per voxel; the sampled voxels become a layer").clicked() {
                            step = Some(Next::Voxels);
                        }
                        super::command_button(ui, &mut self.copy_command, super::commands::Tool::Voxels);
                    });
                    if settings::section(ui, "voxels", |ui| settings::voxel_settings(ui, &mut p.voxels)) {
                        p.voxels = Default::default();
                    }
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
                            ui.add(egui::DragValue::new(&mut p.scan_origin[k]).speed(0.05).prefix(*axis)).on_hover_text("Position of the scanner; click a point in the view and choose 'Use as scan origin' to place it 1.6 m above that point");
                        }
                    });
                    ui.horizontal(|ui| {
                        if ui.add_enabled(idle, egui::Button::new("Treat as one scan")).on_hover_text("Every point an echo of a pulse from the scanner position; for a single scan in its scanner's frame. Pulses with no return stay unknown").clicked() {
                            let (cloud, name, origin) = (cloud.clone(), name.clone(), p.scan_origin);
                            self.jobs.push("Making pulses", move || crate::pulses::from_scan(&name, &cloud, origin));
                        }
                        ui.add(egui::DragValue::new(&mut p.scan.resolution_deg).range(0.02..=5.0).speed(0.01).suffix("°")).on_hover_text("Angle between neighbouring pulses of the simulated scan. Smaller is denser and slower");
                        if ui.add_enabled(idle, egui::Button::new("Simulate a scan")).on_hover_text("A scan of this cloud on an angular grid, with the pulses that meet nothing kept").clicked() {
                            let (cloud, name, origin, scan) = (cloud.clone(), name.clone(), p.scan_origin, p.scan.clone());
                            self.jobs.push("Simulating a scan", move || crate::pulses::simulate_scan(&name, &cloud, origin, &scan));
                        }
                    });
                    if settings::section(ui, "scan", |ui| settings::scan_settings(ui, &mut p.scan)) {
                        p.scan = Default::default();
                    }
                }
            }
        });

        super::tool_rule(ui, "Leaves and wood");

        super::tool_section("Leaves and wood").show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.add(egui::DragValue::new(&mut self.params.wood.voxel_size).range(0.0..=0.2).speed(0.001).suffix(" m")).on_hover_text("Each tree is thinned to this spacing before leaves and wood are separated; 0 uses every point");
                if ui.add_enabled(idle && !outdated, egui::Button::new("Separate leaves and wood")).on_disabled_hover_text(if outdated { AGAIN } else { "Wait for the running step to finish" }).on_hover_text("Graph-based separation, tree by tree; writes the attribute 'wood'").clicked() {
                    step = Some(Next::LeafWood);
                }
            });
            ui.horizontal(|ui| {
                ui.add(egui::DragValue::new(&mut self.params.angles.k).range(3..=100).prefix("k ")).on_hover_text("Neighbours the local surface at each leaf point is fitted to. More smooths the angles; fewer follows small leaves and is noisier");
                if ui.add_enabled(idle, egui::Button::new("Leaf angle distribution")).on_hover_text("Inclination of the leaf points' local surface, with its beta and de Wit summaries").clicked() {
                    step = Some(Next::LeafAngles);
                }
            });
            if settings::section(ui, "wood", |ui| settings::wood_settings(ui, &mut self.params.wood)) {
                self.params.wood = Default::default();
            }
            if settings::section(ui, "angles", |ui| settings::angle_settings(ui, &mut self.params.angles)) {
                self.params.angles = Default::default();
            }
        });

        super::tool_rule(ui, "Canopy");

        super::tool_section("Canopy").show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.add(egui::DragValue::new(&mut self.params.canopy.pad.voxel_size).range(0.05..=5.0).speed(0.01).suffix(" m")).on_hover_text("Edge of the voxels the plant area density is estimated in, and thickness of the layers of the profile");
                if ui.add_enabled(idle && has_height, egui::Button::new("Plant area profile")).on_disabled_hover_text("Needs heights: run Ground and heights first").clicked() {
                    step = Some(Next::Pad);
                }
                super::command_button(ui, &mut self.copy_command, super::commands::Tool::Pad);
            });
            if ui.add_enabled(idle && has_height && segmented && !outdated, egui::Button::new("Crown metrics")).on_disabled_hover_text(if outdated { AGAIN } else { "Needs segmented trees" }).on_hover_text("Crown area, width and base height, added to the tree table").clicked() {
                step = Some(Next::Crowns);
            }
            if settings::section(ui, "canopy", |ui| settings::canopy_settings(ui, &mut self.params.canopy)) {
                self.params.canopy = Default::default();
            }
        });

        super::tool_rule(ui, "Understorey");

        super::tool_section("Understorey").show(ui, |ui| {
            ui.label(if segmented { "The low vegetation that is in no tree." } else { "The low vegetation that is on no stem. Segment the trees first to keep their low branches out of it." });
            let p = &mut self.params.understorey;
            egui::Grid::new("understorey").num_columns(2).show(ui, |ui| {
                row(ui, "Up to height (m)", egui::DragValue::new(&mut p.params.max_height).range(0.1..=50.0).speed(0.1));
                row(ui, "Trees lower than (m, 0 = none)", egui::DragValue::new(&mut p.params.min_tree_height).range(0.0..=50.0).speed(0.1));
            });
            ui.checkbox(&mut p.las_classes, "Write LAS classes too").on_hover_text("To the classification attribute: 3 (low vegetation) for the understorey, 5 (high vegetation) for the points of the trees; ground stays 2 and the rest 1");
            if settings::section(ui, "understorey", |ui| settings::understorey_settings(ui, p)) {
                *p = Default::default();
            }
            if ui.add_enabled(idle && has_height, egui::Button::new("Classify understorey")).on_disabled_hover_text("Needs heights: run Ground and heights first").on_hover_text("Writes the attribute 'understorey' (1 or 0)").clicked() {
                let (cloud, trees, p) = (cloud.clone(), self.viewer.layer(id).map(|l| l.trees.clone()).unwrap_or_default(), p.clone());
                self.jobs.push("Classifying the understorey", move || analysis::understorey(id, &cloud, &trees, &p));
            }
        });

        super::tool_rule(ui, "Register and merge");

        super::tool_section("Register and merge").show(ui, |ui| {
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
            if settings::section(ui, "icp", |ui| settings::icp_params(ui, &mut self.params.icp)) {
                self.params.icp = super::Params::default().icp;
            }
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

        super::tool_rule(ui, "Scanner positions");

        super::tool_section("Scanner positions").show(ui, |ui| {
            let positions = self.viewer.layer(id).map(crate::layer::Layer::scanner_positions).unwrap_or_default();
            ui.label("Where the scanner stood. A coregistered layer and a layer of pulses know their own; for another, read them:");
            ui.horizontal_wrapped(|ui| {
                let mut from = None;
                if ui.add_enabled(idle, egui::Button::new("From a folder…")).on_hover_text("A RiSCAN PRO project or a scanner .PROJ folder with registered scans, or the folder a coregistration was saved to").clicked() {
                    from = rfd::FileDialog::new().pick_folder();
                }
                if ui.add_enabled(idle, egui::Button::new("From a file…")).on_hover_text("A table of x, y and z with or without names, a transforms.json, or a 4x4 matrix (.dat)").clicked() {
                    from = rfd::FileDialog::new().add_filter("Positions", &["csv", "txt", "xyz", "json", "dat"]).pick_file();
                }
                if let Some(path) = from {
                    self.jobs.push("Reading scanner positions", move || crate::scanners::load(id, &path));
                }
                if ui.add_enabled(idle && !positions.is_empty(), egui::Button::new("Export…")).on_hover_text("Name, x, y and z as a CSV file").clicked() {
                    if let Some(path) = rfd::FileDialog::new().set_file_name("scanner_positions.csv").add_filter("CSV", &["csv"]).save_file() {
                        let text = crate::scanners::csv(&positions);
                        self.jobs.push("Exporting scanner positions", move || ops::write_text(&path, &text, "the scanner positions"));
                    }
                }
            });
            if positions.is_empty() {
                return;
            }
            let (mut fly, mut stand) = (None, None);
            egui::ScrollArea::vertical().id_salt("scanner positions").max_height(180.0).show_rows(ui, 20.0, positions.len(), |ui, rows| {
                for s in &positions[rows] {
                    ui.horizontal(|ui| {
                        if ui.small_button("Go to").on_hover_text("Bring the view to this position").clicked() {
                            fly = Some(s.at);
                        }
                        if ui.small_button("Look from").on_hover_text("Stand where the scanner stood and look towards the middle of the layer").clicked() {
                            stand = Some(s.at);
                        }
                        ui.label(&s.name).on_hover_text(format!("{:.3}, {:.3}, {:.3}", s.at[0], s.at[1], s.at[2]));
                        ui.weak(format!("{:.2}, {:.2}, {:.2}", s.at[0], s.at[1], s.at[2]));
                    });
                }
            });
            if let Some(at) = fly {
                self.viewer.camera.target = self.viewer.local(at);
                self.viewer.camera.distance = 12.0;
            }
            if let Some(at) = stand {
                let middle = self.viewer.layer(id).and_then(|l| l.bounds).map_or(at, |(lo, hi)| [0.5 * (lo[0] + hi[0]), 0.5 * (lo[1] + hi[1]), at[2]]);
                let (at, middle) = (self.viewer.local(at), self.viewer.local(middle));
                self.viewer.camera.stand_at(at, middle);
            }
        });

        super::tool_rule(ui, "Change");

        super::tool_section("Change").show(ui, |ui| {
            ui.label("Between this layer and another epoch of it, registered to it.");
            let other = self.other_layer(ui, id, "Other epoch");
            ui.horizontal(|ui| {
                ui.add(egui::DragValue::new(&mut self.params.distance_limit).range(0.0..=100.0).speed(0.01).prefix("within ").suffix(" m")).on_hover_text("Distances beyond this are not searched for and are left empty; 0 searches without limit, which is slower");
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
                row(ui, "Farthest match (m)", egui::DragValue::new(&mut p.matching.max_distance).range(0.05..=10.0).speed(0.01));
                row(ui, "Plot area (m²)", egui::DragValue::new(&mut p.summary.area).range(1.0..=1e7).speed(10.0));
                row(ui, "Years between", egui::DragValue::new(&mut p.summary.years).range(0.01..=200.0).speed(0.05));
                row(ui, "Registration error (m)", egui::DragValue::new(&mut p.registration_sigma).range(0.0..=1.0).speed(0.001));
            });
            if settings::section(ui, "epochs", |ui| settings::epoch_settings(ui, &mut self.params.epochs)) {
                self.params.epochs = Default::default();
            }
            let other_outdated = other.as_ref().and_then(|(id, ..)| self.viewer.layer(*id)).is_some_and(|l| l.labels_outdated);
            if ui.add_enabled(idle && other.is_some() && has_trees && segmented && !outdated && !other_outdated, egui::Button::new("Tree change")).on_disabled_hover_text(if outdated || other_outdated { "The stems of a layer were detected again: run Segment trees again on it first" } else { "Both layers need heights, stems and segmented trees" }).on_hover_text("Survivors, deaths and recruits, increments with their uncertainty, the plot summary and, where both layers have structure models, their change").clicked() {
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
            if settings::section(ui, "m3c2", |ui| settings::m3c2_params(ui, &mut self.params.m3c2)) {
                self.params.m3c2 = analysis::m3c2_start();
            }
            if ui.add_enabled(idle && other.is_some(), egui::Button::new("M3C2")).on_hover_text("Signed change along the surface normal with its level of detection; writes 'm3c2_distance', 'm3c2_lod' and 'm3c2_significant'").clicked() {
                if let Some((_, other_name, other)) = other {
                    let (cloud, p) = (cloud.clone(), self.params.m3c2);
                    self.jobs.push("M3C2", move || analysis::m3c2_change(id, &cloud, &other, &other_name, &p));
                }
            }
        });

        super::tool_rule(ui, "Scan quality");

        super::tool_section("Scan quality").show(ui, |ui| {
            ui.label("Range noise and the offset of each scan, from circles fitted to the stems.");
            if settings::section(ui, "quality", |ui| settings::quality_settings(ui, &mut self.params.quality)) {
                self.params.quality = Default::default();
            }
            if ui.add_enabled(idle && has_height && has_trees, egui::Button::new("Measure on the stems")).on_disabled_hover_text("Needs heights and stems").clicked() {
                step = Some(Next::Quality);
            }
        });

        if let Some(next) = step {
            self.request_steps(id, vec![next]);
        }
    }

    // --------------------------------------------------------- coregistration

    /// Queue the coregistration of the chosen scans.
    pub(super) fn run_survey(&mut self) {
        let Some(source) = self.survey_source.clone() else { return };
        let (settings, progress) = (self.params.survey.clone(), self.progress.clone());
        self.jobs.push(format!("Coregistering {}", source.label), move || {
            // Every line of progress is also a place where a cancelled registration stops.
            let log = |line: &str| {
                sylva_rs::util::progress::check();
                progress.lock().unwrap().push(line.to_string());
            };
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
                row(ui, "Farthest pair of positions (m)", egui::DragValue::new(&mut p.config.max_pair_distance).range(1.0..=1000.0).speed(0.5));
                row(ui, "Merged cloud spacing (m, 0 = every point)", egui::DragValue::new(&mut p.merged_voxel).range(0.0..=1.0).speed(0.005));
                row(ui, "Threads (0 = automatic)", egui::DragValue::new(&mut p.config.workers).range(0..=256));
            });
            ui.checkbox(&mut p.config.use_reflectors, "Use reflective targets where scans share them");
            ui.checkbox(&mut p.config.refine_multiview, "Refine all scans jointly afterwards");
            ui.add_enabled(source.as_ref().is_some_and(|s| s.has_priors()), egui::Checkbox::new(&mut p.use_priors, "Start from the project's scanner poses"));
            if settings::section(ui, "coreg", |ui| {
                egui::ScrollArea::vertical().max_height(360.0).show(ui, |ui| settings::coreg_config(ui, &mut p.config));
            }) {
                p.config = survey::Settings::default().config;
            }
            ui.add_space(4.0);
            ui.horizontal(|ui| {
                if ui.add_enabled(source.as_ref().is_some_and(|s| s.len() >= 2) && !self.jobs.busy(), egui::Button::new("Coregister")).clicked() {
                    self.run_survey();
                }
                if ui.small_button("Command").on_hover_text("Copy the sylva command that coregisters these scans with these settings. Settings the command line cannot carry are listed with it").clicked() {
                    self.copy_coreg = true;
                }
            });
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
            ui.checkbox(&mut p.options.fill_missing, "Recover the pulses that returned nothing").on_hover_text("From the timing and geometry of the pulses that did return. Without them gap probabilities are biased low");
            ui.add_enabled_ui(p.options.fill_missing, |ui| {
                ui.horizontal(|ui| {
                    let mut sweep = p.options.zenith_range.is_some();
                    if ui.checkbox(&mut sweep, "Sweep from zenith").on_hover_text("The first and last zenith of the mirror sweep, from the scan pattern. Left out, each line is taken to end at its outermost return, and the pulses into open sky beyond it are lost").changed() {
                        p.options.zenith_range = sweep.then_some((30.0, 130.0));
                    }
                    match &mut p.options.zenith_range {
                        Some((first, last)) => {
                            ui.add(egui::DragValue::new(first).range(0.0..=180.0).speed(0.5).suffix("°"));
                            ui.label("to");
                            ui.add(egui::DragValue::new(last).range(0.0..=180.0).speed(0.5).suffix("°"));
                        }
                        None => {
                            ui.weak("as recorded");
                        }
                    }
                });
            });
            ui.horizontal(|ui| {
                ui.label("Keep every");
                ui.add(egui::DragValue::new(&mut p.options.shot_stride).range(1..=1000)).on_hover_text("Thins the scan: 4 keeps a quarter of the pulses, whether or not they returned");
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
            if settings::section(ui, "rxp", |ui| {
                egui::ScrollArea::vertical().max_height(360.0).show(ui, |ui| settings::rxp_options(ui, &mut p.options));
            }) {
                p.options = crate::pulses::RxpSettings::default().options;
            }
            ui.add_space(4.0);
            if ui.add_enabled(!self.rxp_files.is_empty(), egui::Button::new("Read")).clicked() {
                let settings = self.rxp.clone();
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
                let mark = self.viewer.layer(id).filter(|l| l.pictures.len() == 1).and_then(|l| l.marked(Product::Picture(0)));
                self.jobs.push("Saving image", move || {
                    let written = ops::write_png(&path, [p.size[0] as u32, p.size[1] as u32], &p.rgba);
                    ops::exported(written.map(|()| Outcome::Note(format!("Wrote '{}' to {}", p.title, path.display()))), id, Product::Picture(0), mark)
                });
            }
        }
    }

    fn epochs_table(&mut self, ui: &mut egui::Ui) {
        let Some((id, change)) = self.selected_layer().and_then(|l| Some((l.id, l.epochs.clone()?))) else { return };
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
                        let mark = self.viewer.layer(id).and_then(|l| l.marked(Product::Change));
                        self.jobs.push("Exporting change", move || ops::exported(crate::epochs::export(&change, &dir), id, Product::Change, mark));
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
            // The rows that pass the thresholds set on the table; the files exported hold every row.
            let models: Vec<&sylva_rs::change::qsm::PlotRow> = change.models.iter().filter(|m| self.filters.model_change.keeps(&[m.volume_a, m.volume_b, m.change, m.trusted_change])).collect();
            let trees: Vec<&crate::epochs::Row> = change.rows.iter().filter(|t| self.filters.change.keeps(&[t.dbh_a * 100.0, t.dbh_b * 100.0, t.d_dbh * 1000.0, t.d_dbh_se * 1000.0, t.d_height])).collect();
            if self.epoch_models {
                self.filters.model_change.bar(ui, "model change", &["Volume first (m³)", "Volume second (m³)", "Change (m³)", "Trusted (m³)"]);
                if self.filters.model_change.is_set() {
                    ui.weak(self.filters.model_change.count(models.len(), change.models.len(), "trees shown"));
                }
            } else {
                self.filters.change.bar(ui, "tree change", &["DBH first (cm)", "DBH second (cm)", "DBH change (mm)", "s.e. (mm)", "Height change (m)"]);
                if self.filters.change.is_set() {
                    ui.weak(self.filters.change.count(trees.len(), change.rows.len(), "trees shown"));
                }
            }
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
                        body.rows(18.0, models.len(), |mut r| {
                            let m = models[r.index()];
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
                        body.rows(18.0, trees.len(), |mut r| {
                            let t = trees[r.index()];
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
        // Only the models that pass the thresholds set on the table are shown, summed and exported with it.
        let filter = self.filters.models.clone();
        let values = |t: &sylva_rs::qsm::plot::TableRow| [t.points.map_or(f64::NAN, |n| n as f64), t.volume_m3, t.dbh_m * 100.0, t.height_m, t.n_cylinders as f64, t.measured_volume * 100.0, t.buttress_m3.unwrap_or(f64::NAN)];
        let rows: Vec<sylva_rs::qsm::plot::TableRow> = set.table.iter().filter(|t| filter.keeps(&values(t))).cloned().collect();
        let volume = if filter.is_set() { rows.iter().map(|t| t.volume_m3).sum() } else { set.volume };
        ui.horizontal(|ui| {
            ui.strong(filter.count(rows.len(), set.table.len(), "models"));
            ui.label(format!("{volume:.3} m³ of wood{}", if set.models.skipped.is_empty() { String::new() } else { format!(", {} trees skipped", set.models.skipped.len()) }));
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
                        let mark = self.viewer.layer(id).and_then(|l| l.marked(Product::Models));
                        self.jobs.push("Exporting cylinders", move || ops::exported(analysis::export_qsm_cylinders(&set, &dir), id, Product::Models, mark));
                    }
                }
                if ui.add_enabled(idle, egui::Button::new("Export table…")).on_hover_text(if filter.is_set() { "The rows shown: those that pass the thresholds set on the table. The cylinders and meshes are exported for every model" } else { "One row a model" }).clicked() {
                    if let Some(path) = rfd::FileDialog::new().set_file_name("qsm.csv").add_filter("CSV", &["csv"]).save_file() {
                        // The table is written from the models: those of the rows shown.
                        let shown: std::collections::BTreeSet<i64> = rows.iter().map(|t| t.tree_id).collect();
                        let mut models = set.models.clone();
                        models.models.retain(|(id, _)| shown.contains(id));
                        let set = analysis::QsmSet { models, table: rows.clone(), volume };
                        self.jobs.push("Exporting the model table", move || analysis::export_qsm_table(&set, &path));
                    }
                }
            });
        });
        self.filters.models.bar(ui, "models", &["Points", "Volume (m³)", "DBH (cm)", "Height (m)", "Cylinders", "Measured volume (%)", "Buttress (m³)"]);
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
                body.rows(18.0, rows.len(), |mut r| {
                    let t = &rows[r.index()];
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
            self.product = Some((id, crate::layer::Product::Models));
        }
    }

    fn charts(&mut self, ui: &mut egui::Ui) {
        let Some(layer) = self.selected_layer() else { return };
        let id = layer.id;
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
                // The charts share a mark: a file of one holds them all only where there is one.
                let mark = self.viewer.layer(id).filter(|l| l.charts.len() == 1).and_then(|l| l.marked(Product::Chart(0)));
                self.jobs.push("Exporting chart", move || ops::exported(ops::write_text(&path, &text, &format!("the values of '{title}'")), id, Product::Chart(0), mark));
            }
        }
    }

    fn survey_table(&mut self, ui: &mut egui::Ui) {
        let Some((id, survey)) = self.selected_layer().and_then(|l| Some((l.id, l.survey.clone()?))) else { return };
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
                        let mark = self.viewer.layer(id).and_then(|l| l.marked(Product::Survey));
                        self.jobs.push("Saving transforms", move || ops::exported(survey::save(&survey, &dir).map(Outcome::Note), id, Product::Survey, mark));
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
