// Sylva: LiDAR processing for forest ecology and remote sensing research.
// Copyright (C) 2026 Tim Devereux, The University of Queensland.
// Free software under the GNU General Public License v3.0 or later;
// see the LICENSE file. There is no warranty, to the extent permitted by law.
//! Batch jobs: the same steps on many files, one after another.
//!
//! A plan names the files, the steps and what to write. Each file is read
//! as a layer, taken through the steps with the settings of the panels, its
//! results are written beside it or to one folder, and the layer is let go
//! before the next file is read. A file that fails is noted and the batch
//! goes on. A plan is saved with the settings it runs under, so that the
//! file is the whole job.

use std::path::{Path, PathBuf};

use eframe::egui::{self, Color32};
use serde_json::{json, Value};

use super::{commands, App, Next};
use crate::ops::{self, Outcome};

/// The steps a batch can run, in the order they run, with their names in a plan file.
pub(super) const STEPS: [(Next, &str, &str); 14] = [
    (Next::Crop, "crop", "Crop"),
    (Next::Filter, "filter", "Filter points"),
    (Next::Outliers, "outliers", "Remove outliers"),
    (Next::Voxel, "voxel", "Voxel downsample"),
    (Next::Random, "random", "Random subsample"),
    (Next::Ground, "ground", "Ground and heights"),
    (Next::FilterHeights, "filter_heights", "Filter after heights"),
    (Next::Stems, "stems", "Detect stems"),
    (Next::Segment, "segment", "Segment trees"),
    (Next::Prune, "prune", "Prune trees"),
    (Next::Crowns, "crowns", "Crown metrics"),
    (Next::Understorey, "understorey", "Classify understorey"),
    (Next::LeafWood, "leaf_wood", "Separate leaves and wood"),
    (Next::Qsm, "models", "Build structure models"),
];

/// What the crop of a batch keeps of each file.
#[derive(Debug, Clone, PartialEq)]
pub(super) enum Cut {
    /// A circle about `centre`, or about the middle of each file, from `zmin` to `zmax`.
    Circle { centre: Option<[f64; 2]>, radius: f64, zmin: Option<f64>, zmax: Option<f64> },
    Box { min: [f64; 3], max: [f64; 3], outside: bool },
    /// A polygon drawn over a view of the scene, with that view.
    Polygon { origin: [f64; 3], view_proj: crate::camera::Mat4, size: [f32; 2], corners: Vec<[f32; 2]>, outside: bool },
}

impl Default for Cut {
    fn default() -> Self {
        Cut::Circle { centre: None, radius: 20.0, zmin: None, zmax: None }
    }
}

impl Cut {
    /// The shape in the hand of the crop tool; None while it is not complete.
    pub fn drawn(tool: &super::crop::Tool, origin: [f64; 3], outside: bool) -> Option<Cut> {
        use super::crop::Shape;
        match &tool.shape {
            Shape::Box { min, max } => Some(Cut::Box { min: *min, max: *max, outside }),
            Shape::Polygon(Some(d)) if d.points.len() >= 3 => Some(Cut::Polygon { origin, view_proj: d.camera.view(d.size[0] / d.size[1]).view_proj, size: d.size, corners: d.points.clone(), outside }),
            Shape::Polygon(_) => None,
        }
    }

    pub fn apply(&self, name: &str, cloud: &sylva_rs::PointCloud) -> ops::OpResult {
        match self {
            Cut::Circle { centre, radius, zmin, zmax } => {
                let centre = match centre {
                    Some(c) => *c,
                    None => {
                        let (lo, hi) = cloud.bounds().ok_or("the file holds no points")?;
                        [0.5 * (lo[0] + hi[0]), 0.5 * (lo[1] + hi[1])]
                    }
                };
                ops::crop_cylinder(name, cloud, centre, *radius, (*zmin, *zmax))
            }
            Cut::Box { min, max, outside } => ops::crop_box(name, cloud, *min, *max, *outside),
            Cut::Polygon { origin, view_proj, size, corners, outside } => ops::crop_polygon(name, cloud, *origin, view_proj, *size, corners, *outside),
        }
    }

    fn document(&self) -> Value {
        match self {
            Cut::Circle { centre, radius, zmin, zmax } => json!({ "circle": { "centre": centre, "radius": radius, "zmin": zmin, "zmax": zmax } }),
            Cut::Box { min, max, outside } => json!({ "box": { "min": min, "max": max, "outside": outside } }),
            Cut::Polygon { origin, view_proj, size, corners, outside } => json!({ "polygon": { "origin": origin, "view_proj": view_proj, "size": size, "corners": corners, "outside": outside } }),
        }
    }

    fn from_document(doc: &Value) -> Result<Cut, String> {
        fn take<T: serde::de::DeserializeOwned>(v: &Value, key: &str) -> Result<T, String> {
            serde_json::from_value(v.get(key).cloned().unwrap_or(Value::Null)).map_err(|e| format!("the crop of the batch: {key}: {e}"))
        }
        if let Some(c) = doc.get("circle") {
            Ok(Cut::Circle { centre: take(c, "centre")?, radius: take(c, "radius")?, zmin: take(c, "zmin")?, zmax: take(c, "zmax")? })
        } else if let Some(b) = doc.get("box") {
            Ok(Cut::Box { min: take(b, "min")?, max: take(b, "max")?, outside: take(b, "outside")? })
        } else if let Some(p) = doc.get("polygon") {
            Ok(Cut::Polygon { origin: take(p, "origin")?, view_proj: take(p, "view_proj")?, size: take(p, "size")?, corners: take(p, "corners")?, outside: take(p, "outside")? })
        } else {
            Err("the crop of the batch is neither a circle, a box nor a polygon".into())
        }
    }

    /// The crop in a line, for the window.
    fn says(&self) -> String {
        match self {
            Cut::Circle { .. } => "a circle".into(),
            Cut::Box { min, max, outside } => format!("{} the box x {:.2} to {:.2}, y {:.2} to {:.2}, z {:.2} to {:.2}", if *outside { "outside" } else { "inside" }, min[0], max[0], min[1], max[1], min[2], max[2]),
            Cut::Polygon { corners, outside, .. } => format!("{} the polygon of {} corners, as drawn in the view", if *outside { "outside" } else { "inside" }, corners.len()),
        }
    }
}

/// What a batch does.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct Plan {
    pub inputs: Vec<PathBuf>,
    /// The steps to run, of [`STEPS`] and in that order.
    pub steps: Vec<Next>,
    /// What the crop keeps, where it is one of the steps.
    pub crop: Cut,
    /// Where the results go; beside each input when not given.
    pub out_dir: Option<PathBuf>,
    /// Write the cloud with the attributes the steps gave it, in this format.
    pub cloud: bool,
    pub cloud_format: String,
    /// Write the tree table, the terrain model, and the structure models (table and cylinders).
    pub trees: bool,
    pub terrain: bool,
    pub models: bool,
    /// Leave each file's layer open when it is done. They add up in memory.
    pub keep_layers: bool,
}

impl Default for Plan {
    fn default() -> Self {
        Plan { inputs: Vec::new(), steps: vec![Next::Ground, Next::Stems, Next::Segment, Next::Prune], crop: Cut::default(), out_dir: None, cloud: true, cloud_format: "laz".into(), trees: true, terrain: false, models: true, keep_layers: false }
    }
}

impl Plan {
    /// The plan as a JSON document, with the settings it is to run under.
    pub fn document(&self, settings: &Value) -> Value {
        let steps: Vec<&str> = STEPS.iter().filter(|(s, ..)| self.steps.contains(s)).map(|(_, name, _)| *name).collect();
        json!({
            "sylva_gui_batch": 1,
            "inputs": self.inputs.iter().map(|p| p.display().to_string()).collect::<Vec<_>>(),
            "steps": steps,
            "crop": self.crop.document(),
            "output_folder": self.out_dir.as_ref().map(|p| p.display().to_string()),
            "write": { "cloud": self.cloud, "cloud_format": self.cloud_format, "trees": self.trees, "terrain": self.terrain, "models": self.models },
            "keep_layers": self.keep_layers,
            "settings": settings,
        })
    }

    /// Read a plan from a document written by [`Self::document`]. A step it
    /// does not know is an error: a plan must not run as something else.
    pub fn from_document(doc: &Value) -> Result<Plan, String> {
        if doc.get("sylva_gui_batch").is_none() {
            return Err("this is not a batch file of sylva-gui: it holds no 'sylva_gui_batch'".into());
        }
        let list = |key: &str| doc.get(key).and_then(Value::as_array).cloned().unwrap_or_default();
        let mut steps = Vec::new();
        for name in list("steps") {
            let name = name.as_str().unwrap_or_default().to_string();
            match STEPS.iter().find(|(_, n, _)| *n == name) {
                Some((step, ..)) => steps.push(*step),
                None => return Err(format!("unknown step {name:?}; the steps are {}", STEPS.map(|(_, n, _)| n).join(", "))),
            }
        }
        steps.sort_by_key(|s| STEPS.iter().position(|(o, ..)| o == s));
        steps.dedup();
        let write = doc.get("write").cloned().unwrap_or(Value::Null);
        let flag = |key: &str, default: bool| write.get(key).and_then(Value::as_bool).unwrap_or(default);
        let base = Plan::default();
        Ok(Plan {
            inputs: list("inputs").iter().filter_map(Value::as_str).map(PathBuf::from).collect(),
            crop: match doc.get("crop") {
                Some(c) => Cut::from_document(c)?,
                // Without its crop a batch would run on the whole of each file.
                None if steps.contains(&Next::Crop) => return Err("the batch crops, and does not say to what: it holds no 'crop'".into()),
                None => Cut::default(),
            },
            steps,
            out_dir: doc.get("output_folder").and_then(Value::as_str).filter(|s| !s.is_empty()).map(PathBuf::from),
            cloud: flag("cloud", base.cloud),
            cloud_format: write.get("cloud_format").and_then(Value::as_str).unwrap_or(&base.cloud_format).to_string(),
            trees: flag("trees", base.trees),
            terrain: flag("terrain", base.terrain),
            models: flag("models", base.models),
            keep_layers: doc.get("keep_layers").and_then(Value::as_bool).unwrap_or(false),
        })
    }

    /// Where the results of `input` go, and the stem their names begin with.
    pub fn target(&self, input: &Path) -> (PathBuf, String) {
        let dir = self.out_dir.clone().unwrap_or_else(|| input.parent().map(Path::to_path_buf).unwrap_or_default());
        (dir, input.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_else(|| "cloud".into()))
    }

    /// What is wrong with the plan, if it cannot be run as it stands.
    pub fn problem(&self) -> Option<String> {
        if self.inputs.is_empty() {
            return Some("Add the files to process".into());
        }
        if !(self.cloud || self.trees || self.terrain || self.models) {
            return Some("Choose something to write: a batch that writes nothing leaves nothing".into());
        }
        let has = |s: Next| self.steps.contains(&s);
        for (step, needs, what) in [(Next::Segment, Next::Stems, "segmenting needs the stems"), (Next::Prune, Next::Segment, "pruning needs the segmented trees"), (Next::Crowns, Next::Segment, "crown metrics need the segmented trees"), (Next::Qsm, Next::Segment, "structure models need the segmented trees")] {
            // A file that already carries the results of an earlier run can skip the step; one that does not will say so.
            if has(step) && !has(needs) && needs == Next::Stems {
                return Some(format!("Add the step before: {what}"));
            }
        }
        None
    }

    /// What is wrong with the plan under the settings it would run with.
    pub fn problem_with(&self, params: &super::Params) -> Option<String> {
        if let Some(problem) = self.problem() {
            return Some(problem);
        }
        let has = |s: Next| self.steps.contains(&s);
        if has(Next::FilterHeights) && !has(Next::Ground) {
            return Some("Add the step before: filtering after heights needs Ground and heights. Files that carry heights already can use Filter points".into());
        }
        if has(Next::Filter) || has(Next::FilterHeights) {
            if params.expression.trim().is_empty() {
                return Some("Say which points the filter keeps".into());
            }
            if let Err(e) = sylva_rs::geo::masks::Expr::parse(&params.expression) {
                return Some(format!("The filter cannot be read: {e}"));
            }
        }
        None
    }

    /// The `sylva` commands that do what the plan does, as a shell script.
    pub fn script(&self, params: &super::Params) -> String {
        let has = |s: Next| self.steps.contains(&s);
        let mut tools = Vec::new();
        if has(Next::Voxel) {
            tools.push(commands::Tool::Downsample);
        }
        if has(Next::Ground) {
            tools.push(commands::Tool::Ground);
        }
        if has(Next::Stems) || has(Next::Segment) || has(Next::Prune) {
            tools.push(commands::Tool::Trees);
        }
        if has(Next::Qsm) {
            tools.push(commands::Tool::Qsm);
        }
        let mut out = String::from("#!/bin/sh\n# The sylva commands of a batch of sylva-gui. Results are written beside each input.\nset -e\n");
        let mut notes: Vec<String> = Vec::new();
        let mut lines = Vec::new();
        for input in &self.inputs {
            let mut input = input.clone();
            for tool in &tools {
                let command = commands::command(*tool, params, Some(&input));
                if *tool == commands::Tool::Downsample {
                    // The commands after it read the file it writes.
                    input = commands::thinned(&input);
                }
                for note in command.notes {
                    if !notes.contains(&note) {
                        notes.push(note);
                    }
                }
                lines.push(command.line);
            }
            lines.push(String::new());
        }
        let missing: Vec<&str> = STEPS.iter().filter(|(s, ..)| has(*s) && matches!(s, Next::Crop | Next::Filter | Next::Outliers | Next::Random | Next::FilterHeights | Next::Crowns | Next::Understorey | Next::LeafWood)).map(|(.., label)| *label).collect();
        if !missing.is_empty() {
            notes.push(format!("No sylva command runs these steps of the batch: {}", missing.join(", ")));
        }
        for note in notes {
            out.push_str(&format!("# {note}\n"));
        }
        out.push('\n');
        out.push_str(lines.join("\n").trim_end());
        out.push('\n');
        out
    }
}

/// What a layer holds that a batch writes.
pub(super) struct Results {
    pub cloud: std::sync::Arc<sylva_rs::PointCloud>,
    pub trees: Vec<sylva_rs::trees::Tree>,
    pub crowns: std::collections::BTreeMap<i64, [f64; 4]>,
    pub dtm: Option<sylva_rs::Raster>,
    pub qsm: Option<Box<crate::analysis::QsmSet>>,
}

/// Write the results of one file as the plan asks, and say what was written.
pub(super) fn write_results(plan: &Plan, input: &Path, r: &Results) -> ops::OpResult {
    let (dir, stem) = plan.target(input);
    std::fs::create_dir_all(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    let mut wrote = Vec::new();
    if plan.cloud {
        let path = dir.join(format!("{stem}_processed.{}", plan.cloud_format.trim_start_matches('.')));
        if path == input {
            return Err(format!("{} would be written over its own input", path.display()));
        }
        sylva_rs::io::write(&r.cloud, &path).map_err(|e| format!("{}: {e}", path.display()))?;
        wrote.push(crate::ops::file_name(&path));
    }
    if plan.trees && !r.trees.is_empty() {
        let path = dir.join(format!("{stem}_trees.csv"));
        std::fs::write(&path, ops::trees_csv(&r.trees, &r.crowns)).map_err(|e| format!("{}: {e}", path.display()))?;
        wrote.push(crate::ops::file_name(&path));
    }
    if let (true, Some(dtm)) = (plan.terrain, &r.dtm) {
        let path = dir.join(format!("{stem}_dtm.tif"));
        ops::export_dtm(dtm, &path)?;
        wrote.push(crate::ops::file_name(&path));
    }
    if let (true, Some(set)) = (plan.models, &r.qsm) {
        let table = dir.join(format!("{stem}_qsm.csv"));
        crate::analysis::export_qsm_table(set, &table)?;
        let cylinders = dir.join(format!("{stem}_cylinders"));
        std::fs::create_dir_all(&cylinders).map_err(|e| format!("{}: {e}", cylinders.display()))?;
        crate::analysis::export_qsm_cylinders(set, &cylinders)?;
        wrote.extend([crate::ops::file_name(&table), format!("{stem}_cylinders/")]);
    }
    if wrote.is_empty() {
        return Err("the steps left nothing of what the batch was to write".into());
    }
    Ok(Outcome::Note(format!("{} trees; wrote {} to {}", r.trees.len(), wrote.join(", "), dir.display())))
}

/// Where a running batch stands with the file in hand.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Stage {
    Reading,
    Steps(u64),
    Writing(u64),
}

/// A batch on its way.
pub(super) struct Run {
    pub plan: Plan,
    /// The index of the file in hand, and where it stands.
    pub at: usize,
    pub stage: Stage,
    /// What came of each file done: its message, or its error.
    pub done: Vec<Result<String, String>>,
    pub started: std::time::Instant,
}

/// The files of a batch that has ended, and what came of each one that was reached.
pub(super) type Report = (Vec<PathBuf>, Vec<Result<String, String>>);

/// The name the job that writes a file's results runs under.
const WRITING: &str = "Batch: writing results";

impl App {
    pub(super) fn start_batch(&mut self, plan: Plan) {
        if let Some(problem) = plan.problem_with(&self.params) {
            self.note(true, problem);
            return;
        }
        self.note(false, format!("Batch of {} files started", plan.inputs.len()));
        self.batch = Some(Run { plan, at: 0, stage: Stage::Reading, done: Vec::new(), started: std::time::Instant::now() });
        self.batch_read();
    }

    /// Read the file the batch stands at, or end the batch when there is none.
    fn batch_read(&mut self) {
        let Some(run) = self.batch.as_mut() else { return };
        match run.plan.inputs.get(run.at).cloned() {
            Some(path) => {
                run.stage = Stage::Reading;
                self.jobs.push(format!("Batch {} of {}: reading {}", run.at + 1, run.plan.inputs.len(), ops::file_name(&path)), move || ops::load(&path));
            }
            None => {
                let failed = run.done.iter().filter(|r| r.is_err()).count();
                let summary = format!("Batch finished in {:.0} s: {} of {} files done{}", run.started.elapsed().as_secs_f64(), run.done.len() - failed, run.done.len(), if failed > 0 { format!(", {failed} failed") } else { String::new() });
                self.batch_report = self.batch.take().map(|r| (r.plan.inputs, r.done));
                self.note(failed > 0, summary);
            }
        }
    }

    /// A layer was read while a batch waits for one: it is the batch's, and its steps begin.
    pub(super) fn batch_layer(&mut self, id: u64) -> bool {
        let Some(run) = self.batch.as_mut().filter(|r| r.stage == Stage::Reading) else { return false };
        run.stage = Stage::Steps(id);
        let steps: std::collections::VecDeque<Next> = STEPS.iter().map(|(s, ..)| *s).filter(|s| run.plan.steps.contains(s)).collect();
        self.workflow.push((id, steps));
        true
    }

    /// A step of the batch left the points of its layer as the new layer
    /// `id`, which takes the place of the old one: its name, its file, its
    /// terrain model and the steps still to run. The layer to go on with.
    pub(super) fn batch_thinned(&mut self, id: u64) -> u64 {
        let Some(run) = self.batch.as_mut() else { return id };
        let Stage::Steps(old) = run.stage else { return id };
        let Some((name, path, dtm)) = self.viewer.layer(old).map(|l| (l.name.clone(), l.path.clone(), l.dtm.clone())) else { return id };
        run.stage = Stage::Steps(id);
        for (layer, _) in self.workflow.iter_mut().filter(|(l, _)| *l == old) {
            *layer = id;
        }
        if let Some(l) = self.viewer.layer_mut(id) {
            (l.name, l.path, l.dtm) = (name, path, dtm);
            l.unsaved = true;
            l.overlay_stale = true;
        }
        let selected = self.selected == Some(old);
        self.remove_layer(old);
        if selected {
            (self.selected, self.selected_before) = (Some(id), Some(id));
        }
        id
    }

    /// The steps of a layer have run: if it is the batch's, write its results.
    pub(super) fn batch_steps_done(&mut self, id: u64) {
        let Some(run) = self.batch.as_mut().filter(|r| r.stage == Stage::Steps(id)) else { return };
        let Some(layer) = self.viewer.layer(id) else { return };
        run.stage = Stage::Writing(id);
        let results = Results { cloud: layer.cloud.clone(), trees: layer.trees.clone(), crowns: layer.crowns.clone(), dtm: layer.dtm.clone(), qsm: layer.qsm.clone() };
        let (plan, input) = (run.plan.clone(), run.plan.inputs[run.at].clone());
        self.jobs.push(WRITING, move || write_results(&plan, &input, &results));
    }

    /// A job ended while a batch runs. With `Ok`, the message of a job that
    /// wrote a file's results; with `Err`, what stopped the file in hand.
    /// The file is closed and the next one read.
    pub(super) fn batch_job_done(&mut self, name: &str, result: Result<&str, &str>) {
        let Some(run) = self.batch.as_mut() else { return };
        match result {
            Ok(_) if name != WRITING => return,
            Ok(message) => run.done.push(Ok(message.to_string())),
            Err(e) => run.done.push(Err(format!("{name}: {e}"))),
        }
        let layer = match run.stage {
            Stage::Steps(id) | Stage::Writing(id) => Some(id),
            Stage::Reading => None,
        };
        run.at += 1;
        let keep = run.plan.keep_layers;
        if let Some(id) = layer.filter(|_| !keep) {
            self.remove_layer(id);
        }
        self.batch_read();
    }

    /// A cancelled job ends the batch where it stands.
    pub(super) fn batch_cancelled(&mut self) {
        if let Some(run) = self.batch.take() {
            self.note(false, format!("Batch stopped at file {} of {}", run.at + 1, run.plan.inputs.len()));
            self.batch_report = Some((run.plan.inputs, run.done));
        }
    }

    fn save_batch(&mut self) {
        let Some(path) = rfd::FileDialog::new().set_file_name("sylva-batch.json").add_filter("Batch", &["json"]).save_file() else { return };
        let text = serde_json::to_string_pretty(&self.batch_plan.document(&self.settings_document())).unwrap_or_default() + "\n";
        match std::fs::write(&path, text) {
            Ok(()) => self.note(false, format!("Wrote the batch and its settings to {}", path.display())),
            Err(e) => self.note(true, format!("{}: {e}", path.display())),
        }
    }

    /// Take a batch, and the settings it was saved with, from a file.
    pub fn load_batch(&mut self, path: &Path) -> Result<(), String> {
        let text = std::fs::read_to_string(path).map_err(|e| e.to_string())?;
        let doc: Value = serde_json::from_str(&text).map_err(|e| format!("not valid JSON: {e}"))?;
        let plan = Plan::from_document(&doc)?;
        if let Some(settings) = doc.get("settings").filter(|s| s.is_object()) {
            self.take_settings(settings)?;
        }
        self.batch_plan = plan;
        self.show_batch = true;
        Ok(())
    }

    /// Run the batch of a file as soon as the interface is up (`--batch`).
    pub fn run_batch_file(&mut self, path: &Path) {
        match self.load_batch(path) {
            Ok(()) => self.start_batch(self.batch_plan.clone()),
            Err(e) => self.note(true, format!("{}: {e}", path.display())),
        }
    }

    /// The window where a batch is put together, run and watched.
    pub(super) fn batch_window(&mut self, ctx: &egui::Context) {
        let mut open = self.show_batch;
        let running = self.batch.is_some();
        let (mut start, mut save, mut load, mut copy, mut stop) = (false, false, false, false, false);
        egui::Window::new("Batch jobs").open(&mut open).default_width(520.0).show(ctx, |ui| {
            ui.label("Run the same steps on many files, one after another, with the settings of the tools as they stand. Each file is read, processed, written and closed before the next.");
            ui.add_space(4.0);
            let plan = &mut self.batch_plan;
            ui.add_enabled_ui(!running, |ui| {
                ui.horizontal(|ui| {
                    ui.strong(format!("Files ({})", plan.inputs.len()));
                    if ui.button("Add files…").clicked() {
                        if let Some(paths) = rfd::FileDialog::new().add_filter("Point clouds", &["las", "laz", "ply", "pcd", "e57", "xyz", "txt", "csv"]).pick_files() {
                            for p in paths {
                                if !plan.inputs.contains(&p) {
                                    plan.inputs.push(p);
                                }
                            }
                        }
                    }
                    if ui.button("Add folder…").on_hover_text("Every LAS, LAZ and PLY file of a folder").clicked() {
                        if let Some(dir) = rfd::FileDialog::new().pick_folder() {
                            for p in clouds_in(&dir) {
                                if !plan.inputs.contains(&p) {
                                    plan.inputs.push(p);
                                }
                            }
                        }
                    }
                    if ui.add_enabled(!plan.inputs.is_empty(), egui::Button::new("Clear")).clicked() {
                        plan.inputs.clear();
                    }
                });
                egui::ScrollArea::vertical().id_salt("batch files").max_height(120.0).show(ui, |ui| {
                    let mut drop = None;
                    for (k, p) in plan.inputs.iter().enumerate() {
                        ui.horizontal(|ui| {
                            if ui.small_button("×").on_hover_text("Take this file out of the batch").clicked() {
                                drop = Some(k);
                            }
                            ui.label(p.display().to_string());
                        });
                    }
                    if let Some(k) = drop {
                        plan.inputs.remove(k);
                    }
                    if plan.inputs.is_empty() {
                        ui.weak("No files yet.");
                    }
                });
                ui.separator();
                ui.strong("Steps");
                ui.horizontal_wrapped(|ui| {
                    for (step, _, label) in STEPS {
                        let mut on = plan.steps.contains(&step);
                        if ui.checkbox(&mut on, label).changed() {
                            plan.steps.retain(|s| *s != step);
                            if on {
                                plan.steps.push(step);
                            }
                        }
                    }
                });
                ui.weak("The steps run in this order, each with the settings of its tool in the panel on the right; those of the first ones are here too.");
                let has = |s: Next| plan.steps.contains(&s);
                let (crop, filter) = (has(Next::Crop), has(Next::Filter) || has(Next::FilterHeights));
                let p = &mut self.params;
                if crop {
                    ui.horizontal_wrapped(|ui| {
                        ui.label("Crop to");
                        let circle = matches!(plan.crop, Cut::Circle { .. });
                        if ui.selectable_label(circle, "a circle").clicked() && !circle {
                            plan.crop = Cut::default();
                        }
                        let drawn = self.crop.as_ref().and_then(|tool| Cut::drawn(tool, self.viewer.origin.unwrap_or([0.0; 3]), self.crop_outside));
                        if ui.add_enabled(drawn.is_some(), egui::Button::selectable(!circle, "the shape drawn in the view")).on_hover_text("Take up the box or polygon of the crop tool as it stands; the same place is cut from every file").on_disabled_hover_text("Place a box or draw a polygon with the crop tool first").clicked() {
                            plan.crop = drawn.unwrap_or_default();
                        }
                        if !circle {
                            ui.label(plan.crop.says());
                        }
                    });
                    if let Cut::Circle { centre, radius, zmin, zmax } = &mut plan.crop {
                        ui.horizontal_wrapped(|ui| {
                            ui.add(egui::DragValue::new(radius).range(0.1..=100_000.0).speed(0.1).prefix("radius ").suffix(" m"));
                            let mut own = centre.is_none();
                            if ui.checkbox(&mut own, "about the middle of each file").on_hover_text("The middle of the extent of its points. Off: about the same place for every file").changed() {
                                *centre = (!own).then_some(p.crop_centre);
                            }
                            if let Some(c) = centre {
                                ui.add(egui::DragValue::new(&mut c[0]).speed(0.1).prefix("x "));
                                ui.add(egui::DragValue::new(&mut c[1]).speed(0.1).prefix("y "));
                            }
                            for (limit, what) in [(zmin, "from z"), (zmax, "to z")] {
                                let mut on = limit.is_some();
                                if ui.checkbox(&mut on, what).changed() {
                                    *limit = on.then_some(0.0);
                                }
                                if let Some(z) = limit {
                                    ui.add(egui::DragValue::new(z).speed(0.1).suffix(" m"));
                                }
                            }
                        });
                    }
                }
                if filter {
                    ui.horizontal(|ui| {
                        ui.label("Keep where");
                        ui.add(egui::TextEdit::singleline(&mut p.expression).hint_text("height > 2 & classification != 2").desired_width(f32::INFINITY)).on_hover_text("Filter points runs before the ground is found, on what the file holds; Filter after heights can use height and the ground class of this batch");
                    });
                }
                ui.horizontal_wrapped(|ui| {
                    if plan.steps.contains(&Next::Outliers) {
                        ui.label("Outliers:");
                        ui.add(egui::DragValue::new(&mut p.outlier_k).range(2..=200).prefix("k "));
                        ui.add(egui::DragValue::new(&mut p.outlier_ratio).range(0.1..=10.0).speed(0.05).prefix("σ "));
                    }
                    if plan.steps.contains(&Next::Voxel) {
                        ui.label("Voxel:");
                        ui.add(egui::DragValue::new(&mut p.voxel_size).range(0.001..=10.0).speed(0.005).suffix(" m"));
                    }
                    if plan.steps.contains(&Next::Random) {
                        ui.label("Random:");
                        ui.add(egui::DragValue::new(&mut p.random_points).range(1..=usize::MAX).speed(10_000.0).suffix(" points"));
                    }
                });
                ui.separator();
                ui.strong("Write");
                ui.horizontal_wrapped(|ui| {
                    ui.checkbox(&mut plan.cloud, "the cloud with its new attributes, as");
                    egui::ComboBox::from_id_salt("batch format").selected_text(plan.cloud_format.clone()).width(60.0).show_ui(ui, |ui| {
                        for f in ["laz", "las", "ply"] {
                            ui.selectable_value(&mut plan.cloud_format, f.to_string(), f);
                        }
                    });
                    ui.checkbox(&mut plan.trees, "the tree table");
                    ui.checkbox(&mut plan.terrain, "the terrain model");
                    ui.checkbox(&mut plan.models, "the structure models");
                });
                ui.horizontal(|ui| {
                    ui.label("to");
                    ui.monospace(plan.out_dir.as_ref().map_or_else(|| "the folder of each file".to_string(), |d| d.display().to_string()));
                    if ui.button("Choose folder…").clicked() {
                        if let Some(dir) = rfd::FileDialog::new().pick_folder() {
                            plan.out_dir = Some(dir);
                        }
                    }
                    if ui.add_enabled(plan.out_dir.is_some(), egui::Button::new("Beside each file")).clicked() {
                        plan.out_dir = None;
                    }
                });
                ui.weak("Names begin with the name of the file: plot_processed.laz, plot_trees.csv, plot_dtm.tif, plot_qsm.csv, plot_cylinders/.");
                ui.checkbox(&mut plan.keep_layers, "Keep every file open as a layer when it is done").on_hover_text("To look at the results afterwards. The clouds add up in memory, so leave it off for a long batch");
            });
            ui.separator();
            let problem = plan.problem_with(&self.params);
            ui.horizontal(|ui| {
                if running {
                    stop = ui.button("Stop").on_hover_text("Stop after the step that is running").clicked();
                } else {
                    start = ui.add_enabled(problem.is_none() && !self.jobs.busy(), egui::Button::new("Run the batch")).on_disabled_hover_text(problem.clone().unwrap_or_else(|| "Wait for the running step to finish".into())).clicked();
                }
                save = ui.button("Save batch…").on_hover_text("The files, steps and outputs with the settings of every tool, as one JSON file: sylva-gui --batch FILE runs it").clicked();
                load = ui.add_enabled(!running, egui::Button::new("Load batch…")).clicked();
                copy = ui.button("Copy commands").on_hover_text("The sylva commands that do what this batch does, as a shell script, for running without the interface").clicked();
            });
            if let (Some(problem), false) = (&problem, running) {
                ui.weak(problem);
            }
            if let Some(run) = &self.batch {
                let n = run.plan.inputs.len();
                ui.add(egui::ProgressBar::new(run.at as f32 / n.max(1) as f32).text(format!("File {} of {}: {}", (run.at + 1).min(n), n, run.plan.inputs.get(run.at).map(|p| ops::file_name(p)).unwrap_or_default())));
            }
            let (inputs, done): (&[PathBuf], &[Result<String, String>]) = match (&self.batch, &self.batch_report) {
                (Some(run), _) => (&run.plan.inputs, &run.done),
                (None, Some((inputs, done))) => (inputs, done),
                (None, None) => (&[], &[]),
            };
            if !done.is_empty() {
                ui.separator();
                egui::ScrollArea::vertical().id_salt("batch results").max_height(160.0).show(ui, |ui| {
                    for (path, result) in inputs.iter().zip(done) {
                        match result {
                            Ok(message) => ui.label(format!("{}: {message}", ops::file_name(path))),
                            Err(e) => ui.colored_label(Color32::from_rgb(240, 110, 100), format!("{}: {e}", ops::file_name(path))),
                        };
                    }
                });
            }
        });
        self.show_batch = open;
        if start {
            self.start_batch(self.batch_plan.clone());
        }
        if stop {
            self.jobs.cancel();
        }
        if save {
            self.save_batch();
        }
        if load {
            if let Some(path) = rfd::FileDialog::new().add_filter("Batch", &["json"]).pick_file() {
                if let Err(e) = self.load_batch(&path) {
                    self.note(true, format!("{}: {e}", path.display()));
                }
            }
        }
        if copy {
            let script = self.batch_plan.script(&self.params);
            ctx.copy_text(script.clone());
            self.note(false, format!("Copied the commands of the batch to the clipboard:\n{script}"));
        }
    }
}

/// The point clouds of a folder, by name.
pub(super) fn clouds_in(dir: &Path) -> Vec<PathBuf> {
    let mut found: Vec<PathBuf> = std::fs::read_dir(dir)
        .into_iter()
        .flatten()
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.is_file() && p.extension().is_some_and(|e| ["las", "laz", "ply"].iter().any(|x| e.eq_ignore_ascii_case(x))))
        .collect();
    found.sort();
    found
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_plan_is_written_and_read_back() {
        let plan = Plan { inputs: vec!["/data/a.laz".into(), "/data/b.laz".into()], steps: vec![Next::Ground, Next::Stems, Next::Segment, Next::Qsm], crop: Cut::Box { min: [1.0, 2.0, 3.0], max: [4.5, 5.0, 6.0], outside: true }, out_dir: Some("/out".into()), cloud: false, cloud_format: "ply".into(), trees: true, terrain: true, models: false, keep_layers: true };
        let doc = plan.document(&json!({ "tools": {} }));
        assert_eq!(doc["steps"], json!(["ground", "stems", "segment", "models"]));
        assert_eq!(doc["settings"], json!({ "tools": {} }));
        assert_eq!(Plan::from_document(&doc).unwrap(), plan);
        for crop in [Cut::default(), Cut::Circle { centre: Some([1.5, -2.0]), radius: 7.0, zmin: Some(0.5), zmax: None }, Cut::Polygon { origin: [1.0, 2.0, 0.0], view_proj: [[0.1, 0.2, 0.3, 0.4]; 4], size: [800.0, 600.0], corners: vec![[1.0, 2.0], [3.0, 4.0], [5.0, 6.5]], outside: false }] {
            let plan = Plan { crop, ..plan.clone() };
            let text = plan.document(&json!({})).to_string();
            assert_eq!(Plan::from_document(&serde_json::from_str(&text).unwrap()).unwrap(), plan);
        }
        assert!(Plan::from_document(&json!({ "sylva_gui_batch": 1, "steps": ["crop"] })).unwrap_err().contains("crop"), "a crop to nothing known");
        // The steps of a file run in the order of the pipeline, whatever order it gives them in.
        let shuffled = json!({ "sylva_gui_batch": 1, "inputs": ["x.laz"], "steps": ["prune", "ground", "stems", "segment", "ground"] });
        assert_eq!(Plan::from_document(&shuffled).unwrap().steps, vec![Next::Ground, Next::Stems, Next::Segment, Next::Prune]);
        assert!(Plan::from_document(&json!({ "sylva_gui_batch": 1, "steps": ["polish"] })).unwrap_err().contains("unknown step"));
        assert!(Plan::from_document(&json!({ "steps": [] })).is_err());

        assert_eq!(plan.target(Path::new("/data/a.laz")), (PathBuf::from("/out"), "a".to_string()));
        assert_eq!(Plan::default().target(Path::new("/data/a.laz")), (PathBuf::from("/data"), "a".to_string()));
        assert!(Plan::default().problem().unwrap().contains("Add the files"));
        assert!(Plan { cloud: false, trees: false, models: false, ..plan.clone() }.problem().is_none(), "the terrain model is still written");
        assert!(Plan { steps: vec![Next::Ground, Next::Segment], ..plan.clone() }.problem().unwrap().contains("stems"));
    }

    #[test]
    fn a_filter_is_checked_before_the_batch_runs() {
        let mut params = super::super::Params::default();
        let plan = |steps: &[Next]| Plan { inputs: vec!["/data/a.laz".into()], steps: steps.to_vec(), ..Default::default() };
        params.expression = "height > > 2".into();
        assert!(plan(&[Next::Ground]).problem_with(&params).is_none(), "the filter is not used");
        assert!(plan(&[Next::Filter]).problem_with(&params).unwrap().contains("cannot be read"));
        params.expression = " ".into();
        assert!(plan(&[Next::Filter]).problem_with(&params).is_some());
        params.expression = "height > 2".into();
        assert!(plan(&[Next::Ground, Next::FilterHeights]).problem_with(&params).is_none());
        assert!(plan(&[Next::FilterHeights]).problem_with(&params).unwrap().contains("Ground"));
        // The commands after the thinning read what it wrote; the other steps are named as missing.
        let script = plan(&[Next::Crop, Next::Voxel, Next::Ground]).script(&params);
        assert!(script.contains("sylva convert /data/a.laz /data/a_thinned.laz") && script.contains("sylva ground /data/a_thinned.laz"), "{script}");
        assert!(script.contains("No sylva command runs these steps of the batch: Crop"), "{script}");
    }

    #[test]
    fn a_plan_gives_its_commands() {
        let plan = Plan { inputs: vec!["/data/a.laz".into(), "/data/b c.laz".into()], steps: vec![Next::Ground, Next::Stems, Next::Segment, Next::Prune, Next::Crowns, Next::Qsm], ..Default::default() };
        let script = plan.script(&super::super::Params::default());
        assert!(script.starts_with("#!/bin/sh\n"));
        assert_eq!(script.matches("sylva ground ").count(), 2);
        assert_eq!(script.matches("sylva trees ").count(), 2);
        assert_eq!(script.matches("sylva qsm-plot ").count(), 2);
        assert!(script.contains("sylva ground '/data/b c.laz' '/data/b c_norm.laz'"), "{script}");
        assert_eq!(script.matches("# Tree settings").count(), 1, "a note is given once");
        assert!(script.contains("No sylva command runs these steps of the batch: Crown metrics"));
        // Every command comes after the notes that qualify it.
        assert!(script.find("sylva ground").unwrap() > script.rfind("\n# ").unwrap());
    }
}
