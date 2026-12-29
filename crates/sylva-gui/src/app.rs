// Sylva: LiDAR processing for forest ecology and remote sensing research.
// Copyright (C) 2026 Tim Devereux, The University of Queensland.
// Free software under the GNU General Public License v3.0 or later;
// see the LICENSE file. There is no warranty, to the extent permitted by law.
//! The interface: layers and appearance on the left, the view in the middle,
//! processing tools on the right, the tree table and messages below.

use std::path::PathBuf;
use std::sync::Arc;

use eframe::egui::{self, Color32, Pos2, Rect, Sense, Stroke};
use eframe::egui::mutex::RwLock;
use eframe::{egui_wgpu, wgpu};
use sylva_rs::ground::{CsfParams, PmfParams};
use sylva_rs::trees::stems::StemParams;
use sylva_rs::trees::prune::PruneParams;
use sylva_rs::trees::SegmentParams;

use crate::camera::Camera;
use crate::colour::Ramp;
use crate::jobs::Jobs;
use crate::layer::{Layer, Product, Source};
use crate::ops::{self, GroundMethod, Outcome};
use crate::render::Renderer;
use crate::settings;
use crate::viewer::{Pick, Settings, Viewer};
use crate::ViewOptions;

#[path = "panels.rs"]
mod panels;

#[path = "bench.rs"]
mod bench;

#[path = "editor.rs"]
mod editor;

#[path = "ux.rs"]
mod ux;

#[path = "crop.rs"]
mod crop;

#[path = "commands.rs"]
mod commands;

#[path = "batch.rs"]
mod batch;

#[path = "session.rs"]
mod session;

#[path = "tools.rs"]
mod tools;

#[path = "filter.rs"]
mod filter;

#[path = "histogram.rs"]
mod histogram;

/// How long the camera must be still before the whole cloud is drawn again.
const REST: std::time::Duration = std::time::Duration::from_millis(200);

/// How many points are drawn while the camera moves, set from how long the
/// frames take on this machine; the whole cloud follows when the camera rests.
struct Pace {
    points: usize,
}

impl Default for Pace {
    fn default() -> Pace {
        Pace { points: 2_000_000 }
    }
}

impl Pace {
    /// Time allowed to draw a moving frame (s): what is left of a sixtieth of a second for the interface.
    const TARGET: f64 = 0.012;
    /// Never thinned below this many points.
    const MIN: usize = 250_000;

    /// The share of `shown` points to draw while moving.
    fn fraction(&self, shown: usize) -> f32 {
        if shown > self.points { self.points as f32 / shown as f32 } else { 1.0 }
    }

    /// A moving frame of `drawn` points took `seconds`; `thinned` if they were not all the points there are.
    fn timed(&mut self, drawn: usize, thinned: bool, seconds: f64) {
        let ratio = (Self::TARGET / seconds.max(1e-6)).clamp(0.5, 1.25);
        let want = drawn as f64 * ratio;
        let points = if thinned {
            // Half way there, so that one odd frame does not swing it.
            0.5 * (self.points as f64 + want)
        } else if ratio < 1.0 {
            want
        } else {
            return;
        };
        self.points = (points as usize).clamp(Self::MIN, 200_000_000);
    }
}

/// Parameters of the processing tools, as the panels hold them.
struct Params {
    voxel_size: f64,
    random_points: usize,
    outlier_k: usize,
    outlier_ratio: f64,
    crop_centre: [f64; 2],
    clean: ops::CleanSettings,
    crop_radius: f64,
    expression: String,
    /// A stem added by hand is fitted to the points within this distance of the point picked (m).
    stem_search: f64,
    use_pmf: bool,
    csf: CsfParams,
    pmf: PmfParams,
    dtm_resolution: f64,
    chm_resolution: f64,
    stems: StemParams,
    segment: SegmentParams,
    /// Percentile (0 to 100) of a tree's point heights that is its height.
    height_percentile: f64,
    prune: PruneParams,
    qsm: crate::analysis::QsmSettings,
    wood: crate::analysis::WoodSettings,
    angles: crate::analysis::AngleSettings,
    canopy: crate::analysis::CanopySettings,
    understorey: crate::analysis::UnderstoreySettings,
    quality: crate::analysis::QualitySettings,
    icp: sylva_rs::registration::IcpParams,
    icp_voxel: f64,
    distance_limit: f64,
    m3c2: sylva_rs::change::points::M3c2Params,
    survey: crate::survey::Settings,
    /// Where a scan is taken from, for pulses made from a layer.
    scan_origin: [f64; 3],
    scan: crate::pulses::ScanSettings,
    gap: crate::pulses::GapSettings,
    hemi: crate::pulses::HemiSettings,
    voxels: crate::pulses::VoxelSettings,
    /// Which voxels a voxel file holds.
    vox_file: sylva_rs::voxel::WriteOptions,
    leaves: crate::analysis::LeafSettings,
    epochs: crate::epochs::Settings,
}

// Where the circle to crop to and the scanner stand belongs to the cloud in hand, not to the next one.
crate::store_fields!(Params { voxel_size, random_points, outlier_k, outlier_ratio, clean, crop_radius, expression, stem_search, use_pmf, csf, pmf, dtm_resolution, chm_resolution, stems, segment, height_percentile, prune, qsm, wood, angles, canopy, understorey, quality, icp, icp_voxel, distance_limit, m3c2, survey, scan, gap, hemi, voxels, vox_file, leaves, epochs } skip { crop_centre, scan_origin });

impl Default for Params {
    fn default() -> Self {
        Params {
            voxel_size: 0.05,
            random_points: 1_000_000,
            outlier_k: 16,
            outlier_ratio: 2.0,
            crop_centre: [0.0, 0.0],
            clean: Default::default(),
            crop_radius: 20.0,
            expression: "height > 2".into(),
            stem_search: 0.5,
            use_pmf: false,
            csf: CsfParams::default(),
            pmf: PmfParams::default(),
            dtm_resolution: 0.5,
            chm_resolution: 0.5,
            // The library's 3 favours recall and leaves the false stems to later steps; shrubs and
            // foliage seldom give circles in five slices, one above the other.
            stems: StemParams { min_slices: 5, ..Default::default() },
            // Off in the library, where the tree list comes first; here the trees go on to structure
            // models, and the shrubs a tree would otherwise take are modelled as its branches.
            segment: SegmentParams { understorey_height: 10.0, ..Default::default() },
            // Squat stems are shrubs and stumps: no tree 0.2 m or more across is under ten diameters tall.
            height_percentile: 100.0,
            prune: PruneParams { min_slenderness: 10.0, ..Default::default() },
            qsm: Default::default(),
            wood: Default::default(),
            angles: Default::default(),
            canopy: Default::default(),
            understorey: Default::default(),
            quality: Default::default(),
            icp: sylva_rs::registration::IcpParams { method: "plane".into(), trim: 0.9, ..Default::default() },
            icp_voxel: 0.05,
            distance_limit: 1.0,
            m3c2: crate::analysis::m3c2_start(),
            survey: Default::default(),
            scan_origin: [0.0; 3],
            scan: Default::default(),
            gap: Default::default(),
            hemi: Default::default(),
            voxels: Default::default(),
            vox_file: Default::default(),
            leaves: Default::default(),
            epochs: Default::default(),
        }
    }
}

/// The colour of a tool's heading in the tools panel: one to a tool, so that
/// the eye finds where one ends and the next begins, and each bright enough
/// to read on the dark panel.
fn tool_colour(title: &str) -> Color32 {
    let [r, g, b] = match title {
        "Plot workflow" => [235, 235, 235],
        "Ground and heights" => [214, 170, 110],
        "Trees" => [120, 210, 120],
        "Subsample and clean" => [150, 185, 215],
        "Crop and filter" => [110, 165, 245],
        "Structure models (QSM)" => [245, 160, 80],
        "Pulse data" => [190, 150, 245],
        "Leaves and wood" => [175, 220, 90],
        "Canopy" => [80, 205, 190],
        "Understorey" => [200, 195, 100],
        "Register and merge" => [245, 140, 190],
        "Change" => [245, 120, 110],
        "Scanner positions" => [70, 170, 255],
        "Scan quality" => [240, 215, 90],
        _ => [220, 220, 220],
    };
    Color32::from_rgb(r, g, b)
}

/// The heading of a tool in the tools panel, in the tool's own colour.
fn tool_section(title: &str) -> egui::CollapsingHeader<'_> {
    egui::CollapsingHeader::new(egui::RichText::new(title).size(15.0).strong().color(tool_colour(title))).id_salt(title)
}

/// A rule in a tool's colour across the panel, above its heading.
fn tool_rule(ui: &mut egui::Ui, title: &str) {
    ui.add_space(6.0);
    let (rect, _) = ui.allocate_exact_size(egui::vec2(ui.available_width(), 2.0), Sense::hover());
    ui.painter().rect_filled(rect, 1.0, tool_colour(title).gamma_multiply(0.7));
    ui.add_space(1.0);
}

/// The name of one part of a tool, in the tool's colour but lighter in weight.
fn tool_part(ui: &mut egui::Ui, tool: &str, title: &str) {
    ui.label(egui::RichText::new(title).small().color(tool_colour(tool).gamma_multiply(0.85)));
}

/// A processing step on one layer, with the settings of the panels.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Next {
    // What a batch does to the points of a file before the rest.
    Crop,
    Filter,
    Outliers,
    Voxel,
    Random,
    Ground,
    /// The filter again, once the points have heights.
    FilterHeights,
    Stems,
    Segment,
    Prune,
    Crowns,
    Qsm,
    LeafWood,
    LeafAngles,
    Pad,
    Quality,
    Leaves,
    Gap,
    Hemi,
    Voxels,
    Understorey,
}

impl Next {
    /// The name of a step that takes the trees one by one, joining the
    /// labels of the points to the list of trees; None for the others.
    fn by_tree(self) -> Option<&'static str> {
        match self {
            Next::Prune => Some("Pruning trees"),
            Next::Crowns => Some("Crown metrics"),
            Next::Qsm => Some("Building structure models"),
            Next::LeafWood => Some("Separating leaves and wood"),
            Next::Leaves => Some("Placing leaves"),
            _ => None,
        }
    }
}

/// What the lower panel shows.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Tab {
    Trees,
    Models,
    Charts,
    Survey,
    Pictures,
    Epochs,
}

/// Columns of the tree table that can order it.
#[derive(Clone, Copy, PartialEq, Eq)]
enum TreeColumn {
    Id,
    Dbh,
    Height,
    Points,
    Quality,
}

/// What a frame was drawn from: redrawn only when this changes.
#[derive(Clone, PartialEq)]
struct Drawn {
    camera: Camera,
    settings: Settings,
    section: Option<crate::shapes::Section>,
    size: [u32; 2],
    /// Drawn with a share of the points, as the camera was moving.
    thinned: bool,
    visible: Vec<(u64, bool)>,
}

pub struct App {
    pub viewer: Viewer,
    jobs: Jobs,
    device: wgpu::Device,
    egui_renderer: Arc<RwLock<egui_wgpu::Renderer>>,
    texture: Option<(egui::TextureId, [u32; 2])>,
    drawn: Option<Drawn>,
    pace: Pace,
    /// When the camera last moved, until it has rested.
    moved: Option<std::time::Instant>,
    /// The last frame was drawn while moving.
    paced: bool,
    selected: Option<u64>,
    /// The selection as it stood when the running steps were asked for: if it differs, the user moved on.
    selected_before: Option<u64>,
    pick: Option<Pick>,
    /// The tools of the view: the one in hand and what it has under way.
    tools: tools::State,
    /// The thresholds the tables of results are shown under.
    filters: filter::Filters,
    /// The histogram of a layer's values: bars by the logarithm of the count,
    /// and the range being dragged out on it, from where the drag began.
    hist_log: bool,
    hist_drag: Option<(f64, f64)>,
    measure: Vec<[f64; 3]>,
    params: Params,
    log: Vec<(bool, String)>,
    show_log: bool,
    show_about: bool,
    show_controls: bool,
    /// The last step that failed, shown over the view until dismissed.
    alert: Option<String>,
    /// A question waiting for an answer before unsaved work is thrown away.
    confirm: Option<ux::Confirm>,
    /// The window is closing with the user's agreement.
    closing: bool,
    /// Layers on their way through a sequence of steps, with the steps still to come.
    workflow: Vec<(u64, std::collections::VecDeque<Next>)>,
    /// Steps to run on every cloud read at start.
    process_new: Vec<Next>,
    /// Lines the running step reports, collected from its thread.
    progress: Arc<std::sync::Mutex<Vec<String>>>,
    tab: Tab,
    pinned_tab: Option<Tab>,
    /// The product chosen in the layer list, with its layer.
    product: Option<(u64, Product)>,
    chart: usize,
    /// The other layer of a two-layer tool (the target of a registration, the second epoch).
    other: Option<u64>,
    /// The coregistration workspace is open in the place of the layers, and what it holds.
    show_coreg: bool,
    coreg: bench::Workspace,
    /// Files opened, the latest first; remembered between runs.
    recent: Vec<PathBuf>,
    /// Processor and memory use, for the status bar.
    usage: crate::usage::Usage,
    /// The window that reads RIEGL scans as pulses, the files chosen in it and how they are read.
    show_rxp: bool,
    /// The steps that ran, for the debug bundle.
    history: Vec<crate::bundle::Step>,
    /// The settings the last recorded step finished under.
    history_settings: serde_json::Value,
    /// The debug bundle window, and whether the bundle takes the points.
    show_bundle: bool,
    bundle_points: bool,
    rxp_files: Vec<PathBuf>,
    rxp: crate::pulses::RxpSettings,
    /// Simulate a scan of the first cloud read and run the pulse tools on it.
    demo_pulses: bool,
    picture: usize,
    /// The picture on screen as a texture, with the layer and title it was made from.
    picture_texture: Option<((u64, String, usize), egui::TextureHandle)>,
    /// Show the model change rather than the tree change in the epochs tab.
    epoch_models: bool,
    /// The layer whose segmentation is being edited by hand.
    editing: Option<u64>,
    /// The lasso being drawn, in pixels of the view.
    lasso: Vec<[f32; 2]>,
    /// What the left button does in the view while editing.
    edit_tool: editor::Tool,
    /// When and where the cluster tool was last clicked: a click on the same spot soon after grows the patch.
    cluster_chain: Option<(std::time::Instant, [f32; 2])>,
    /// What the last edit did, shown in the editor's panel.
    edit_status: String,
    /// The box or polygon being placed to crop to, and whether the crop keeps what is outside it.
    crop: Option<crop::Tool>,
    crop_outside: bool,
    /// Where the view was laid out in the last frame.
    view_rect: Rect,
    /// The tool whose command was asked for this frame, and whether that of the coregistration was.
    copy_command: Option<commands::Tool>,
    copy_coreg: bool,
    /// The batch being put together, the one that is running, and what came of the last one.
    batch_plan: batch::Plan,
    batch: Option<batch::Run>,
    batch_report: Option<batch::Report>,
    show_batch: bool,
    /// The scans chosen for coregistration.
    survey_source: Option<Arc<crate::survey::Source>>,
    /// Scene options from the command line, applied once the first clouds are in.
    start_view: Option<ViewOptions>,
    /// The project file of the session: where it was opened from or last saved to.
    project_path: Option<PathBuf>,
    /// The title the window was last given.
    window_title: String,
    tree_sort: (TreeColumn, bool),
}

/// The columns of the tree table a threshold can be set on; the last three
/// are there once the crowns are measured.
const TREE_COLUMNS: [&str; 8] = ["DBH (cm)", "Height (m)", "Points", "Lean (°)", "Quality", "Crown area (m²)", "Crown width (m)", "Crown base (m)"];

/// The values of a tree in [`TREE_COLUMNS`], in the units the table shows.
fn tree_values(t: &sylva_rs::trees::Tree, crown: Option<&[f64; 4]>) -> [f64; 8] {
    let crown = crown.copied().unwrap_or([f64::NAN; 4]);
    [t.dbh * 100.0, t.height, t.n_points as f64, t.lean_deg, t.quality, crown[0], crown[3], crown[1]]
}

fn count(n: usize) -> String {
    if n >= 10_000_000 {
        format!("{:.1} M", n as f64 / 1e6)
    } else if n >= 1_000_000 {
        format!("{:.2} M", n as f64 / 1e6)
    } else if n >= 10_000 {
        format!("{:.0} k", n as f64 / 1e3)
    } else {
        n.to_string()
    }
}

const CLOUD_EXTENSIONS: [&str; 11] = ["las", "laz", "ply", "xyz", "txt", "csv", "asc", "pts", "rxp", "rdbx", "parquet"];

impl App {
    pub fn new(device: wgpu::Device, queue: wgpu::Queue, egui_renderer: Arc<RwLock<egui_wgpu::Renderer>>, files: Vec<PathBuf>, start: crate::Start, view: ViewOptions) -> App {
        let mut app = App {
            viewer: Viewer::new(Some(Renderer::new(device.clone(), queue))),
            jobs: Jobs::default(),
            device,
            egui_renderer,
            texture: None,
            drawn: None,
            pace: Pace::default(),
            moved: None,
            paced: false,
            selected: None,
            selected_before: None,
            pick: None,
            tools: Default::default(),
            filters: Default::default(),
            hist_log: false,
            hist_drag: None,
            measure: Vec::new(),
            params: Params::default(),
            log: Vec::new(),
            show_log: false,
            show_about: false,
            show_controls: false,
            alert: None,
            confirm: None,
            closing: false,
            workflow: Vec::new(),
            process_new: match (start.process, start.analyse) {
                (_, true) => vec![Next::Ground, Next::Stems, Next::Segment, Next::Prune, Next::Crowns, Next::LeafWood, Next::LeafAngles, Next::Pad, Next::Quality, Next::Qsm, Next::Leaves],
                (true, false) => vec![Next::Ground, Next::Stems, Next::Segment, Next::Prune],
                (false, false) => Vec::new(),
            },
            progress: Default::default(),
            tab: Tab::Trees,
            pinned_tab: None,
            product: None,
            chart: 0,
            other: None,
            show_coreg: false,
            coreg: Default::default(),
            recent: Vec::new(),
            usage: Default::default(),
            show_rxp: false,
            history: Vec::new(),
            history_settings: serde_json::Value::Null,
            show_bundle: false,
            bundle_points: true,
            rxp_files: Vec::new(),
            rxp: Default::default(),
            demo_pulses: start.pulses,
            picture: 0,
            picture_texture: None,
            epoch_models: false,
            editing: None,
            lasso: Vec::new(),
            edit_tool: Default::default(),
            cluster_chain: None,
            edit_status: String::new(),
            crop: None,
            crop_outside: false,
            view_rect: Rect::NOTHING,
            copy_command: None,
            copy_coreg: false,
            batch_plan: Default::default(),
            batch: None,
            batch_report: None,
            show_batch: false,
            survey_source: None,
            start_view: Some(view),
            project_path: None,
            window_title: "Sylva".to_string(),
            tree_sort: (TreeColumn::Id, true),
        };
        for path in files {
            app.open(path);
        }
        if start.demo {
            app.jobs.push("Synthetic plot", ops::synthetic_plot);
        }
        if start.demo_survey {
            app.survey_source = Some(Arc::new(crate::survey::synthetic(5, 3)));
            app.run_survey();
        }
        app
    }

    /// Coregister the scans of a project folder.
    pub fn coregister_project(&mut self, dir: &std::path::Path) {
        match crate::survey::from_project(dir) {
            Ok(source) => {
                self.survey_source = Some(Arc::new(source));
                self.run_survey();
            }
            Err(e) => self.note(true, e),
        }
    }

    /// Keep the lower panel on the tab of this name, whatever finishes later.
    pub fn show_tab(&mut self, name: &str) {
        self.pinned_tab = match name {
            "trees" => Some(Tab::Trees),
            "models" => Some(Tab::Models),
            "charts" => Some(Tab::Charts),
            "survey" => Some(Tab::Survey),
            "images" => Some(Tab::Pictures),
            "epochs" => Some(Tab::Epochs),
            _ => None,
        };
    }

    /// Work is queued or running.
    pub fn busy(&self) -> bool {
        self.jobs.busy() || self.batch.is_some()
    }

    fn open(&mut self, path: PathBuf) {
        if crate::project::is_project(&path) {
            return self.open_project(path);
        }
        self.jobs.push(format!("Reading {}", ops::file_name(&path)), move || ops::load(&path));
    }

    /// What to remember for the next run.
    pub fn saved(&self) -> crate::saved::Saved {
        use crate::store::Store;
        let mut saved = crate::saved::Saved::new(&self.viewer.settings, self.viewer.camera.ortho, self.recent.clone());
        saved.tools = self.params.store();
        saved.rxp = self.rxp.store();
        saved
    }

    /// Take up what the last run remembered.
    pub fn restore(&mut self, saved: &crate::saved::Saved) {
        self.viewer.settings = saved.settings();
        self.viewer.camera.ortho = saved.ortho;
        self.recent = saved.recent.clone();
        use crate::store::Store;
        self.params.recall(&saved.tools);
        self.rxp.recall(&saved.rxp);
    }

    /// Choose a product in the layer list: its layer becomes the selected one
    /// and the results panel turns to it.
    fn choose_product(&mut self, id: u64, product: Product) {
        self.selected = Some(id);
        self.product = Some((id, product));
        let tab = match product {
            Product::Stems => Some(Tab::Trees),
            Product::Models => Some(Tab::Models),
            Product::Survey => Some(Tab::Survey),
            Product::Change => Some(Tab::Epochs),
            Product::Chart(k) => {
                self.chart = k;
                Some(Tab::Charts)
            }
            Product::Picture(k) => {
                self.picture = k;
                Some(Tab::Pictures)
            }
            Product::Points | Product::Terrain | Product::Leaves | Product::Scanners => None,
        };
        if let Some(tab) = tab {
            self.tab = tab;
        }
    }

    /// Add a stem by hand at a point picked on it.
    fn add_stem(&mut self, id: u64, point: [f64; 3]) {
        if self.jobs.busy() {
            // The step would put its own result over the stem.
            self.note(false, "Wait for the running step to finish before adding a stem".into());
            return;
        }
        let Some(layer) = self.viewer.layer(id) else { return };
        match ops::stem_at(&layer.cloud, point, self.params.stem_search, layer.next_tree_id()) {
            Ok((tree, measured_at)) => {
                let segmented = layer.cloud.attr("tree_id").is_some();
                let text = format!("Added tree {}: diameter {:.1} cm {measured_at}{}", tree.tree_id, tree.dbh * 100.0, if segmented { "; segment the trees again to give it its points" } else { "" });
                self.viewer.layer_mut(id).expect("the layer was just read").add_tree(tree);
                self.tab = Tab::Trees;
                self.note(false, text);
            }
            Err(e) => self.note(true, e),
        }
    }

    /// Delete a tree of a layer by hand.
    fn delete_tree(&mut self, id: u64, tree_id: i64) {
        let Some(layer) = self.viewer.layer_mut(id) else { return };
        if let Some(freed) = layer.delete_tree(tree_id) {
            let text = if freed > 0 { format!("Deleted tree {tree_id}: its {} points belong to no tree now (Ctrl+Z puts it back)", count(freed)) } else { format!("Deleted tree {tree_id} (Ctrl+Z puts it back)") };
            self.note(false, text);
        }
    }

    /// Undo, or redo, the last stem added or deleted by hand on the selected layer.
    fn stem_history(&mut self, undo: bool) {
        if self.jobs.busy() {
            return;
        }
        let Some(layer) = self.selected.and_then(|id| self.viewer.layer_mut(id)) else { return };
        if let Some(text) = if undo { layer.undo_stem() } else { layer.redo_stem() } {
            self.note(false, text);
        }
    }

    /// Delete what is selected, as the Delete key does: the selected tree
    /// where the trees are chosen, its structure model where the models are,
    /// and otherwise the chosen product itself. The points of a layer are
    /// not deleted this way.
    fn delete_selected(&mut self) {
        if self.jobs.busy() {
            return;
        }
        let Some((id, product)) = self.product else { return };
        let Some(layer) = self.viewer.layer(id) else { return };
        let tree = layer.selected_tree;
        match (product, tree) {
            (Product::Points, _) => {}
            (Product::Stems, Some(tree_id)) if layer.trees.iter().any(|t| t.tree_id == tree_id) => self.delete_tree(id, tree_id),
            (Product::Models, Some(tree_id)) => {
                if self.viewer.layer_mut(id).is_some_and(|l| l.delete_model(tree_id)) {
                    self.note(false, format!("Deleted the structure model of tree {tree_id} (Ctrl+Z puts it back)"));
                }
            }
            _ => self.remove_product(id, product),
        }
    }

    /// Remove a product from its layer.
    fn remove_product(&mut self, id: u64, product: Product) {
        let Some(layer) = self.viewer.layer_mut(id) else { return };
        let name = layer.name.clone();
        if let Some(what) = layer.remove_product(product) {
            self.product = None;
            // The layer the removal is undone on.
            self.selected = Some(id);
            self.note(false, format!("Removed {what} from {name} (Ctrl+Z puts it back)"));
        }
    }

    /// The settings of every tool as a document: what is exported, imported
    /// and written into a debug bundle.
    fn settings_document(&self) -> serde_json::Value {
        use crate::store::Store;
        serde_json::json!({ "sylva_gui_settings": 1, "version": env!("CARGO_PKG_VERSION"), "tools": self.params.store(), "rxp": self.rxp.store() })
    }

    /// Take up the settings of a document written by [`Self::settings_document`].
    fn take_settings(&mut self, document: &serde_json::Value) -> Result<(), String> {
        use crate::store::Store;
        let tools = document.get("tools").filter(|t| t.is_object()).ok_or("this is not a settings file of sylva-gui: it holds no 'tools'")?;
        self.params.recall(tools);
        if let Some(rxp) = document.get("rxp") {
            self.rxp.recall(rxp);
        }
        Ok(())
    }

    fn export_settings(&mut self) {
        let Some(path) = rfd::FileDialog::new().set_file_name("sylva-settings.json").add_filter("Settings", &["json"]).save_file() else { return };
        let text = serde_json::to_string_pretty(&self.settings_document()).unwrap_or_default() + "\n";
        match std::fs::write(&path, text) {
            Ok(()) => self.note(false, format!("Wrote the settings of every tool to {}", path.display())),
            Err(e) => self.note(true, format!("{}: {e}", path.display())),
        }
    }

    fn import_settings(&mut self) {
        let Some(path) = rfd::FileDialog::new().add_filter("Settings", &["json"]).pick_file() else { return };
        let read = std::fs::read_to_string(&path).map_err(|e| e.to_string()).and_then(|text| serde_json::from_str::<serde_json::Value>(&text).map_err(|e| e.to_string())).and_then(|document| self.take_settings(&document));
        match read {
            Ok(()) => self.note(false, format!("Took the settings of the tools from {}", path.display())),
            Err(e) => self.note(true, format!("{}: {e}", path.display())),
        }
    }

    /// Note a step that finished, with the settings of the tools where they
    /// changed since the step before.
    fn record_step(&mut self, name: &str, seconds: f64, ok: bool, cancelled: bool, message: String) {
        let now = self.settings_document();
        let settings = (now != self.history_settings).then(|| now.clone());
        self.history_settings = now;
        // The command that does the same, for the tools that have one, on the layer in hand.
        let command = commands::Tool::of_step(name).map(|tool| commands::command(tool, &self.params, self.selected_layer().and_then(|l| l.path.as_deref())).text());
        self.history.push(crate::bundle::Step { name: name.to_string(), unix_time: crate::bundle::now(), seconds, ok, cancelled, message, settings, command });
    }

    /// The session as a debug bundle takes it.
    fn bundle(&self) -> crate::bundle::Bundle {
        crate::bundle::Bundle { layers: self.viewer.layers.iter().map(crate::bundle::LayerSnapshot::of).collect(), history: self.history.clone(), messages: self.log.clone(), settings: self.settings_document(), points: self.bundle_points }
    }

    /// The window that writes a debug bundle.
    fn bundle_window(&mut self, ctx: &egui::Context) {
        let mut open = self.show_bundle;
        egui::Window::new("Export debug bundle").open(&mut open).default_width(420.0).resizable(false).show(ctx, |ui| {
            ui.label("Writes a folder that describes this session, to look into a problem or to send with a report: every step that ran with the settings it ran under, the messages, where each layer came from and what it holds, and the products made.");
            ui.add_space(4.0);
            let points: usize = self.viewer.layers.iter().map(|l| l.cloud.len()).sum();
            ui.checkbox(&mut self.bundle_points, format!("Include the points of every layer ({} points) and its pulses", count(points))).on_hover_text("The inputs themselves, with every attribute, so that the session can be repeated without the source files. Large clouds make a large bundle and take a while to write; without them the bundle names the source files with their size and date");
            ui.label(format!("{} layers, {} steps, {} messages.", self.viewer.layers.len(), self.history.len(), self.log.len()));
            ui.add_space(4.0);
            if ui.add_enabled(!self.jobs.busy(), egui::Button::new("Choose a folder and export…")).on_disabled_hover_text("Wait for the running step to finish").clicked() {
                if let Some(dir) = rfd::FileDialog::new().pick_folder() {
                    let bundle = self.bundle();
                    self.jobs.push("Exporting debug bundle", move || crate::bundle::export(&bundle, &dir));
                    self.show_bundle = false;
                }
            }
        });
        self.show_bundle = open && self.show_bundle;
    }

    /// Put the settings of every tool back to what the application starts with.
    fn reset_tools(&mut self) {
        let (crop_centre, scan_origin) = (self.params.crop_centre, self.params.scan_origin);
        self.params = Params { crop_centre, scan_origin, ..Default::default() };
        self.rxp = crate::pulses::RxpSettings { matrix: self.rxp.matrix.take(), ..Default::default() };
        self.note(false, "The settings of every tool are back to what the application starts with".into());
    }

    /// Read files as pulses, `.rxp` scans as `settings` says.
    pub fn read_pulses(&mut self, paths: &[PathBuf], settings: &crate::pulses::RxpSettings) {
        for path in paths {
            let (path, settings) = (path.clone(), settings.clone());
            self.jobs.push(format!("Reading the pulses of {}", ops::file_name(&path)), move || crate::pulses::load_with(&path, &settings));
        }
    }

    /// Put the command asked for on the clipboard and in the messages.
    fn copy_commands(&mut self, ctx: &egui::Context) {
        let command = if std::mem::take(&mut self.copy_coreg) {
            Some(commands::coregister(&self.params, self.survey_source.as_ref().map_or(&[][..], |s| &s.inputs)))
        } else {
            self.copy_command.take().map(|tool| commands::command(tool, &self.params, self.selected_layer().and_then(|l| l.path.as_deref())))
        };
        if let Some(command) = command {
            ctx.copy_text(command.text());
            self.note(false, format!("Copied to the clipboard:\n{}", command.text()));
        }
    }

    fn note(&mut self, error: bool, text: String) {
        if error {
            self.alert = Some(text.clone());
        }
        self.log.push((error, text));
    }

    fn selected_layer(&self) -> Option<&Layer> {
        self.selected.and_then(|id| self.viewer.layer(id))
    }

    /// Run steps asked for in the panels, one after another. Steps that make
    /// the trees anew ask first where that would discard work by hand or
    /// results that take long to make.
    fn request_steps(&mut self, id: u64, steps: Vec<Next>) {
        let Some(layer) = self.viewer.layer(id) else { return };
        let (stems, labels) = (steps.contains(&Next::Stems), steps.contains(&Next::Segment));
        let lost = if stems || labels || steps.contains(&Next::Prune) { layer.lost_with_trees(stems, labels) } else { Vec::new() };
        if lost.is_empty() {
            self.run_steps(id, steps);
        } else {
            self.confirm = Some(ux::Confirm::ReplaceTrees { layer: id, steps, lost });
        }
    }

    fn run_steps(&mut self, id: u64, steps: Vec<Next>) {
        let mut steps: std::collections::VecDeque<Next> = steps.into();
        let Some(first) = steps.pop_front() else { return };
        self.workflow.retain(|(l, _)| *l != id);
        if !steps.is_empty() {
            self.workflow.push((id, steps));
        }
        self.queue_step(id, first);
    }

    /// Queue the workflow step `next` for a layer.
    fn queue_step(&mut self, id: u64, next: Next) {
        let Some(layer) = self.viewer.layer(id) else { return };
        let cloud = layer.cloud.clone();
        if let Some(name) = next.by_tree().filter(|_| layer.labels_outdated) {
            // As a step that fails, so that the workflow or the batch waiting on it ends.
            self.jobs.push(name, || Err(crate::layer::OUTDATED_LABELS.into()));
            return;
        }
        match next {
            Next::Crop | Next::Filter | Next::Outliers | Next::Voxel | Next::Random | Next::FilterHeights => {
                let (p, name) = (&self.params, layer.name.clone());
                let (cut, expression) = (self.batch.as_ref().map(|run| run.plan.crop.clone()).unwrap_or_default(), p.expression.clone());
                let (size, centroid, n, seed, k, ratio) = (p.voxel_size, p.clean.centroid, p.random_points, p.clean.seed, p.outlier_k, p.outlier_ratio);
                let (title, work): (&str, Box<dyn FnOnce() -> ops::OpResult + Send>) = match next {
                    Next::Crop => ("Cropping", Box::new(move || cut.apply(&name, &cloud))),
                    Next::Outliers => ("Removing outliers", Box::new(move || ops::outlier_removal(&name, &cloud, k, ratio))),
                    Next::Voxel => ("Voxel downsample", Box::new(move || ops::voxel_downsample(&name, &cloud, size, centroid))),
                    Next::Random => ("Random subsample", Box::new(move || ops::random_subsample(&name, &cloud, n, seed))),
                    _ => ("Filtering", Box::new(move || ops::filter_expression(&name, &cloud, &expression))),
                };
                self.jobs.push(title, move || match work()? {
                    Outcome::Layer { cloud, note, .. } if cloud.is_empty() => Err(format!("no points are left ({note})")),
                    kept => Ok(kept),
                });
            }
            Next::Ground => {
                let method = if self.params.use_pmf { GroundMethod::Pmf(self.params.pmf.clone()) } else { GroundMethod::Csf(self.params.csf.clone()) };
                let resolution = self.params.dtm_resolution;
                self.jobs.push("Ground and heights", move || ops::ground_and_heights(id, &cloud, &method, resolution));
            }
            Next::Stems => {
                let p = self.params.stems.clone();
                self.jobs.push("Detecting stems", move || ops::detect_stems(id, &cloud, &p));
            }
            Next::Segment => {
                let (p, trees, percentile) = (self.params.segment.clone(), layer.trees.clone(), self.params.height_percentile);
                self.jobs.push("Segmenting trees", move || ops::segment_trees(id, &cloud, &trees, &p, percentile));
            }
            Next::Prune => {
                let (p, trees) = (self.params.prune.clone(), layer.trees.clone());
                self.jobs.push("Pruning trees", move || ops::prune_trees(id, &cloud, &trees, &p));
            }
            Next::Crowns => {
                let fraction = self.params.canopy.crown_base_fraction;
                self.jobs.push("Crown metrics", move || crate::analysis::crown_metrics(id, &cloud, fraction))
            }
            Next::Qsm => {
                let (p, trees) = (self.params.qsm.clone(), layer.trees.clone());
                self.jobs.push("Building structure models", move || crate::analysis::build_qsms(id, &cloud, &trees, &p));
            }
            Next::LeafWood => {
                let p = self.params.wood.clone();
                self.jobs.push("Separating leaves and wood", move || crate::analysis::leaf_wood(id, &cloud, &p));
            }
            Next::LeafAngles => {
                let p = self.params.angles.clone();
                self.jobs.push("Leaf angles", move || crate::analysis::leaf_angles(id, &cloud, &p));
            }
            Next::Pad => {
                let p = self.params.canopy.pad.clone();
                self.jobs.push("Plant area profile", move || crate::analysis::pad_profile(id, &cloud, &p));
            }
            Next::Quality => {
                let (trees, p) = (layer.trees.clone(), self.params.quality.clone());
                self.jobs.push("Scan quality", move || crate::analysis::stem_quality(id, &cloud, &trees, &p));
            }
            Next::Understorey => {
                let (p, trees) = (self.params.understorey.clone(), layer.trees.clone());
                self.jobs.push("Classifying the understorey", move || crate::analysis::understorey(id, &cloud, &trees, &p));
            }
            Next::Leaves => {
                let (Some(set), p) = (layer.qsm.clone(), self.params.leaves.clone()) else {
                    self.note(true, "Placing leaves needs structure models: build them first".into());
                    return;
                };
                self.jobs.push("Placing leaves", move || crate::analysis::add_leaves(id, &cloud, &set, &p));
            }
            Next::Gap | Next::Hemi | Next::Voxels => {
                let Some(shots) = layer.shots.clone() else {
                    self.note(true, "This layer holds no pulse data".into());
                    return;
                };
                let (name, dtm) = (layer.name.clone(), layer.dtm.clone());
                let p = &self.params;
                match next {
                    Next::Gap => {
                        let p = p.gap.clone();
                        self.jobs.push("Gap profile", move || crate::pulses::gap_profile(id, &cloud, &shots, &p))
                    }
                    Next::Hemi => {
                        let p = p.hemi.clone();
                        self.jobs.push("Hemispherical image", move || crate::pulses::hemispherical(id, &cloud, &shots, &p))
                    }
                    _ => {
                        let p = p.voxels.clone();
                        self.jobs.push("Ray-traced voxels", move || crate::pulses::voxels(id, &name, &shots, dtm.as_ref(), &p))
                    }
                }
            }
        }
    }

    /// Collect finished work and start what is next.
    fn poll_jobs(&mut self, ctx: &egui::Context) {
        let lines: Vec<String> = std::mem::take(&mut *self.progress.lock().unwrap());
        for line in lines {
            self.note(false, format!("  {line}"));
        }
        // The layer selected when the steps under way were asked for.
        if self.jobs.current().is_none() {
            self.selected_before = self.selected;
        }
        let wake = ctx.clone();
        while let Some(done) = self.jobs.poll({
            let wake = wake.clone();
            move || wake.request_repaint()
        }) {
            let secs = done.took.as_secs_f64();
            if done.cancelled {
                self.workflow.clear();
                self.batch_cancelled();
                self.coreg_stopped(Some(&done.name));
                self.note(false, format!("{} cancelled after {secs:.1} s", done.name));
                self.record_step(&done.name, secs, false, true, "cancelled".into());
                continue;
            }
            match done.result {
                Ok(Outcome::Project(opened)) => {
                    let note = self.take_project(*opened);
                    self.note(false, format!("{note} ({secs:.1} s)"));
                    self.record_step(&done.name, secs, true, false, note);
                }
                Ok(Outcome::Align(step)) => {
                    let note = step.note.clone();
                    self.coreg_done(*step);
                    self.note(false, format!("{note} ({secs:.1} s)"));
                    self.record_step(&done.name, secs, true, false, note);
                }
                Ok(outcome) => {
                    self.coreg_merged(&done.name);
                    let new_layer = matches!(outcome, Outcome::Layer { .. } | Outcome::Pulses { .. });
                    let from_file = matches!(outcome, Outcome::Layer { .. });
                    let pulses = matches!(outcome, Outcome::Pulses { .. });
                    let tab = match &outcome {
                        Outcome::Picture { .. } => Some(Tab::Pictures),
                        Outcome::Epochs { .. } => Some(Tab::Epochs),
                        Outcome::Many(_) | Outcome::Voxels { .. } => Some(Tab::Charts),
                        Outcome::Qsm { .. } => Some(Tab::Models),
                        Outcome::Chart { .. } | Outcome::Quality { .. } => Some(Tab::Charts),
                        Outcome::Survey { .. } => Some(Tab::Survey),
                        Outcome::Update { trees: Some(_), .. } | Outcome::Crowns { .. } => Some(Tab::Trees),
                        _ => None,
                    };
                    // A file written is as much a recent file as one read.
                    if let Outcome::Saved { path, .. } = &outcome {
                        crate::saved::remember(&mut self.recent, path);
                    }
                    if let Outcome::ProjectSaved { path, .. } = &outcome {
                        self.project_saved(path);
                    }
                    let known: Vec<u64> = self.viewer.layers.iter().map(|l| l.id).collect();
                    let (id, note) = self.viewer.apply(outcome);
                    // A new layer is selected, unless another was chosen while it was being made.
                    // A result for a layer that was there leaves the selection alone.
                    if let Some(id) = id {
                        let moved_on = self.selected.is_some() && self.selected != self.selected_before;
                        if self.selected.is_none() || (!known.contains(&id) && !moved_on) {
                            self.selected = Some(id);
                            self.selected_before = self.selected;
                        }
                    }
                    if let Some(path) = id.filter(|_| from_file).and_then(|id| self.viewer.layer(id)).and_then(|l| l.path.clone()) {
                        crate::saved::remember(&mut self.recent, &path);
                    }
                    if let (Some(tab), Some(id)) = (tab, id.filter(|id| self.selected == Some(*id))) {
                        self.tab = self.pinned_tab.unwrap_or(tab);
                        self.chart = self.viewer.layer(id).map_or(0, |l| l.charts.len().saturating_sub(1));
                    }
                    self.note(false, format!("{note} ({secs:.1} s)"));
                    self.batch_job_done(&done.name, Ok(&note));
                    self.record_step(&done.name, secs, true, false, note);
                    let id = id.map(|id| if new_layer { self.batch_thinned(id) } else { id });
                    if let Some(id) = id {
                        if new_layer {
                            if let Some((lo, hi)) = self.viewer.layer(id).and_then(|l| l.bounds) {
                                self.params.crop_centre = [0.5 * (lo[0] + hi[0]), 0.5 * (lo[1] + hi[1])];
                                if !pulses {
                                    self.params.scan_origin = [0.5 * (lo[0] + hi[0]), 0.5 * (lo[1] + hi[1]), lo[2] + 1.6];
                                }
                            }
                            if from_file && self.batch_layer(id) {
                                // The batch gave the layer its steps.
                            } else if from_file && !self.process_new.is_empty() {
                                self.workflow.push((id, self.process_new.iter().copied().collect()));
                            }
                            if self.demo_pulses && from_file {
                                if let Some(l) = self.viewer.layer(id) {
                                    let (cloud, name, origin, scan) = (l.cloud.clone(), l.name.clone(), self.params.scan_origin, self.params.scan.clone());
                                    self.jobs.push("Simulating a scan", move || crate::pulses::simulate_scan(&name, &cloud, origin, &scan));
                                }
                            }
                            if self.demo_pulses && pulses {
                                self.demo_pulses = false;
                                self.workflow.push((id, [Next::Ground, Next::Gap, Next::Hemi, Next::Voxels].into()));
                            }
                        }
                        if let Some(k) = self.workflow.iter().position(|(l, _)| *l == id) {
                            match self.workflow[k].1.pop_front() {
                                Some(next) => self.queue_step(id, next),
                                None => {
                                    self.workflow.remove(k);
                                    self.batch_steps_done(id);
                                }
                            }
                        }
                    }
                }
                Err(e) => {
                    self.note(true, format!("{}: {e}", done.name));
                    self.coreg_stopped(Some(&done.name));
                    // A failed step ends the workflows that were waiting on it.
                    self.workflow.clear();
                    self.batch_job_done(&done.name, Err(&e));
                    self.record_step(&done.name, secs, false, false, e);
                }
            }
        }
        self.coreg_live(ctx);
        if !self.jobs.busy() && self.batch.is_none() {
            self.process_new.clear();
            self.workflow.clear();
            self.demo_pulses = false;
            if let Some(view) = self.start_view.take() {
                if let Err(e) = crate::apply_view(&mut self.viewer, &view) {
                    self.note(true, e);
                }
            }
        }
    }

    // ------------------------------------------------------------------ menu

    fn menu(&mut self, ui: &mut egui::Ui) {
        egui::MenuBar::new().ui(ui, |ui| {
            ui.menu_button("File", |ui| {
                if ui.add(egui::Button::new("Open…").shortcut_text("Ctrl+O")).clicked() {
                    ui.close();
                    self.open_dialog();
                }
                ui.add_enabled_ui(!self.recent.is_empty(), |ui| {
                    ui.menu_button("Open recent", |ui| {
                        for path in self.recent.clone() {
                            let there = path.exists();
                            if ui.add_enabled(there, egui::Button::new(ops::file_name(&path))).on_hover_text(path.display().to_string()).on_disabled_hover_text(format!("{} is no longer there", path.display())).clicked() {
                                ui.close();
                                self.open(path);
                            }
                        }
                        ui.separator();
                        if ui.button("Clear this list").clicked() {
                            self.recent.clear();
                            ui.close();
                        }
                    });
                });
                if ui.button("Read RIEGL scan as pulses…").on_hover_text("An .rxp scan with the pulses that returned nothing, read through RiVLib").clicked() {
                    ui.close();
                    self.show_rxp = true;
                }
                if ui.button("Open ray cloud as pulses…").on_hover_text("A point file that carries the start of every ray; shots files (.parquet) open as pulses anyway, and an .rxp scan is read with its pulses that returned nothing").clicked() {
                    ui.close();
                    if let Some(paths) = rfd::FileDialog::new().add_filter("Ray clouds", &CLOUD_EXTENSIONS).pick_files() {
                        for path in paths {
                            self.jobs.push(format!("Reading {}", ops::file_name(&path)), move || crate::pulses::load(&path));
                        }
                    }
                }
                if ui.button("Open synthetic plot").clicked() {
                    ui.close();
                    self.jobs.push("Synthetic plot", ops::synthetic_plot);
                }
                if ui.button("Coregister scans…").clicked() {
                    ui.close();
                    self.open_coreg();
                }
                ui.separator();
                if ui.button("Open project…").on_hover_text("A session saved with Save project: its layers with everything measured on them, the view, the settings of the tools and the steps that ran. It takes the place of what is open").clicked() {
                    ui.close();
                    self.open_project_dialog();
                }
                let blocked = self.project_blocked();
                let save_to = self.project_path.as_ref().map_or_else(|| "Choose a file and save the whole session to it: every layer with its points, attributes and pulses, what was measured on it, the view, the settings of the tools and the steps that ran".to_string(), |p| format!("Save the whole session to {}", p.display()));
                if ui.add_enabled(blocked.is_none(), egui::Button::new("Save project").shortcut_text("Ctrl+Shift+S")).on_hover_text(save_to).on_disabled_hover_text(blocked.unwrap_or_default()).clicked() {
                    ui.close();
                    self.save_project(false);
                }
                if ui.add_enabled(blocked.is_none(), egui::Button::new("Save project as…")).on_disabled_hover_text(blocked.unwrap_or_default()).clicked() {
                    ui.close();
                    self.save_project(true);
                }
                ui.separator();
                if ui.add_enabled(self.selected.is_some(), egui::Button::new("Save layer as…").shortcut_text("Ctrl+S")).on_hover_text("The points with every attribute computed, the tree labels among them").clicked() {
                    ui.close();
                    self.save_dialog();
                }
                if ui.add_enabled(!self.viewer.layers.is_empty(), egui::Button::new("Export view as image…")).clicked() {
                    ui.close();
                    self.export_image();
                }
                ui.separator();
                if ui.button("Export settings…").on_hover_text("The settings of every tool as a JSON file, under the library's own names: a parameter set to keep with the results, to share, or to use on another plot").clicked() {
                    ui.close();
                    self.export_settings();
                }
                if ui.button("Import settings…").on_hover_text("Take the settings of the tools from a file written by Export settings, or from the settings.json of a debug bundle").clicked() {
                    ui.close();
                    self.import_settings();
                }
                if ui.button("Batch jobs…").on_hover_text("Run the same steps on many files, one after another, and write the results of each").clicked() {
                    ui.close();
                    self.show_batch = true;
                }
                if ui.button("Export debug bundle…").on_hover_text("A folder with the steps that ran and their settings, the messages, the layers and their products, to look into a problem").clicked() {
                    ui.close();
                    self.show_bundle = true;
                }
                ui.separator();
                if ui.button("Quit").clicked() {
                    ui.ctx().send_viewport_cmd(egui::ViewportCommand::Close);
                }
            });
            ui.menu_button("Edit", |ui| {
                let (can_undo, can_redo) = self.selected_layer().map_or((false, false), |l| l.stem_edits());
                let idle = !self.jobs.busy() && self.editing.is_none();
                if ui.add_enabled(can_undo && idle, egui::Button::new("Undo").shortcut_text("Ctrl+Z")).on_hover_text("Take back the last tree, structure model or product added or removed by hand on the selected layer").clicked() {
                    ui.close();
                    self.stem_history(true);
                }
                if ui.add_enabled(can_redo && idle, egui::Button::new("Redo").shortcut_text("Ctrl+Shift+Z")).clicked() {
                    ui.close();
                    self.stem_history(false);
                }
                ui.separator();
                if ui.add_enabled(self.product.is_some() && idle, egui::Button::new("Delete the selection").shortcut_text("Delete")).on_hover_text("The selected tree, its structure model, or the product chosen in the layer list").clicked() {
                    ui.close();
                    self.delete_selected();
                }
            });
            ui.menu_button("View", |ui| {
                if ui.button("Fit all (F)").clicked() {
                    self.viewer.fit();
                    ui.close();
                }
                if ui.button("Top (T)").clicked() {
                    self.viewer.camera.top();
                    self.viewer.fit();
                    ui.close();
                }
                for (name, yaw) in [("From the south", 270.0), ("From the east", 0.0), ("From the north", 90.0), ("From the west", 180.0)] {
                    if ui.button(name).clicked() {
                        self.viewer.camera.side(yaw);
                        self.viewer.fit();
                        ui.close();
                    }
                }
                ui.separator();
                ui.checkbox(&mut self.viewer.camera.ortho, "Orthographic");
                ui.checkbox(&mut self.viewer.settings.show_bounds, "Bounding boxes");
                ui.checkbox(&mut self.viewer.settings.show_stems, "Stems and scan positions");
                ui.checkbox(&mut self.viewer.settings.show_qsm, "Structure models");
                if ui.checkbox(&mut self.viewer.settings.qsm_by_tree, "Colour models by tree").changed() {
                    self.viewer.restyle_qsm();
                }
                ui.separator();
                if ui.button("Reset all tool settings").on_hover_text("The settings of the tools are remembered from one run to the next; this puts them all back to what the application starts with").clicked() {
                    self.reset_tools();
                    ui.close();
                }
                ui.checkbox(&mut self.show_log, "Messages");
            });
            ui.menu_button("Help", |ui| {
                if ui.button("Controls and keys").clicked() {
                    self.show_controls = true;
                    ui.close();
                }
                if ui.button("About Sylva").clicked() {
                    self.show_about = true;
                    ui.close();
                }
            });
            ui.separator();
            let mut editing = self.editing.is_some();
            if ui.add_enabled(self.selected.is_some() && (!self.jobs.busy() || editing), egui::Button::selectable(editing, "Edit segmentation")).on_hover_text("Review the trees of the selected layer one at a time and correct their labels by hand").on_disabled_hover_text(if self.selected.is_none() { "Open a point cloud first" } else { "Wait for the running step to finish" }).clicked() {
                editing = !editing;
                match (editing, self.selected) {
                    (true, Some(id)) => self.start_editing(id),
                    _ => self.finish_editing(),
                }
            }
            if ui.selectable_label(self.show_coreg, "Coregister scans").on_hover_text("Bring the scans of a survey together: automatically, by targets, by tie points or by hand").clicked() {
                if self.show_coreg {
                    self.show_coreg = false;
                } else {
                    self.open_coreg();
                }
            }
        });
    }

    fn export_image(&mut self) {
        let Some(path) = rfd::FileDialog::new().set_file_name("view.png").add_filter("PNG", &["png"]).save_file() else { return };
        // Twice the size on screen, for print.
        let size = self.viewer.renderer.as_ref().map_or([1600, 1000], |r| r.size()).map(|v| (v * 2).max(64));
        let result = self.viewer.image(size).and_then(|(size, px)| ops::write_png(&path, size, &px).map(|()| size));
        // The export changed the size of the targets: draw the view afresh.
        self.drawn = None;
        match result {
            Ok(size) => self.note(false, format!("Wrote the view, {} x {} pixels, to {}", size[0], size[1], path.display())),
            Err(e) => self.note(true, e),
        }
    }

    // ------------------------------------------------------------ left panel

    fn layers_panel(&mut self, ui: &mut egui::Ui) {
        ui.heading("Layers");
        if self.viewer.layers.is_empty() {
            ui.weak("No point cloud is open. Open one from the File menu (Ctrl+O) or drop files on the window.");
        }
        let mut remove = None;
        let mut zoom = None;
        let mut touched = false;
        let (mut choose, mut remove_product) = (None, None);
        for layer in &mut self.viewer.layers {
            ui.horizontal(|ui| {
                touched |= ui.checkbox(&mut layer.visible, "").changed();
                let label = format!("{}{}  ({})", layer.name, if layer.holds_unsaved() { " *" } else { "" }, count(layer.cloud.len()));
                let saved = layer.path.as_ref().map_or("not saved".to_string(), |p| p.display().to_string());
                let tip = format!("{saved}{}\nDouble-click to fit the view to this layer", if layer.holds_unsaved() { format!("\n* in no file yet, unless the project is saved:\n{}", layer.unsaved_work().iter().map(|w| format!("  {w}")).collect::<Vec<_>>().join("\n")) } else { String::new() });
                let r = ui.selectable_label(self.selected == Some(layer.id), label).on_hover_text(tip);
                if r.clicked() {
                    self.selected = Some(layer.id);
                }
                if r.double_clicked() {
                    zoom = layer.bounds;
                }
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if ui.small_button("×").on_hover_text("Remove this layer").clicked() {
                        remove = Some(layer.id);
                    }
                });
            });
            // What the layer holds beside its points, each to show, choose or remove.
            let products = layer.products();
            if products.len() > 1 {
                for (product, name) in products {
                    ui.horizontal(|ui| {
                        ui.add_space(18.0);
                        if product.drawn() {
                            let mut on = layer.shown(product);
                            if ui.checkbox(&mut on, "").on_hover_text("Draw this in the view").changed() {
                                layer.set_shown(product, on);
                            }
                        } else {
                            ui.add_space(ui.spacing().icon_width + ui.spacing().item_spacing.x);
                        }
                        let tip = match product {
                            Product::Points => "The points of the layer",
                            Product::Terrain => "The terrain model, drawn as a net of lines; it is exported from Ground and heights",
                            Product::Stems => "The stems and trees found; click for their table",
                            Product::Models => "The structure models; click for their table",
                            Product::Leaves => "The leaves placed on the structure models",
                            Product::Survey => "The scan positions and pairs of the coregistration; click for its report",
                            Product::Scanners => "Where the scanner stood; listed in the Scanner positions tool",
                            Product::Change => "The change of the trees to a later epoch; click for its table",
                            Product::Chart(_) => "A chart; click to show it",
                            Product::Picture(_) => "An image; click to show it",
                        };
                        if ui.selectable_label(self.product == Some((layer.id, product)), name).on_hover_text(tip).clicked() {
                            choose = Some((layer.id, product));
                        }
                        if product != Product::Points {
                            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                if ui.small_button("×").on_hover_text("Remove this from the layer; the points and their attributes stay. Ctrl+Z puts it back").clicked() {
                                    remove_product = Some((layer.id, product));
                                }
                            });
                        }
                    });
                }
            }
        }
        if let Some((id, product)) = choose {
            self.choose_product(id, product);
        }
        if let Some((id, product)) = remove_product {
            self.remove_product(id, product);
        }
        if touched {
            self.viewer.touch_bounds();
        }
        if let Some((lo, hi)) = zoom {
            let (lo, hi) = (self.viewer.local(lo), self.viewer.local(hi));
            self.viewer.camera.fit(lo, hi);
        }
        if let Some(id) = remove {
            self.ask_remove_layer(id);
        }
        self.shapes_panel(ui);

        ui.add_space(8.0);
        ui.heading("Appearance");
        if let Some(layer) = self.selected.and_then(|id| self.viewer.layer_mut(id)) {
            let current = match &layer.style.source {
                Source::Solid => "Single colour".to_string(),
                Source::Rgb => "Colour (RGB)".to_string(),
                Source::Elevation => "Elevation (z)".to_string(),
                Source::Attr(n) => n.clone(),
            };
            let mut choice = None;
            egui::ComboBox::from_label("Colour by").selected_text(current).show_ui(ui, |ui| {
                let mut option = |ui: &mut egui::Ui, source: Source, text: &str| {
                    if ui.selectable_label(layer.style.source == source, text).clicked() {
                        choice = Some(source);
                    }
                };
                option(ui, Source::Elevation, "Elevation (z)");
                if layer.has_rgb() {
                    option(ui, Source::Rgb, "Colour (RGB)");
                }
                option(ui, Source::Solid, "Single colour");
                ui.separator();
                for name in layer.cloud.attrs.keys() {
                    option(ui, Source::Attr(name.clone()), name);
                }
            });
            if let Some(source) = choice {
                layer.set_source(source);
            }
            let mut stale = false;
            match layer.style.source {
                Source::Solid => {
                    stale |= ui.color_edit_button_srgb(&mut layer.style.solid).changed();
                }
                Source::Rgb => {}
                _ => {
                    stale |= ui.checkbox(&mut layer.style.labels, "Values are labels").on_hover_text("Give every value its own colour (tree ids, classes)").changed();
                    if !layer.style.labels {
                        egui::ComboBox::from_label("Ramp").selected_text(layer.style.ramp.name()).show_ui(ui, |ui| {
                            for ramp in Ramp::ALL {
                                stale |= ui.selectable_value(&mut layer.style.ramp, ramp, ramp.name()).changed();
                            }
                        });
                        stale |= ui.checkbox(&mut layer.style.auto_range, "Automatic range").on_hover_text("2nd to 98th percentile of the values").changed();
                        ui.add_enabled_ui(!layer.style.auto_range, |ui| {
                            ui.horizontal(|ui| {
                                let speed = ((layer.style.max - layer.style.min).abs() * 0.005).max(1e-4);
                                stale |= ui.add(egui::DragValue::new(&mut layer.style.min).speed(speed).prefix("min ")).on_hover_text("Value drawn in the first colour of the ramp; lower values take that colour too").changed();
                                stale |= ui.add(egui::DragValue::new(&mut layer.style.max).speed(speed).prefix("max ")).on_hover_text("Value drawn in the last colour of the ramp; higher values take that colour too").changed();
                            });
                        });
                    }
                }
            }
            layer.colours_stale |= stale;
        } else {
            ui.weak("Select a layer.");
        }
        self.distribution(ui);

        ui.add_space(8.0);
        ui.heading("Display");
        let s = &mut self.viewer.settings;
        ui.add(egui::Slider::new(&mut s.point_size, 1.0..=10.0).text("Point size")).on_hover_text("Diameter of each point on screen, in pixels. Larger fills the gaps of a sparse cloud; smaller shows fine structure");
        ui.checkbox(&mut s.edl, "Eye-dome lighting").on_hover_text("Shade points by depth so that shape shows without normals");
        ui.add_enabled(s.edl, egui::Slider::new(&mut s.edl_strength, 0.1..=4.0).text("Strength")).on_hover_text("How strongly depth edges are darkened");
        ui.horizontal(|ui| {
            ui.color_edit_button_srgb(&mut s.background);
            ui.label("Background");
        });
        let mut millions = s.budget as f64 / 1e6;
        let r = ui.add(egui::DragValue::new(&mut millions).range(0.1..=500.0).speed(0.5).suffix(" M points shown per layer")).on_hover_text("Larger clouds are thinned at random for display; processing always uses every point");
        if r.changed() {
            s.budget = (millions * 1e6) as usize;
        }
        if r.drag_stopped() || r.lost_focus() {
            self.viewer.rebuild_display();
        }

        if let Some(pick) = self.pick.clone() {
            ui.add_space(8.0);
            ui.heading("Selected point");
            if let Some(layer) = self.viewer.layer(pick.layer) {
                egui::Grid::new("pick").num_columns(2).striped(true).show(ui, |ui| {
                    for (k, name) in ["x", "y", "z"].iter().enumerate() {
                        ui.label(*name);
                        ui.monospace(format!("{:.3}", pick.point[k]));
                        ui.end_row();
                    }
                    for (name, attr) in &layer.cloud.attrs {
                        if pick.index < attr.len() {
                            ui.label(name);
                            let v = attr.get_f64(pick.index);
                            ui.monospace(if v.fract() == 0.0 && v.abs() < 1e15 { format!("{v:.0}") } else { format!("{v:.4}") });
                            ui.end_row();
                        }
                    }
                });
                ui.horizontal(|ui| {
                    if ui.button("Use as crop centre").clicked() {
                        self.params.crop_centre = [pick.point[0], pick.point[1]];
                    }
                    if ui.button("Use as scan origin").on_hover_text("For the pulse tools: 1.6 m above this point").clicked() {
                        self.params.scan_origin = [pick.point[0], pick.point[1], pick.point[2] + 1.6];
                    }
                });
                let mut add = false;
                ui.horizontal(|ui| {
                    add = ui.button("Add a stem here").on_hover_text("For a stem the detection missed: a circle is fitted to the points around this one, at breast height where the layer has heights, and the stem joins the trees. Segment the trees again to give it its points").clicked();
                    ui.add(egui::DragValue::new(&mut self.params.stem_search).range(0.05..=5.0).speed(0.01).prefix("within ").suffix(" m")).on_hover_text("The circle is fitted to the points within this horizontal distance of the point picked, and is no wider. Make it a little more than the radius of the stem; smaller where a neighbour stands close");
                });
                if add {
                    self.add_stem(pick.layer, pick.point);
                }
            }
        }
    }

    // ----------------------------------------------------------- right panel

    fn tools_panel(&mut self, ui: &mut egui::Ui) {
        ui.heading("Tools");
        let Some((id, name, cloud, has_height, has_trees, has_dtm, n_trees, segmented, outdated)) = self.selected_layer().map(|l| (l.id, l.name.clone(), l.cloud.clone(), l.cloud.attr("height").is_some(), !l.trees.is_empty(), l.dtm.is_some(), l.trees.len(), l.cloud.attr("tree_id").is_some() && !l.labels_outdated, l.labels_outdated)) else {
            ui.weak("Open a point cloud and select its layer to process it.");
            return;
        };
        ui.weak(format!("Applied to: {name}"));
        let idle = !self.jobs.busy();
        let p = &mut self.params;
        let jobs = &mut self.jobs;
        let mut step = None;
        let mut whole = false;
        let mut crop_now = false;

        tool_rule(ui, "Plot workflow");

        tool_section("Plot workflow").default_open(true).show(ui, |ui| {
            ui.label("Ground, heights, stems, tree segmentation and pruning in one go, with the settings below.");
            whole = ui.add_enabled(idle, egui::Button::new("Run all steps")).on_disabled_hover_text("Wait for the running step to finish").clicked();
            // Where this layer stands in the workflow.
            ui.horizontal_wrapped(|ui| {
                let (done, todo) = (Color32::from_rgb(120, 200, 130), ui.visuals().weak_text_color());
                for (k, (name, state)) in [("Ground and heights", has_height.then(|| "done".to_string())), ("Stems", has_trees.then(|| format!("{n_trees} found"))), ("Trees", segmented.then(|| "segmented".to_string()))].into_iter().enumerate() {
                    let waiting = if outdated && k == 2 { "to be segmented again" } else { "not yet" };
                    let text = format!("{}. {name}: {}", k + 1, state.as_deref().unwrap_or(waiting));
                    ui.label(egui::RichText::new(text).small().color(if state.is_some() { done } else { todo }));
                }
            });
        });

        tool_rule(ui, "Ground and heights");

        tool_section("Ground and heights").default_open(true).show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.selectable_value(&mut p.use_pmf, false, "Cloth simulation");
                ui.selectable_value(&mut p.use_pmf, true, "Morphological");
            });
            egui::Grid::new("ground").num_columns(2).show(ui, |ui| {
                if p.use_pmf {
                    row(ui, "Cell size (m)", egui::DragValue::new(&mut p.pmf.cell_size).range(0.05..=10.0).speed(0.01));
                    row(ui, "Largest window (m)", egui::DragValue::new(&mut p.pmf.max_window).range(1.0..=100.0).speed(0.1));
                    row(ui, "Slope", egui::DragValue::new(&mut p.pmf.slope).range(0.0..=3.0).speed(0.01));
                    row(ui, "Height threshold (m)", egui::DragValue::new(&mut p.pmf.initial_distance).range(0.0..=5.0).speed(0.01));
                } else {
                    row(ui, "Cloth resolution (m)", egui::DragValue::new(&mut p.csf.cloth_resolution).range(0.05..=10.0).speed(0.01));
                    row(ui, "Rigidness (1 steep to 3 flat)", egui::DragValue::new(&mut p.csf.rigidness).range(1..=3));
                    row(ui, "Height threshold (m)", egui::DragValue::new(&mut p.csf.class_threshold).range(0.01..=5.0).speed(0.01));
                }
                row(ui, "Terrain model cell (m)", egui::DragValue::new(&mut p.dtm_resolution).range(0.05..=20.0).speed(0.01));
            });
            if p.use_pmf {
                if settings::section(ui, "pmf", |ui| settings::pmf_params(ui, &mut p.pmf)) {
                p.pmf = Default::default();
            }
            } else {
                if settings::section(ui, "csf", |ui| settings::csf_params(ui, &mut p.csf)) {
                p.csf = Default::default();
            }
            }
            ui.horizontal(|ui| {
                if ui.add_enabled(idle, egui::Button::new("Classify ground and take heights")).on_hover_text("Writes the attributes 'classification' and 'height'").clicked() {
                    step = Some(Next::Ground);
                }
                command_button(ui, &mut self.copy_command, commands::Tool::Ground);
            });
            ui.horizontal(|ui| {
                if ui.add_enabled(idle && has_dtm, egui::Button::new("Export terrain model…")).clicked() {
                    if let (Some(dtm), Some(path)) = (self.viewer.layer(id).and_then(|l| l.dtm.clone()), raster_dialog("dtm.tif")) {
                        let mark = self.viewer.layer(id).and_then(|l| l.marked(Product::Terrain));
                        jobs.push("Exporting terrain model", move || ops::exported(ops::export_dtm(&dtm, &path), id, Product::Terrain, mark));
                    }
                }
                if ui.add_enabled(idle && has_height, egui::Button::new("Export canopy height…")).clicked() {
                    if let Some(path) = raster_dialog("chm.tif") {
                        let (cloud, resolution) = (cloud.clone(), p.chm_resolution);
                        jobs.push("Exporting canopy height model", move || ops::export_chm(&cloud, resolution, &path));
                    }
                }
            });
            ui.horizontal(|ui| {
                ui.label("Canopy height cell (m)");
                ui.add(egui::DragValue::new(&mut p.chm_resolution).range(0.05..=20.0).speed(0.01)).on_hover_text("Cell of the canopy height model that is exported: the greatest height above ground in each cell");
                command_button(ui, &mut self.copy_command, commands::Tool::Chm);
            });
        });

        tool_rule(ui, "Trees");

        tool_section("Trees").default_open(true).show(ui, |ui| {
            tool_part(ui, "Trees", "STEMS");
            egui::Grid::new("stems").num_columns(2).show(ui, |ui| {
                row(ui, "Lowest slice (m)", egui::DragValue::new(&mut p.stems.slice_min).range(0.1..=20.0).speed(0.05));
                row(ui, "Highest slice (m)", egui::DragValue::new(&mut p.stems.slice_max).range(0.5..=40.0).speed(0.05));
                row(ui, "Smallest radius (m)", egui::DragValue::new(&mut p.stems.min_radius).range(0.005..=1.0).speed(0.001));
                row(ui, "Largest radius (m)", egui::DragValue::new(&mut p.stems.max_radius).range(0.05..=5.0).speed(0.01));
                row(ui, "Fewest slices", egui::DragValue::new(&mut p.stems.min_slices).range(2..=40));
            });
            if p.stems.slice_max < p.stems.slice_min {
                p.stems.slice_max = p.stems.slice_min;
            }
            if settings::section(ui, "stems", |ui| settings::stem_params(ui, &mut p.stems)) {
                p.stems = Params::default().stems;
            }
            if ui.add_enabled(idle && has_height, egui::Button::new("Detect stems")).on_disabled_hover_text("Needs heights: run Ground and heights first").clicked() {
                step = Some(Next::Stems);
            }
            ui.separator();
            tool_part(ui, "Trees", "SEGMENTATION");
            egui::Grid::new("segment").num_columns(2).show(ui, |ui| {
                row(ui, "Graph voxel (m)", egui::DragValue::new(&mut p.segment.voxel_size).range(0.01..=1.0).speed(0.005));
                row(ui, "Longest edge (m)", egui::DragValue::new(&mut p.segment.max_edge).range(0.05..=10.0).speed(0.05));
                row(ui, "Crown reach (m, 0 = no limit)", egui::DragValue::new(&mut p.segment.max_reach).range(0.0..=100.0).speed(0.1));
                row(ui, "Understorey height (m, 0 = off)", egui::DragValue::new(&mut p.segment.understorey_height).range(0.0..=50.0).speed(0.5));
            });
            if settings::section(ui, "segment", |ui| {
                settings::height_percentile(ui, &mut p.height_percentile);
                settings::segment_params(ui, &mut p.segment);
            }) {
                (p.segment, p.height_percentile) = (Params::default().segment, 100.0);
            }
            if ui.add_enabled(idle && has_height && has_trees, egui::Button::new("Segment trees")).on_disabled_hover_text("Needs stems: run Detect stems first").on_hover_text("Writes the attribute 'tree_id' and the tree heights").clicked() {
                step = Some(Next::Segment);
            }
            ui.separator();
            tool_part(ui, "Trees", "PRUNING");
            egui::Grid::new("prune").num_columns(2).show(ui, |ui| {
                row(ui, "Lowest tree kept (m)", egui::DragValue::new(&mut p.prune.min_height).range(0.0..=50.0).speed(0.1));
                row(ui, "Least height / diameter", egui::DragValue::new(&mut p.prune.min_slenderness).range(0.0..=200.0).speed(0.5));
                row(ui, "Applies above diameter (m)", egui::DragValue::new(&mut p.prune.slender_min_dbh).range(0.0..=5.0).speed(0.01));
                let mut widest = p.prune.max_dbh.unwrap_or(0.0);
                row(ui, "Widest stem kept (m, 0 = no limit)", egui::DragValue::new(&mut widest).range(0.0..=10.0).speed(0.01));
                p.prune.max_dbh = (widest > 0.0).then_some(widest);
                row(ui, "Merge stems within (m)", egui::DragValue::new(&mut p.prune.merge_radius).range(0.0..=5.0).speed(0.01));
                row(ui, "Slices of a short stem", egui::DragValue::new(&mut p.prune.short_slices).range(0..=40));
                row(ui, "Least quality of a short stem", egui::DragValue::new(&mut p.prune.min_quality_short).range(0.0..=1.0).speed(0.01));
            });
            if settings::section(ui, "prune", |ui| settings::prune_params(ui, &mut p.prune)) {
                p.prune = Params::default().prune;
            }
            ui.horizontal(|ui| {
                if ui.add_enabled(idle && has_trees && segmented, egui::Button::new("Prune trees")).on_disabled_hover_text(if outdated { "The stems were detected again: run Segment trees again first" } else { "Needs segmented trees: run Segment trees first" }).on_hover_text("Removes what is not a tree and renumbers the rest by diameter; models and crown metrics are to be made again").clicked() {
                    step = Some(Next::Prune);
                }
                command_button(ui, &mut self.copy_command, commands::Tool::Trees);
            });
        });

        tool_rule(ui, "Subsample and clean");

        tool_section("Subsample and clean").show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.add(egui::DragValue::new(&mut p.voxel_size).range(0.001..=10.0).speed(0.005).suffix(" m")).on_hover_text("One point is kept in each cube of this edge");
                if ui.add_enabled(idle, egui::Button::new("Voxel downsample")).clicked() {
                    let (cloud, name, size, centroid) = (cloud.clone(), name.clone(), p.voxel_size, p.clean.centroid);
                    jobs.push("Voxel downsample", move || ops::voxel_downsample(&name, &cloud, size, centroid));
                }
                command_button(ui, &mut self.copy_command, commands::Tool::Downsample);
            });
            ui.horizontal(|ui| {
                ui.add(egui::DragValue::new(&mut p.random_points).range(1..=usize::MAX).speed(10_000.0).suffix(" points")).on_hover_text("How many points to keep, chosen at random");
                if ui.add_enabled(idle, egui::Button::new("Random subsample")).clicked() {
                    let (cloud, name, n, seed) = (cloud.clone(), name.clone(), p.random_points, p.clean.seed);
                    jobs.push("Random subsample", move || ops::random_subsample(&name, &cloud, n, seed));
                }
            });
            ui.horizontal(|ui| {
                ui.add(egui::DragValue::new(&mut p.outlier_k).range(2..=200).prefix("k ")).on_hover_text("Neighbours each point's mean distance is taken over");
                ui.add(egui::DragValue::new(&mut p.outlier_ratio).range(0.1..=10.0).speed(0.05).prefix("σ ")).on_hover_text("A point is dropped when its mean distance to its neighbours is more than this many standard deviations above the mean of the cloud. Lower removes more");
                if ui.add_enabled(idle, egui::Button::new("Remove outliers")).on_hover_text("Drop points whose mean distance to their k neighbours is more than σ standard deviations above the mean").clicked() {
                    let (cloud, name, k, ratio) = (cloud.clone(), name.clone(), p.outlier_k, p.outlier_ratio);
                    jobs.push("Removing outliers", move || ops::outlier_removal(&name, &cloud, k, ratio));
                }
            });
        });

        tool_rule(ui, "Crop and filter");

        tool_section("Crop and filter").show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.label("Centre");
                ui.add(egui::DragValue::new(&mut p.crop_centre[0]).speed(0.1).prefix("x ")).on_hover_text("Easting of the centre of the circle; click a point in the view and choose 'Use as crop centre' to set it");
                ui.add(egui::DragValue::new(&mut p.crop_centre[1]).speed(0.1).prefix("y ")).on_hover_text("Northing of the centre of the circle");
            });
            ui.horizontal(|ui| {
                ui.add(egui::DragValue::new(&mut p.crop_radius).range(0.1..=100_000.0).speed(0.1).prefix("radius ").suffix(" m")).on_hover_text("Points within this horizontal distance of the centre are kept, whatever their height");
                if ui.add_enabled(idle, egui::Button::new("Crop to circle")).on_hover_text("Click a point in the view, then 'Use as crop centre', to place the circle").clicked() {
                    let (cloud, name, c, r, z) = (cloud.clone(), name.clone(), p.crop_centre, p.crop_radius, (p.clean.zmin, p.clean.zmax));
                    jobs.push("Cropping", move || ops::crop_cylinder(&name, &cloud, c, r, z));
                }
            });
            crop_now = crop::panel(ui, &mut self.crop, &mut self.crop_outside, idle);
            ui.separator();
            ui.label("Keep the points for which this holds:");
            ui.add(egui::TextEdit::singleline(&mut p.expression).hint_text("height > 2 & classification != 2").desired_width(f32::INFINITY));
            if ui.add_enabled(idle, egui::Button::new("Filter")).on_hover_text("Attribute names, x, y, z, comparisons, & | !, arithmetic").clicked() {
                let (cloud, name, e) = (cloud.clone(), name.clone(), p.expression.clone());
                jobs.push("Filtering", move || ops::filter_expression(&name, &cloud, &e));
            }
            if settings::section(ui, "clean", |ui| settings::clean_settings(ui, &mut p.clean)) {
                p.clean = Default::default();
            }
        });

        if whole {
            self.request_steps(id, vec![Next::Ground, Next::Stems, Next::Segment, Next::Prune]);
        } else if let Some(next) = step {
            self.request_steps(id, vec![next]);
        }
        if crop_now {
            self.apply_crop();
        }
        self.analysis_tools(ui, id);
    }

    // ---------------------------------------------------------- bottom panel

    fn status_bar(&mut self, ui: &mut egui::Ui) {
        if self.jobs.stopping() {
            ui.ctx().request_repaint_after(std::time::Duration::from_millis(100));
        }
        ui.horizontal(|ui| {
            if let Some((name, t)) = self.jobs.current().map(|(n, t)| (n.to_string(), t)) {
                ui.spinner();
                let stopping = self.jobs.stopping();
                if ui.add_enabled(!stopping, egui::Button::new(if stopping { "Stopping…" } else { "Cancel" }).small()).on_hover_text("Stop this step and drop the steps queued behind it. The step is cancelled at once; its computation lets go at its next checkpoint, usually within a few tenths of a second, and a step started before it has waits for it").clicked() {
                    self.jobs.cancel();
                    self.workflow.clear();
                }
                let more = self.jobs.queued();
                let progress = self.jobs.progress();
                if let Some((_, Some(fraction))) = &progress {
                    ui.add(egui::ProgressBar::new(*fraction).desired_width(110.0).desired_height(12.0).text(egui::RichText::new(format!("{:.0} %", 100.0 * fraction)).small()));
                }
                let stage = progress.map(|(label, _)| format!("  |  {label}")).unwrap_or_default();
                let last = self.log.last().filter(|(_, text)| text.starts_with("  ")).map(|(_, text)| format!("  |  {}", text.trim())).unwrap_or_default();
                ui.add(egui::Label::new(format!("{name}… {:.0} s{}{stage}{last}", t.as_secs_f64(), if more > 0 { format!("  (+{more} queued)") } else { String::new() })).truncate());
                ui.ctx().request_repaint_after(std::time::Duration::from_millis(250));
            } else if let Some((name, t)) = self.jobs.letting_go().map(|(n, t)| (n.to_string(), t)).filter(|(_, t)| t.as_secs_f64() > 0.5 || self.jobs.queued() > 0) {
                // Cancelled as far as the interface goes; the computation has yet to reach a checkpoint.
                let more = self.jobs.queued();
                ui.spinner();
                ui.add(egui::Label::new(format!("{name} was cancelled; its computation is letting go… {:.0} s{}", t.as_secs_f64(), if more > 0 { format!("  ({more} queued behind it)") } else { String::new() })).truncate()).on_hover_text("A computation stops at its next checkpoint. What cannot be interrupted is one long call: the building of a cloud's search tree, the decoding of a block of a compressed file, a read through RiVLib. Nothing else starts until it has let go");
                ui.ctx().request_repaint_after(std::time::Duration::from_millis(100));
            } else if let Some((error, text)) = self.log.last() {
                let label = egui::Label::new(if *error { egui::RichText::new(text).color(Color32::from_rgb(240, 110, 100)) } else { egui::RichText::new(text) }).truncate();
                if ui.add(label.sense(Sense::click())).on_hover_text("Show all messages").clicked() {
                    self.show_log = true;
                }
            } else {
                ui.weak("Drag to turn, right-drag or Shift-drag to pan, scroll to zoom, click a point to turn about it.");
            }
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                self.usage_meter(ui);
                let shown: usize = self.viewer.layers.iter().filter(|l| l.visible).map(|l| l.order.len()).sum();
                let total: usize = self.viewer.layers.iter().filter(|l| l.visible).map(|l| l.cloud.len()).sum();
                if total > 0 {
                    ui.weak(if shown < total { format!("{} of {} points shown", count(shown), count(total)) } else { format!("{} points", count(total)) });
                }
            });
        });
    }

    /// Processor and memory use of the machine at the end of the status
    /// bar, with this program's share on hover. Memory turns amber at 80 %
    /// of the machine's and red at 92 %.
    fn usage_meter(&mut self, ui: &mut egui::Ui) {
        use crate::usage::bytes;
        let r = self.usage.reading();
        if r.memory_total == 0 {
            return;
        }
        // The figures change whether or not anything else does.
        ui.ctx().request_repaint_after(crate::usage::INTERVAL);
        let fraction = r.memory_fraction();
        let colour = if fraction >= 0.92 {
            Color32::from_rgb(240, 110, 100)
        } else if fraction >= 0.80 {
            Color32::from_rgb(240, 170, 80)
        } else {
            ui.visuals().weak_text_color()
        };
        let own = if r.own_memory > 0 { format!("\nSylva: {} of memory, {:.1} cores busy", bytes(r.own_memory), r.own_cores) } else { String::new() };
        let tip = format!("This machine: {} of {} memory in use ({:.0} %), {:.0} % of {} cores busy{own}", bytes(r.memory_used), bytes(r.memory_total), 100.0 * fraction, r.cpu, r.cores);
        // Right to left: memory at the far end, the processor before it.
        ui.add(egui::Label::new(egui::RichText::new(format!("Mem {} / {}", bytes(r.memory_used), bytes(r.memory_total))).color(colour).monospace())).on_hover_text(&tip);
        ui.add(egui::Label::new(egui::RichText::new(format!("CPU {:>3.0} %", r.cpu)).weak().monospace())).on_hover_text(&tip);
    }

    fn tree_table(&mut self, ui: &mut egui::Ui) {
        let Some(id) = self.selected else { return };
        let Some(layer) = self.viewer.layer(id) else { return };
        let mut trees: Vec<_> = layer.trees.clone();
        let (column, ascending) = self.tree_sort;
        trees.sort_by(|a, b| {
            let o = match column {
                TreeColumn::Id => a.tree_id.cmp(&b.tree_id),
                TreeColumn::Dbh => a.dbh.total_cmp(&b.dbh),
                TreeColumn::Height => a.height.total_cmp(&b.height),
                TreeColumn::Points => a.n_points.cmp(&b.n_points),
                TreeColumn::Quality => a.quality.total_cmp(&b.quality),
            };
            if ascending {
                o
            } else {
                o.reverse()
            }
        });
        let selected = layer.selected_tree;
        let crowns = layer.crowns.clone();
        // Only the trees that pass the thresholds set on the table are shown, counted and exported.
        let all = trees.len();
        let filter = self.filters.trees.clone();
        trees.retain(|t| filter.keeps(&tree_values(t, crowns.get(&t.tree_id))));
        // A tree made by hand may have no diameter.
        let measured: Vec<f64> = trees.iter().map(|t| t.dbh).filter(|d| d.is_finite()).collect();
        let basal: f64 = measured.iter().map(|d| std::f64::consts::PI * 0.25 * d * d).sum();
        let mean_dbh = measured.iter().sum::<f64>() / measured.len().max(1) as f64;
        let mut export = false;
        let mut delete = false;
        let (can_undo, can_redo) = layer.stem_edits();
        let mut history = None;
        ui.horizontal(|ui| {
            ui.strong(filter.count(trees.len(), all, "trees"));
            ui.label(format!("mean DBH {:.1} cm, basal area {basal:.3} m²", mean_dbh * 100.0));
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                export = ui.button("Export CSV…").on_hover_text(if filter.is_set() { "The trees shown: those that pass the thresholds set on the table" } else { "Every tree of the layer" }).clicked();
                delete = ui.add_enabled(selected.is_some() && !self.jobs.busy(), egui::Button::new("Delete tree")).on_disabled_hover_text("Click a tree in the table first").on_hover_text("For a stem that is not a tree: the selected tree goes, with its crown and its structure model, and its points belong to no tree. A stem the detection missed is added from a point picked on it").clicked();
                let idle = !self.jobs.busy();
                if ui.add_enabled(can_redo && idle, egui::Button::new("Redo")).on_hover_text("Do again the stem edit last undone (Ctrl+Shift+Z)").clicked() {
                    history = Some(false);
                }
                if ui.add_enabled(can_undo && idle, egui::Button::new("Undo")).on_hover_text("Undo the last stem added or deleted by hand (Ctrl+Z). Finding the stems, segmenting or pruning the trees again starts the list afresh").clicked() {
                    history = Some(true);
                }
            });
        });
        self.filters.trees.bar(ui, "trees", if crowns.is_empty() { &TREE_COLUMNS[..5] } else { &TREE_COLUMNS[..] });
        let mut clicked = None;
        let mut sort = self.tree_sort;
        let mut header = |ui: &mut egui::Ui, text: &str, col: TreeColumn| {
            let mark = if sort.0 == col { if sort.1 { " ^" } else { " v" } } else { "" };
            if ui.add(egui::Label::new(egui::RichText::new(format!("{text}{mark}")).strong()).sense(Sense::click())).clicked() {
                sort = if sort.0 == col { (col, !sort.1) } else { (col, true) };
            }
        };
        egui_extras::TableBuilder::new(ui)
            .striped(true)
            .sense(Sense::click())
            .cell_layout(egui::Layout::right_to_left(egui::Align::Center))
            .columns(egui_extras::Column::auto().at_least(64.0), if crowns.is_empty() { 8 } else { 11 })
            .header(20.0, |mut h| {
                h.col(|ui| header(ui, "Tree", TreeColumn::Id));
                h.col(|ui| {
                    ui.strong("x (m)");
                });
                h.col(|ui| {
                    ui.strong("y (m)");
                });
                h.col(|ui| header(ui, "DBH (cm)", TreeColumn::Dbh));
                h.col(|ui| header(ui, "Height (m)", TreeColumn::Height));
                h.col(|ui| header(ui, "Points", TreeColumn::Points));
                h.col(|ui| {
                    ui.strong("Lean (°)");
                });
                h.col(|ui| header(ui, "Quality", TreeColumn::Quality));
                for name in if crowns.is_empty() { &[][..] } else { &["Crown area (m²)", "Crown width (m)", "Crown base (m)"][..] } {
                    h.col(|ui| {
                        ui.strong(*name);
                    });
                }
            })
            .body(|body| {
                body.rows(18.0, trees.len(), |mut r| {
                    let t = &trees[r.index()];
                    r.set_selected(selected == Some(t.tree_id));
                    let mut cells = vec![
                        t.tree_id.to_string(),
                        format!("{:.2}", t.x),
                        format!("{:.2}", t.y),
                        if t.dbh.is_finite() { format!("{:.1}", t.dbh * 100.0) } else { "–".into() },
                        if t.height.is_finite() { format!("{:.1}", t.height) } else { "–".into() },
                        t.n_points.to_string(),
                        if t.lean_deg.is_finite() { format!("{:.1}", t.lean_deg) } else { "–".into() },
                        format!("{:.2}", t.quality),
                    ];
                    if !crowns.is_empty() {
                        match crowns.get(&t.tree_id) {
                            Some(m) => cells.extend([format!("{:.1}", m[0]), format!("{:.1}", m[3]), format!("{:.1}", m[1])]),
                            None => cells.extend(["–".to_string(), "–".to_string(), "–".to_string()]),
                        }
                    }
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
        self.tree_sort = sort;
        if let Some(tree_id) = clicked {
            self.select_tree(id, tree_id, true);
            self.product = Some((id, Product::Stems));
        }
        if let (true, Some(tree_id)) = (delete, selected) {
            self.delete_tree(id, tree_id);
        }
        if let Some(undo) = history {
            self.stem_history(undo);
        }
        if export {
            if let Some(path) = rfd::FileDialog::new().set_file_name("trees.csv").add_filter("CSV", &["csv"]).save_file() {
                // In the order of the layer, whatever the table is sorted by.
                let (mut trees, crowns) = self.viewer.layer(id).map(|l| (l.trees.clone(), l.crowns.clone())).unwrap_or_default();
                trees.retain(|t| filter.keeps(&tree_values(t, crowns.get(&t.tree_id))));
                // A table of some of the trees does not hold them all.
                let mark = self.viewer.layer(id).and_then(|l| l.marked(Product::Stems)).filter(|_| !filter.is_set());
                self.jobs.push("Exporting trees", move || ops::exported(ops::export_trees(&trees, &crowns, &path), id, Product::Stems, mark));
            }
        }
    }

    /// Mark a tree as selected and, with `focus`, turn the camera to it.
    fn select_tree(&mut self, layer: u64, tree_id: i64, focus: bool) {
        let Some(l) = self.viewer.layer_mut(layer) else { return };
        let Some(tree) = l.trees.iter().find(|t| t.tree_id == tree_id).cloned() else { return };
        l.selected_tree = Some(tree_id);
        l.overlay_stale = true;
        if focus {
            let l = self.viewer.layer(layer).unwrap();
            let mut p = Viewer::tree_position(l, &tree);
            let h = if tree.height.is_finite() { tree.height } else { 10.0 };
            p[2] += 0.5 * h - 1.3;
            self.viewer.camera.target = self.viewer.local(p);
            self.viewer.camera.distance = (h as f32 * 1.6).max(5.0);
        }
    }

    /// Take up what a click in the view landed on: a point with its tree, a
    /// tree by its stem or its structure model, or another product of a
    /// layer. A click on nothing clears the point.
    fn click_target(&mut self, target: Option<crate::viewer::Target>) {
        use crate::viewer::Target;
        match target {
            Some(Target::Point(p)) => {
                self.selected = Some(p.layer);
                self.product = Some((p.layer, Product::Points));
                let tree = self.viewer.layer(p.layer).and_then(|l| l.cloud.attr("tree_id").filter(|_| !l.labels_outdated).map(|a| a.get_f64(p.index) as i64)).filter(|t| *t > 0);
                if let Some(tree_id) = tree {
                    self.select_tree(p.layer, tree_id, false);
                } else if let Some(tree_id) = self.viewer.layer(p.layer).and_then(|l| l.stem_at_point(p.point)) {
                    // No label on the point: before the trees are segmented a stem is taken by
                    // the points on it, which lie in front of its ring and its line. The stems
                    // are what is chosen then, so that Delete removes a false one.
                    self.select_tree(p.layer, tree_id, false);
                    self.product = Some((p.layer, Product::Stems));
                    self.tab = Tab::Trees;
                }
                self.pick = Some(p);
            }
            Some(Target::Tree { layer, tree_id, product }) => {
                self.pick = None;
                self.choose_product(layer, product);
                if let Some(l) = self.viewer.layer_mut(layer) {
                    // A model may stand for a tree that is not in the list (a layer modelled whole).
                    l.selected_tree = Some(tree_id);
                    l.overlay_stale = true;
                }
            }
            Some(Target::Product { layer, product }) => {
                self.pick = None;
                self.choose_product(layer, product);
            }
            Some(Target::Link { layer, link }) => {
                self.pick = None;
                self.choose_product(layer, Product::Survey);
                let text = self.viewer.layer(layer).and_then(|l| l.survey.as_ref()).and_then(|s| {
                    let l = s.links.get(link)?;
                    let name = |k: usize| s.scans.get(k).map_or_else(|| format!("scan {k}"), |scan| scan.name.clone());
                    Some(format!("Pair {} and {}: {}, fitness {:.2}, RMSE {:.1} mm{}", name(l.i), name(l.j), if l.accepted { "accepted" } else { "rejected" }, l.fitness, l.rmse * 1000.0, if l.reason.is_empty() { String::new() } else { format!(" ({})", l.reason) }))
                });
                if let Some(text) = text {
                    self.note(false, text);
                }
            }
            None => self.pick = None,
        }
    }

    // ------------------------------------------------------------------ view

    fn view(&mut self, ui: &mut egui::Ui) {
        let rect = ui.available_rect_before_wrap();
        self.view_rect = rect;
        let response = ui.allocate_rect(rect, Sense::click_and_drag());
        let ppp = ui.ctx().pixels_per_point();
        let size_points = [rect.width().max(1.0), rect.height().max(1.0)];
        let size = [(rect.width() * ppp).round().max(1.0) as u32, (rect.height() * ppp).round().max(1.0) as u32];

        // Camera.
        let hold = self.crop_input(ui, &response, rect);
        let cam = &mut self.viewer.camera;
        let shift = ui.input(|i| i.modifiers.shift);
        let d = response.drag_delta();
        let editing = self.editing.is_some();
        if hold {
            // The pointer belongs to the crop shape.
        } else if editing && self.edit_tool != editor::Tool::Navigate {
            // The left button belongs to the tool in hand, so the camera turns on the right one.
            if response.dragged_by(egui::PointerButton::Secondary) && !shift {
                cam.orbit(d.x, d.y);
            } else if response.dragged_by(egui::PointerButton::Secondary) || response.dragged_by(egui::PointerButton::Middle) {
                cam.pan(d.x, d.y, size_points[1]);
            }
        } else if response.dragged_by(egui::PointerButton::Primary) && !shift {
            cam.orbit(d.x, d.y);
        } else if response.dragged_by(egui::PointerButton::Primary) || response.dragged_by(egui::PointerButton::Secondary) || response.dragged_by(egui::PointerButton::Middle) {
            cam.pan(d.x, d.y, size_points[1]);
        }
        if response.hovered() && !hold {
            let (scroll, pinch) = ui.input(|i| (i.smooth_scroll_delta.y, i.zoom_delta()));
            if scroll != 0.0 || pinch != 1.0 {
                cam.zoom((-scroll * 0.0025).exp() / pinch);
            }
            // While editing the keys belong to the editor.
            if !editing && !ui.ctx().text_edit_focused() {
                let (fit, top) = ui.input(|i| (i.key_pressed(egui::Key::F), i.key_pressed(egui::Key::T)));
                if top {
                    self.viewer.camera.top();
                }
                if fit || top {
                    self.viewer.fit();
                }
            }
        }

        // What a click does belongs to the tool in hand.
        if editing {
            self.edit_input(ui, &response, rect);
        } else if self.crop_takes_clicks() {
            // The clicks place the corners of the shape drawn over the view.
        } else {
            self.tool_input(ui, &response, rect);
        }

        // Draw the scene if anything it depends on changed.
        let shown: usize = self.viewer.layers.iter().filter(|l| l.visible && l.show_points).map(|l| l.order.len()).sum();
        if self.drawn.as_ref().is_some_and(|d| d.camera != self.viewer.camera) || response.dragged() {
            self.moved = Some(std::time::Instant::now());
        }
        // Moving until the camera has been still a moment: the whole cloud is
        // not drawn between two turns of the wheel.
        let resting = self.moved.map(|t| REST.saturating_sub(t.elapsed()));
        let moving = resting.is_some_and(|left| !left.is_zero());
        if !moving {
            self.moved = None;
        }
        // While the segmentation is edited every point stays in view as the camera moves: a tree is
        // judged by its thin parts, and a lasso is drawn round what is seen.
        let fraction = if moving && !editing { self.pace.fraction(shown) } else { 1.0 };
        let stale = self.viewer.sync();
        let now = Drawn { camera: self.viewer.camera.clone(), settings: self.viewer.settings.clone(), section: self.viewer.section, size, thinned: fraction < 1.0, visible: self.viewer.layers.iter().filter(|l| l.visible).map(|l| (l.id, l.show_points)).collect() };
        if stale || self.drawn.as_ref() != Some(&now) {
            let start = std::time::Instant::now();
            self.viewer.draw(size, fraction);
            if moving && shown > Pace::MIN {
                // Wait for the frame, to know what it cost. The first after a
                // rest is not counted: the whole cloud may still be drawing.
                let done = self.viewer.renderer.as_ref().is_some_and(|r| r.finish(std::time::Duration::from_millis(250)));
                if done && self.paced {
                    self.pace.timed((fraction as f64 * shown as f64) as usize, fraction < 1.0, start.elapsed().as_secs_f64());
                }
            }
            self.paced = moving;
            self.drawn = Some(now);
        }
        if let Some(left) = resting.filter(|_| moving) {
            // Come back for the whole cloud.
            ui.ctx().request_repaint_after(left + std::time::Duration::from_millis(5));
        }
        if let Some(renderer) = &self.viewer.renderer {
            if let Some(output) = renderer.output() {
                let mut er = self.egui_renderer.write();
                match &mut self.texture {
                    Some((id, registered)) => {
                        if *registered != renderer.size() {
                            er.update_egui_texture_from_wgpu_texture(&self.device, output, wgpu::FilterMode::Nearest, *id);
                            *registered = renderer.size();
                        }
                    }
                    None => self.texture = Some((er.register_native_texture(&self.device, output, wgpu::FilterMode::Nearest), renderer.size())),
                }
            }
        }
        let painter = ui.painter_at(rect);
        match self.texture {
            Some((id, _)) if !self.viewer.layers.is_empty() => {
                painter.image(id, rect, Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)), Color32::WHITE);
            }
            _ => {
                let bg = self.viewer.settings.background;
                painter.rect_filled(rect, 0.0, Color32::from_rgb(bg[0], bg[1], bg[2]));
                if self.jobs.busy() {
                    painter.text(rect.center(), egui::Align2::CENTER_CENTER, "Reading…", egui::FontId::proportional(18.0), Color32::from_gray(150));
                } else {
                    self.welcome(ui, rect);
                }
            }
        }
        if !self.viewer.layers.is_empty() {
            self.overlays(&painter, rect);
            self.edit_overlays(&painter, rect);
            self.crop_overlays(&painter, rect);
            if self.editing.is_none() {
                self.tool_overlays(&painter, rect, ui.ctx().pointer_hover_pos());
            }
            self.scale_bar(&painter, rect);
            self.view_buttons(ui.ctx(), rect);
        }
        self.busy_chip(&painter, rect);
        self.alert_banner(ui.ctx(), rect);
        self.drop_hint(ui, rect);
        if self.lasso.len() > 1 {
            let points: Vec<Pos2> = self.lasso.iter().map(|p| Pos2::new(rect.left() + p[0], rect.top() + p[1])).collect();
            painter.add(egui::Shape::closed_line(points.clone(), Stroke::new(3.0, Color32::from_black_alpha(160))));
            painter.add(egui::Shape::closed_line(points, Stroke::new(1.5, Color32::from_rgb(255, 235, 120))));
        }
    }

    /// What is drawn over the scene: marks, labels, the legend and the axes.
    fn overlays(&self, painter: &egui::Painter, rect: Rect) {
        let cam = &self.viewer.camera;
        let size = [rect.width().max(1.0), rect.height().max(1.0)];
        let screen = |p: [f64; 3]| cam.to_screen(self.viewer.local(p), size).map(|(px, _)| Pos2::new(rect.left() + px[0], rect.top() + px[1]));
        let outline = Stroke::new(3.0, Color32::from_black_alpha(160));
        let font = egui::FontId::proportional(13.0);
        let text = |pos: Pos2, anchor, s: String, color| {
            for o in [egui::vec2(1.0, 1.0), egui::vec2(-1.0, 1.0), egui::vec2(1.0, -1.0), egui::vec2(-1.0, -1.0)] {
                painter.text(pos + o, anchor, &s, font.clone(), Color32::from_black_alpha(200));
            }
            painter.text(pos, anchor, s, font.clone(), color);
        };

        if let Some(pos) = self.pick.as_ref().and_then(|p| screen(p.point)) {
            painter.circle_stroke(pos, 6.0, outline);
            painter.circle_stroke(pos, 6.0, Stroke::new(1.5, Color32::WHITE));
        }
        let pts: Vec<Pos2> = self.measure.iter().filter_map(|p| screen(*p)).collect();
        for p in &pts {
            painter.circle_filled(*p, 4.0, Color32::from_rgb(255, 120, 60));
        }
        if self.measure.len() == 2 && pts.len() == 2 {
            painter.line_segment([pts[0], pts[1]], outline);
            painter.line_segment([pts[0], pts[1]], Stroke::new(1.5, Color32::from_rgb(255, 120, 60)));
            let (a, b) = (self.measure[0], self.measure[1]);
            let (dx, dy, dz) = (b[0] - a[0], b[1] - a[1], b[2] - a[2]);
            let label = format!("{:.3} m  (horizontal {:.3}, vertical {:.3})", (dx * dx + dy * dy + dz * dz).sqrt(), dx.hypot(dy), dz.abs());
            text(pts[0].lerp(pts[1], 0.5) + egui::vec2(0.0, -10.0), egui::Align2::CENTER_BOTTOM, label, Color32::WHITE);
        } else if self.tools.tool == tools::ViewTool::Measure {
            text(rect.center_top() + egui::vec2(0.0, 10.0), egui::Align2::CENTER_TOP, format!("Measure: click the {} point", if self.measure.is_empty() { "first" } else { "second" }), Color32::WHITE);
        }

        // Tree numbers, while there are few enough to read.
        if self.viewer.settings.show_stems {
            for layer in self.viewer.layers.iter().filter(|l| l.visible && l.review.is_none() && !l.trees.is_empty() && l.trees.len() <= 400) {
                for t in &layer.trees {
                    // A tree the section leaves out is not numbered either.
                    let place = Viewer::tree_position(layer, t);
                    if self.viewer.section.is_some_and(|s| !s.holds(place)) {
                        continue;
                    }
                    if let Some(pos) = screen(place).filter(|p| rect.contains(*p)) {
                        let chosen = layer.selected_tree == Some(t.tree_id);
                        text(pos + egui::vec2(6.0, 0.0), egui::Align2::LEFT_CENTER, t.tree_id.to_string(), if chosen { Color32::from_rgb(255, 120, 220) } else { Color32::from_rgb(255, 225, 120) });
                    }
                }
            }
        }

        // Scanner positions: a dot that shows from any distance, and the names while there are few enough to read.
        if self.viewer.settings.show_stems {
            for layer in self.viewer.layers.iter().filter(|l| l.visible) {
                let survey = layer.survey.iter().filter(|_| layer.shown(Product::Survey)).flat_map(|s| s.scans.iter().zip(&s.scanners)).filter_map(|(scan, at)| at.map(|at| (&scan.name, at)));
                let own = layer.scanners.iter().filter(|_| layer.shown(Product::Scanners)).map(|s| (&s.name, s.at));
                let named = layer.scanners.len() <= 200;
                for (name, at) in survey.chain(own) {
                    if self.viewer.section.is_some_and(|s| !s.holds(at)) {
                        continue;
                    }
                    if let Some(pos) = screen(at).filter(|p| rect.contains(*p)) {
                        painter.circle(pos, if named { 5.0 } else { 2.0 }, Color32::from_rgb(70, 170, 255), Stroke::new(1.0, Color32::WHITE));
                        if named {
                            text(pos + egui::vec2(8.0, -8.0), egui::Align2::LEFT_BOTTOM, name.clone(), Color32::WHITE);
                        }
                    }
                }
            }
        }

        // Legend of the selected layer's colour ramp.
        if let Some(layer) = self.selected_layer().filter(|l| l.visible) {
            let s = &layer.style;
            let name = match &s.source {
                Source::Elevation => Some("z (m)".to_string()),
                Source::Attr(n) => Some(n.clone()),
                _ => None,
            };
            if let (Some(name), false) = (name, s.labels) {
                let bar = Rect::from_min_size(rect.right_top() + egui::vec2(-34.0, 34.0), egui::vec2(16.0, 180.0));
                const STEPS: usize = 60;
                for k in 0..STEPS {
                    let c = s.ramp.sample(1.0 - (k as f64 + 0.5) / STEPS as f64);
                    let y0 = bar.top() + bar.height() * k as f32 / STEPS as f32;
                    painter.rect_filled(Rect::from_min_max(Pos2::new(bar.left(), y0), Pos2::new(bar.right(), y0 + bar.height() / STEPS as f32 + 0.5)), 0.0, Color32::from_rgb(c[0], c[1], c[2]));
                }
                painter.rect_stroke(bar, 0.0, Stroke::new(1.0, Color32::from_gray(200)), egui::StrokeKind::Outside);
                text(bar.right_top() + egui::vec2(0.0, -8.0), egui::Align2::RIGHT_BOTTOM, name, Color32::WHITE);
                text(bar.left_top() + egui::vec2(-6.0, 0.0), egui::Align2::RIGHT_TOP, short(s.max), Color32::WHITE);
                text(bar.left_bottom() + egui::vec2(-6.0, 0.0), egui::Align2::RIGHT_BOTTOM, short(s.min), Color32::WHITE);
            }
        }

        // Axes, bottom left.
        let (r, u, _) = cam.axes();
        let centre = rect.left_bottom() + egui::vec2(44.0, -44.0);
        let mut axes = [([1.0, 0.0, 0.0], "x", Color32::from_rgb(235, 90, 80)), ([0.0, 1.0, 0.0], "y", Color32::from_rgb(110, 200, 90)), ([0.0, 0.0, 1.0], "z", Color32::from_rgb(90, 150, 245))].map(|(a, name, color)| {
            let v = egui::vec2(crate::camera::dot(a, r), -crate::camera::dot(a, u)) * 30.0;
            (v, name, color)
        });
        axes.sort_by(|a, b| a.0.length().total_cmp(&b.0.length()));
        for (v, name, color) in axes {
            painter.line_segment([centre, centre + v], Stroke::new(2.0, color));
            if v.length() > 6.0 {
                text(centre + v * 1.25, egui::Align2::CENTER_CENTER, name.to_string(), color);
            }
        }
    }

    // ------------------------------------------------------------- the frame

    /// The layers, the tools, the results and the view of them.
    fn main_panels(&mut self, ui: &mut egui::Ui) {
        egui::Panel::top("view tools").show(ui, |ui| self.toolbar(ui));
        egui::Panel::bottom("status").show(ui, |ui| self.status_bar(ui));
        if self.selected_layer().is_some_and(|l| !l.trees.is_empty() || l.qsm.is_some() || !l.charts.is_empty() || l.survey.is_some() || !l.pictures.is_empty() || l.epochs.is_some()) {
            egui::Panel::bottom("results").resizable(true).default_size(230.0).min_size(100.0).show(ui, |ui| self.results(ui));
        }
        egui::Panel::left("layers").resizable(true).default_size(270.0).min_size(220.0).show(ui, |ui| {
            egui::ScrollArea::vertical().show(ui, |ui| self.layers_panel(ui));
        });
        egui::Panel::right("tools").resizable(true).default_size(310.0).min_size(260.0).show(ui, |ui| {
            egui::ScrollArea::vertical().show(ui, |ui| {
                // No step runs while the labels are being edited by hand.
                if self.editing.is_some() {
                    self.edit_panel(ui);
                } else {
                    self.tools_panel(ui);
                }
            });
        });
        egui::CentralPanel::default().frame(egui::Frame::NONE).show(ui, |ui| self.view(ui));
    }

    /// The coregistration workspace, in the place of all that.
    fn coreg_panels(&mut self, ui: &mut egui::Ui) {
        egui::Panel::top("coreg tools").show(ui, |ui| self.coreg_bar(ui));
        egui::Panel::bottom("status").show(ui, |ui| self.status_bar(ui));
        egui::Panel::left("coreg scans").resizable(true).default_size(270.0).min_size(220.0).show(ui, |ui| {
            egui::ScrollArea::vertical().show(ui, |ui| self.coreg_scans(ui));
        });
        egui::Panel::right("coreg steps").resizable(true).default_size(330.0).min_size(290.0).show(ui, |ui| {
            egui::ScrollArea::vertical().show(ui, |ui| self.coreg_tools(ui));
        });
        if self.coreg.bench.is_some() {
            egui::Panel::bottom("coreg tables").resizable(true).default_size(170.0).min_size(80.0).show(ui, |ui| self.coreg_sheet(ui));
        }
        egui::CentralPanel::default().frame(egui::Frame::NONE).show(ui, |ui| self.coreg_view(ui));
    }

    pub fn ui(&mut self, ui: &mut egui::Ui) {
        let ctx = ui.ctx().clone();
        self.poll_jobs(&ctx);
        self.shortcuts(&ctx);
        self.guard_close(&ctx);
        self.title_window(&ctx);
        for path in ctx.input(|i| i.raw.dropped_files.iter().map(|f| f.path().to_path_buf()).filter(|p| !p.as_os_str().is_empty()).collect::<Vec<_>>()) {
            self.open(path);
        }

        egui::Panel::top("menu").show(ui, |ui| self.menu(ui));
        if self.show_coreg {
            self.coreg_panels(ui);
        } else {
            self.main_panels(ui);
        }

        let mut show_log = self.show_log;
        egui::Window::new("Messages").open(&mut show_log).default_size([560.0, 260.0]).show(&ctx, |ui| {
            egui::ScrollArea::vertical().stick_to_bottom(true).show(ui, |ui| {
                for (error, text) in &self.log {
                    if *error {
                        ui.colored_label(Color32::from_rgb(240, 110, 100), text);
                    } else {
                        ui.label(text);
                    }
                }
                if self.log.is_empty() {
                    ui.weak("Nothing yet.");
                }
            });
        });
        self.show_log = show_log;
        self.copy_commands(&ctx);
        self.batch_window(&ctx);
        self.rxp_window(&ctx);
        self.bundle_window(&ctx);
        self.controls_window(&ctx);
        self.confirm_window(&ctx);
        let mut show_about = self.show_about;
        egui::Window::new("About Sylva").open(&mut show_about).collapsible(false).resizable(false).show(&ctx, |ui| {
            ui.label(format!("Sylva {}", env!("CARGO_PKG_VERSION")));
            ui.label("Terrestrial and airborne laser scanning processing for forest ecology and remote sensing.");
            ui.hyperlink("https://github.com/UQ-EORC/Sylva");
            ui.label("Free software under the GNU General Public License v3.0 or later. There is no warranty, to the extent permitted by law.");
        });
        self.show_about = show_about;
    }
}

/// The button that asks for the command of a tool.
fn command_button(ui: &mut egui::Ui, request: &mut Option<commands::Tool>, tool: commands::Tool) {
    if ui.small_button("Command").on_hover_text("Copy the sylva command that runs this tool with these settings on this layer's file. Settings the command line cannot carry are listed with it").clicked() {
        *request = Some(tool);
    }
}

/// A parameter in a grid: its label, then its field, with what it means
/// (see [`crate::tips`]) shown when the pointer rests on either.
fn row(ui: &mut egui::Ui, label: &str, widget: impl egui::Widget) {
    let tip = crate::tips::tip(label);
    // Every labelled parameter is explained: a new one must be added to the list.
    #[cfg(test)]
    assert!(!tip.is_empty(), "no explanation for the parameter {label:?}");
    let (name, field) = (ui.label(label), ui.add(widget));
    if !tip.is_empty() {
        name.on_hover_text(tip);
        field.on_hover_text(tip);
    }
    ui.end_row();
}

fn raster_dialog(name: &str) -> Option<PathBuf> {
    rfd::FileDialog::new().set_file_name(name).add_filter("GeoTIFF", &["tif", "tiff"]).add_filter("ESRI ASCII grid", &["asc"]).save_file()
}

/// A number in few characters, for the legend.
fn short(v: f64) -> String {
    let a = v.abs();
    if a == 0.0 {
        "0".into()
    } else if !(0.01..100_000.0).contains(&a) {
        format!("{v:.2e}")
    } else if a >= 100.0 {
        format!("{v:.0}")
    } else if a >= 10.0 {
        format!("{v:.1}")
    } else {
        format!("{v:.2}")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An interface with no window, and the frame a window would give it.
    pub(super) fn headless_app() -> Option<(App, egui::Context)> {
        let Ok(headless) = Renderer::headless() else {
            eprintln!("no graphics adapter: skipped");
            return None;
        };
        let (device, queue) = (headless.device().clone(), headless.queue().clone());
        let painter = Arc::new(RwLock::new(egui_wgpu::Renderer::new(&device, wgpu::TextureFormat::Rgba8Unorm, egui_wgpu::RendererOptions::default())));
        let start = crate::Start { demo: false, process: false, analyse: false, demo_survey: false, pulses: false };
        Some((App::new(device, queue, painter, Vec::new(), start, crate::ViewOptions::default()), egui::Context::default()))
    }

    /// Lay out frames until the work queued is done.
    pub(super) fn settle(app: &mut App, ctx: &egui::Context) {
        let input = || egui::RawInput { screen_rect: Some(Rect::from_min_size(Pos2::ZERO, egui::vec2(1200.0, 800.0))), ..Default::default() };
        let (mut frames, mut settled) = (0, 0);
        while settled < 3 {
            let _ = ctx.run_ui(input(), |ui| app.ui(ui));
            settled = if app.busy() { 0 } else { settled + 1 };
            frames += 1;
            assert!(frames < 400_000, "the work never finished");
            if app.busy() {
                std::thread::sleep(std::time::Duration::from_millis(2));
            }
        }
    }

    /// A batch reads each file, runs its steps, writes its results and lets
    /// the layer go; a file that cannot be read is noted and the rest go on.
    #[test]
    fn a_batch_processes_every_file_and_writes_its_results() {
        let Some((mut app, ctx)) = headless_app() else { return };
        let dir = std::env::temp_dir().join(format!("sylva-gui-batch-{}", std::process::id()));
        let out = dir.join("results");
        std::fs::create_dir_all(&dir).unwrap();
        let Outcome::Layer { cloud, .. } = ops::synthetic_plot().unwrap() else { panic!("a plot") };
        for name in ["one.ply", "two.ply"] {
            sylva_rs::io::write(&cloud, dir.join(name)).unwrap();
        }
        let plan = batch::Plan { inputs: vec![dir.join("one.ply"), dir.join("missing.ply"), dir.join("two.ply")], steps: vec![Next::Ground, Next::Stems, Next::Segment, Next::Prune, Next::Crowns], crop: Default::default(), out_dir: Some(out.clone()), cloud: true, cloud_format: "ply".into(), trees: true, terrain: true, models: true, keep_layers: false };
        // Saved and read back, the batch is the same and brings its settings.
        app.params.dtm_resolution = 0.75;
        let file = dir.join("batch.json");
        std::fs::write(&file, plan.document(&app.settings_document()).to_string()).unwrap();
        app.params.dtm_resolution = 0.5;
        app.run_batch_file(&file);
        assert_eq!((app.batch_plan.clone(), app.params.dtm_resolution), (plan, 0.75));
        assert!(app.busy());
        settle(&mut app, &ctx);

        let (inputs, done) = app.batch_report.clone().expect("the batch reports what it did");
        assert_eq!(inputs.len(), 3);
        assert!(done[0].is_ok() && done[1].is_err() && done[2].is_ok(), "{done:?}");
        assert!(done[1].as_ref().unwrap_err().contains("missing.ply"));
        for stem in ["one", "two"] {
            for name in [format!("{stem}_processed.ply"), format!("{stem}_trees.csv"), format!("{stem}_dtm.tif")] {
                assert!(out.join(&name).is_file(), "{name} was written");
            }
            // No models were asked for by the steps, so none are written, and that is no failure.
            assert!(!out.join(format!("{stem}_qsm.csv")).exists());
            let written = sylva_rs::io::read(out.join(format!("{stem}_processed.ply"))).unwrap();
            assert!(written.attr("height").is_some() && written.attr("tree_id").is_some() && written.len() == cloud.len());
            let table = std::fs::read_to_string(out.join(format!("{stem}_trees.csv"))).unwrap();
            assert!(table.lines().count() > 8 && table.starts_with("tree_id,"), "{table}");
        }
        assert!(app.viewer.layers.is_empty() && app.batch.is_none() && app.workflow.is_empty(), "every layer was let go");
        assert!(app.log.iter().any(|(error, text)| *error && text.contains("2 of 3 files done, 1 failed")), "{:?}", app.log.last());
        // The steps that ran carry the command that does the same.
        assert!(app.history.iter().any(|s| s.name == "Ground and heights" && s.command.as_deref().is_some_and(|c| c.contains("sylva ground"))));
        std::fs::remove_dir_all(&dir).ok();
    }

    /// The points of each file are cropped, cleaned, thinned and filtered in
    /// turn, one layer standing for the file throughout.
    #[test]
    fn a_batch_crops_cleans_and_filters() {
        let Some((mut app, ctx)) = headless_app() else { return };
        let dir = std::env::temp_dir().join(format!("sylva-gui-batch-clean-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let Outcome::Layer { cloud, .. } = ops::synthetic_plot().unwrap() else { panic!("a plot") };
        for name in ["one.ply", "two.ply"] {
            sylva_rs::io::write(&cloud, dir.join(name)).unwrap();
        }
        app.params.expression = "height > 1".into();
        (app.params.voxel_size, app.params.random_points) = (0.05, 60_000);
        let every = vec![Next::Crop, Next::Outliers, Next::Voxel, Next::Random, Next::Ground, Next::FilterHeights, Next::Stems, Next::Segment];
        let crop = batch::Cut::Circle { centre: None, radius: 12.0, zmin: None, zmax: None };
        let plan = batch::Plan { inputs: vec![dir.join("one.ply"), dir.join("two.ply")], steps: every, crop, cloud_format: "ply".into(), terrain: true, ..Default::default() };
        app.start_batch(plan.clone());
        settle(&mut app, &ctx);
        let (_, done) = app.batch_report.clone().expect("the batch reports what it did");
        assert!(done.iter().all(Result::is_ok), "{done:?}");
        assert!(app.viewer.layers.is_empty() && app.workflow.is_empty(), "every layer was let go");
        let (lo, hi) = cloud.bounds().unwrap();
        for stem in ["one", "two"] {
            let written = sylva_rs::io::read(dir.join(format!("{stem}_processed.ply"))).unwrap();
            assert!(written.len() > 5_000 && written.len() < 60_000, "{}", written.len());
            assert!(written.xyz.iter().all(|p| (p[0] - 0.5 * (lo[0] + hi[0])).hypot(p[1] - 0.5 * (lo[1] + hi[1])) <= 12.01));
            assert!(written.attr_f64("height").unwrap().iter().all(|h| *h > 0.999) && written.attr("tree_id").is_some());
            assert!(dir.join(format!("{stem}_dtm.tif")).is_file(), "the terrain model outlives the filter");
        }
        for name in ["Cropping", "Removing outliers", "Voxel downsample", "Random subsample", "Filtering", "Segmenting trees"] {
            assert_eq!(app.history.iter().filter(|s| s.name == name && s.ok).count(), 2, "{name}");
        }

        // A crop that leaves nothing fails the file, and the batch goes on; what is kept open bears the file's name.
        let nowhere = batch::Cut::Box { min: [-900.0; 3], max: [-800.0; 3], outside: false };
        app.start_batch(batch::Plan { crop: nowhere, steps: vec![Next::Crop], ..plan.clone() });
        settle(&mut app, &ctx);
        let (_, done) = app.batch_report.clone().unwrap();
        assert!(done.len() == 2 && done.iter().all(|d| d.as_ref().is_err_and(|e| e.contains("no points are left"))), "{done:?}");
        app.start_batch(batch::Plan { inputs: vec![dir.join("one.ply")], steps: vec![Next::Voxel], keep_layers: true, ..plan });
        settle(&mut app, &ctx);
        assert_eq!(app.viewer.layers.iter().map(|l| l.name.as_str()).collect::<Vec<_>>(), ["one.ply"]);
        app.show_batch = true;
        app.batch_plan.steps = batch::STEPS.map(|(s, ..)| s).to_vec();
        settle(&mut app, &ctx);
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn scanner_positions_are_shown_and_can_be_stood_at() {
        let Some((mut app, ctx, id)) = segmented_plot() else { return };
        let dir = std::env::temp_dir().join(format!("sylva-gui-scanners-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let file = dir.join("positions.csv");
        std::fs::write(&file, "name,x,y,z\nNorth,15,25,1.6\nSouth,15,5,1.6\n").unwrap();
        app.viewer.sync();
        let lines = |app: &App| app.viewer.layer(id).unwrap().overlay.as_ref().map_or(0, |o| o.len());
        let before = lines(&app);
        app.jobs.push("Reading scanner positions", move || crate::scanners::load(id, &file));
        settle(&mut app, &ctx);
        app.viewer.sync();
        let l = app.viewer.layer(id).unwrap();
        assert_eq!(l.scanner_positions().iter().map(|s| s.name.as_str()).collect::<Vec<_>>(), ["North", "South"]);
        assert!(lines(&app) > before && l.products().iter().any(|(p, _)| *p == Product::Scanners));
        // A click on a position takes it, and it is removed and put back as any product.
        let at = l.scanners[1].at;
        let size = [800.0, 600.0];
        app.viewer.camera.stand_at(app.viewer.local([15.0, 5.0, 40.0]), app.viewer.local(at));
        app.viewer.camera.top();
        app.viewer.camera.target = app.viewer.local(at);
        app.viewer.camera.distance = 10.0;
        let (px, _) = app.viewer.camera.to_screen(app.viewer.local(at), size).unwrap();
        assert_eq!(app.viewer.pick_any(px, size, 8.0), Some(crate::viewer::Target::Product { layer: id, product: Product::Scanners }));
        app.remove_product(id, Product::Scanners);
        assert!(app.viewer.layer(id).unwrap().scanners.is_empty());
        app.stem_history(true);
        assert_eq!(app.viewer.layer(id).unwrap().scanners.len(), 2);
        // Standing at a position, the eye is there and looks level towards the other.
        let (here, there) = (app.viewer.local(at), app.viewer.local([15.0, 25.0, 1.6]));
        app.viewer.camera.stand_at(here, there);
        let eye = app.viewer.camera.eye();
        assert!((0..3).all(|k| (eye[k] - here[k]).abs() < 1e-3), "{eye:?} is not at {here:?}");
        let (px, _) = app.viewer.camera.to_screen(there, size).expect("the other position is before the eye");
        assert!((px[0] - 400.0).abs() < 1.0 && (px[1] - 300.0).abs() < 1.0, "{px:?}");
        // Positions in other coordinates are remarked on.
        let far = vec![crate::scanners::Scanner { name: "1".into(), at: [500_000.0, 6_900_000.0, 1.0] }];
        assert!(app.viewer.apply(Outcome::Scanners { layer: id, scanners: far, note: String::new() }).1.contains("same coordinates"));
        assert!(app.log.iter().all(|(error, _)| !error), "{:?}", app.log);
        std::fs::remove_dir_all(dir).unwrap();
    }

    /// Frames with the pointer and keys doing `events`, one event a frame.
    pub(super) fn act(app: &mut App, ctx: &egui::Context, events: Vec<egui::Event>) {
        for event in events {
            let input = egui::RawInput { screen_rect: Some(Rect::from_min_size(Pos2::ZERO, egui::vec2(1200.0, 800.0))), events: vec![event], ..Default::default() };
            let _ = ctx.run_ui(input, |ui| app.ui(ui));
        }
    }

    pub(super) fn click(at: Pos2) -> Vec<egui::Event> {
        let button = |pressed| egui::Event::PointerButton { pos: at, button: egui::PointerButton::Primary, pressed, modifiers: Default::default() };
        vec![egui::Event::PointerMoved(at), button(true), button(false)]
    }

    /// The points drawn while moving follow the time the frames take.
    #[test]
    fn the_moving_points_follow_the_frame_time() {
        let mut pace = Pace::default();
        assert_eq!(pace.fraction(100_000), 1.0, "a small cloud is drawn whole");
        // Frames at four times the time allowed: fewer points, though never below the floor.
        for _ in 0..40 {
            let drawn = pace.points.min(20_000_000);
            pace.timed(drawn, true, 4.0 * Pace::TARGET);
        }
        assert_eq!(pace.points, Pace::MIN);
        assert!(pace.fraction(20_000_000) < 0.02);
        // Quick frames: more points, up to the whole cloud.
        for _ in 0..60 {
            let drawn = pace.points.min(20_000_000);
            pace.timed(drawn, drawn < 20_000_000, 0.25 * Pace::TARGET);
        }
        assert_eq!(pace.fraction(20_000_000), 1.0);
        // A cloud drawn whole and too slowly is thinned from then on.
        let mut pace = Pace::default();
        pace.timed(1_500_000, false, 2.0 * Pace::TARGET);
        assert!(pace.fraction(1_500_000) < 0.6);
        // One drawn whole in good time changes nothing.
        let before = pace.points;
        pace.timed(500_000, false, 0.1 * Pace::TARGET);
        assert_eq!(pace.points, before);
    }

    /// The crop shapes placed with the pointer: corners clicked into a
    /// polygon, and a face of the box dragged along its axis.
    #[test]
    fn crop_shapes_are_placed_with_the_pointer() {
        let Some((mut app, ctx)) = headless_app() else { return };
        app.jobs.push("Synthetic plot", ops::synthetic_plot);
        settle(&mut app, &ctx);
        let id = app.selected.expect("the plot is selected");
        let n = app.viewer.layer(id).unwrap().cloud.len();
        app.viewer.camera.ortho = true;
        app.viewer.camera.top();
        app.viewer.fit();
        settle(&mut app, &ctx);
        let view = app.view_rect;
        assert!(view.width() > 300.0 && view.height() > 200.0, "{view:?}");
        let at = |fx: f32, fy: f32| Pos2::new(view.left() + fx * view.width(), view.top() + fy * view.height());

        // Three clicks are three corners, and the view is held while they stand.
        app.crop = Some(crop::Tool { shape: crop::Shape::Polygon(None), grab: None, anchor: None });
        let camera = app.viewer.camera.clone();
        for corner in [at(0.35, 0.3), at(0.65, 0.3), at(0.5, 0.7)] {
            act(&mut app, &ctx, click(corner));
        }
        let Some(crop::Tool { shape: crop::Shape::Polygon(Some(drawn)), .. }) = app.crop.clone() else { panic!("a polygon is being drawn: {:?}", app.log.last()) };
        assert_eq!(drawn.points.len(), 3);
        assert!((drawn.points[0][0] - 0.35 * view.width()).abs() < 1.0 && (drawn.points[2][1] - 0.7 * view.height()).abs() < 1.0, "{:?}", drawn.points);
        assert!(app.selected == Some(id), "a click that places a corner selects nothing");
        // A drag does not turn the view under the polygon; Backspace takes a corner back.
        let button = |pos, pressed| egui::Event::PointerButton { pos, button: egui::PointerButton::Primary, pressed, modifiers: Default::default() };
        act(&mut app, &ctx, vec![egui::Event::PointerMoved(at(0.2, 0.2)), button(at(0.2, 0.2), true), egui::Event::PointerMoved(at(0.4, 0.5)), egui::Event::PointerMoved(at(0.5, 0.6)), button(at(0.5, 0.6), false)]);
        assert!(app.viewer.camera == camera, "the view is held");
        let key = |key| egui::Event::Key { key, physical_key: None, pressed: true, repeat: false, modifiers: Default::default() };
        act(&mut app, &ctx, vec![key(egui::Key::Backspace)]);
        assert!(matches!(&app.crop, Some(crop::Tool { shape: crop::Shape::Polygon(Some(d)), .. }) if d.points.len() == 2));
        act(&mut app, &ctx, click(at(0.5, 0.7)));
        // Enter crops to it.
        act(&mut app, &ctx, vec![key(egui::Key::Enter)]);
        settle(&mut app, &ctx);
        assert!(app.crop.is_none());
        let cropped = app.selected_layer().unwrap();
        assert!(cropped.name.contains("polygon") && cropped.cloud.len() > 100 && cropped.cloud.len() < n / 2, "{}: {} of {n}", cropped.name, cropped.cloud.len());

        // A face of the box follows the pointer along its axis, and the view stays.
        app.selected = Some(id);
        let (lo, hi) = app.viewer.layer(id).unwrap().bounds.unwrap();
        let crop::Shape::Box { min, max } = crop::starting_box(lo, hi) else { unreachable!() };
        app.crop = Some(crop::Tool { shape: crop::Shape::Box { min, max }, grab: None, anchor: None });
        settle(&mut app, &ctx);
        let camera = app.viewer.camera.clone();
        let size = [view.width(), view.height()];
        let screen = |app: &App, p: [f64; 3]| app.viewer.camera.to_screen(app.viewer.local(p), size).map(|(px, _)| Pos2::new(view.left() + px[0], view.top() + px[1])).unwrap();
        // The upper x face, seen from above: its handle sits on the east side of the box.
        let (centre, axis, upper) = crop::faces(min, max)[1];
        assert_eq!((axis, upper), (0, true));
        let from = screen(&app, centre);
        let metre = screen(&app, [centre[0] + 1.0, centre[1], centre[2]]).x - from.x;
        assert!(metre > 2.0, "east is to the right in the top view: {metre}");
        let to = Pos2::new(from.x - 3.0 * metre, from.y);
        let steps: Vec<egui::Event> = (1..=6).map(|k| egui::Event::PointerMoved(from + (to - from) * (k as f32 / 6.0))).collect();
        act(&mut app, &ctx, [vec![egui::Event::PointerMoved(from), button(from, true)], steps, vec![button(to, false)]].concat());
        let Some(crop::Tool { shape: crop::Shape::Box { min: now_min, max: now_max }, grab, .. }) = app.crop.clone() else { panic!("the box is still in hand") };
        assert!(grab.is_none(), "the face is let go with the button");
        assert!((now_max[0] - (max[0] - 3.0)).abs() < 0.35, "the face moved 3 m west: {} to {}", max[0], now_max[0]);
        assert_eq!((now_min, now_max[1], now_max[2]), (min, max[1], max[2]), "nothing else moved");
        assert!(app.viewer.camera == camera, "the view did not turn");
        // A drag that starts off the handles turns the view as before.
        act(&mut app, &ctx, vec![egui::Event::PointerMoved(at(0.5, 0.5)), button(at(0.5, 0.5), true), egui::Event::PointerMoved(at(0.6, 0.55)), egui::Event::PointerMoved(at(0.7, 0.6)), button(at(0.7, 0.6), false)]);
        assert!(app.viewer.camera != camera, "the view turns");
        // Escape puts the tool away.
        act(&mut app, &ctx, vec![key(egui::Key::Escape)]);
        assert!(app.crop.is_none());
    }

    /// The crop shapes and the Command buttons, through the interface.
    #[test]
    fn shapes_crop_a_layer_and_tools_give_their_commands() {
        let Some((mut app, ctx)) = headless_app() else { return };
        app.jobs.push("Synthetic plot", ops::synthetic_plot);
        settle(&mut app, &ctx);
        let id = app.selected.expect("the plot is selected");
        let (lo, hi) = app.viewer.layer(id).unwrap().bounds.unwrap();
        let n = app.viewer.layer(id).unwrap().cloud.len();

        // A box over the western half, kept and then cut out.
        let mid = 0.5 * (lo[0] + hi[0]);
        for outside in [false, true] {
            app.selected = Some(id);
            app.crop = Some(crop::Tool { shape: crop::Shape::Box { min: lo, max: [mid, hi[1], hi[2]] }, grab: None, anchor: None });
            app.crop_outside = outside;
            app.apply_crop();
            assert!(app.crop.is_none(), "the tool is put away");
            settle(&mut app, &ctx);
            let cropped = app.selected_layer().unwrap();
            assert!(cropped.id != id && cropped.cloud.len() > n / 4 && cropped.cloud.len() < 3 * n / 4, "{} of {n}", cropped.cloud.len());
            assert!(cropped.cloud.xyz.iter().all(|p| (p[0] <= mid) != outside));
        }

        // A polygon drawn in the top view over the middle of the plot.
        app.selected = Some(id);
        app.viewer.camera.ortho = true;
        app.viewer.camera.top();
        app.viewer.fit();
        let size = [800.0, 600.0];
        let drawn = crop::Drawn { points: vec![[300.0, 200.0], [500.0, 200.0], [500.0, 400.0], [300.0, 400.0]], camera: app.viewer.camera.clone(), size };
        app.crop = Some(crop::Tool { shape: crop::Shape::Polygon(Some(drawn)), grab: None, anchor: None });
        app.crop_outside = false;
        app.apply_crop();
        settle(&mut app, &ctx);
        let inside = app.selected_layer().unwrap();
        assert!(inside.name.contains("polygon") && inside.cloud.len() > 100 && inside.cloud.len() < 3 * n / 4, "{} of {n}", inside.cloud.len());
        let (plo, phi) = inside.bounds.unwrap();
        assert!(plo[0] > lo[0] + 1.0 && phi[0] < hi[0] - 1.0 && plo[1] > lo[1] + 1.0 && phi[1] < hi[1] - 1.0, "the polygon holds the middle only");
        assert!((phi[2] - plo[2]) > 0.5 * (hi[2] - lo[2]), "and everything above and below it");
        // Two corners are not a polygon.
        app.crop = Some(crop::Tool { shape: crop::Shape::Polygon(None), grab: None, anchor: None });
        app.apply_crop();
        assert!(app.crop.is_some() && app.log.last().is_some_and(|(error, text)| *error && text.contains("three corners")));
        app.crop = None;
        app.alert = None;

        // A Command button puts the command in the messages (and on the clipboard).
        app.selected = Some(id);
        app.copy_command = Some(commands::Tool::Trees);
        settle(&mut app, &ctx);
        assert!(app.copy_command.is_none());
        assert!(app.log.iter().any(|(_, text)| text.starts_with("Copied to the clipboard") && text.contains("sylva trees INPUT_norm.laz")), "{:?}", app.log.last());
        app.copy_coreg = true;
        settle(&mut app, &ctx);
        assert!(app.log.last().is_some_and(|(_, text)| text.contains("sylva coreg SCANS")));
    }

    /// The interface run as a window would run it, with no window: the
    /// synthetic plot is read, the workflow runs through, and the view,
    /// the table and the panels are laid out every frame.
    #[test]
    fn the_interface_runs_the_plot_workflow() {
        let Ok(headless) = Renderer::headless() else {
            eprintln!("no graphics adapter: skipped");
            return;
        };
        let (device, queue) = (headless.device().clone(), headless.queue().clone());
        let painter = Arc::new(RwLock::new(egui_wgpu::Renderer::new(&device, wgpu::TextureFormat::Rgba8Unorm, egui_wgpu::RendererOptions::default())));
        let view = crate::ViewOptions::default();
        let mut app = App::new(device, queue, painter, Vec::new(), crate::Start { demo: true, process: true, analyse: true, demo_survey: false, pulses: true }, view);
        let ctx = egui::Context::default();
        let input = || egui::RawInput { screen_rect: Some(Rect::from_min_size(Pos2::ZERO, egui::vec2(1200.0, 800.0))), ..Default::default() };
        let mut frames = 0;
        let mut settled = 0;
        while settled < 3 {
            let _ = ctx.run_ui(input(), |ui| app.ui(ui));
            settled = if app.busy() { 0 } else { settled + 1 };
            frames += 1;
            assert!(frames < 200_000, "the work never finished");
            if app.busy() {
                std::thread::sleep(std::time::Duration::from_millis(2));
            }
        }
        assert!(app.log.iter().all(|(error, _)| !error), "{:?}", app.log);
        // The pulses were opened last, and the steps that ended on the plot since did not take the selection back.
        assert!(app.selected_layer().is_some_and(|l| l.name != "synthetic plot"));
        app.selected = app.viewer.layers.iter().find(|l| l.name == "synthetic plot").map(|l| l.id);
        let layer = app.selected_layer().expect("the plot is there");
        let measured = layer.trees.iter().filter(|t| t.height.is_finite() && t.height > 8.0).count();
        assert!(measured >= 12, "{measured} of {} trees have a height", layer.trees.len());
        assert_eq!(layer.style.source, Source::Attr("wood".into()), "coloured by the last attribute written");
        assert!(layer.gpu.is_some() && app.texture.is_some());
        assert!(app.workflow.is_empty());
        // The analyses that followed the workflow left their results on the layer.
        assert!(layer.qsm.as_ref().is_some_and(|q| q.table.len() >= 10) && !layer.qsm_gpu.is_empty());
        assert!(layer.cloud.attr("wood").is_some() && layer.cloud.attr("stem_residual").is_some());
        assert!(layer.charts.len() >= 3, "{} charts", layer.charts.len());
        assert!(layer.crowns.len() >= 10);
        assert!(layer.leaves.as_ref().is_some_and(|m| m.n_leaves() > 100) && !layer.leaves_gpu.is_empty());
        let pulse_layer = app.viewer.layers.iter().find(|l| l.shots.is_some()).expect("a scan was simulated");
        assert!(pulse_layer.charts.len() >= 3, "gap, density and voxel charts: {}", pulse_layer.charts.len());
        assert_eq!(pulse_layer.pictures.len(), 1);
        assert!(app.viewer.layers.iter().any(|l| l.voxels.is_some()), "the voxels became a layer");

        // The plot against itself as a second epoch: every tab is laid out without a window.
        let id = app.viewer.layers[0].id;
        let l = &app.viewer.layers[0];
        let epoch = crate::epochs::Epoch { name: &l.name, cloud: &l.cloud, trees: &l.trees, qsm: l.qsm.as_deref() };
        let outcome = crate::epochs::compare(id, &epoch, &epoch, &Default::default()).unwrap();
        app.viewer.apply(outcome);
        app.selected = Some(id);
        for tab in ["trees", "models", "charts", "epochs"] {
            app.show_tab(tab);
            app.tab = app.pinned_tab.unwrap();
            let _ = ctx.run_ui(input(), |ui| app.ui(ui));
        }
        app.epoch_models = true;
        let _ = ctx.run_ui(input(), |ui| app.ui(ui));
        app.selected = Some(app.viewer.layers.iter().find(|l| l.shots.is_some()).unwrap().id);
        app.show_tab("images");
        app.tab = Tab::Pictures;
        let _ = ctx.run_ui(input(), |ui| app.ui(ui));
        assert!(app.picture_texture.is_some());

        // A click in the view takes what is drawn there. Seen from the side through the stem of a
        // tree, with the points off, the click lands on its structure model; with the models off
        // too, on its stem; with the points on, on a point, which is nearer the eye than either.
        let tree = app.viewer.layer(id).unwrap().trees[2].clone();
        let size = [800.0f32, 600.0];
        let aim = |app: &mut App, height: f64| {
            let l = app.viewer.layer(id).unwrap();
            let mut p = Viewer::tree_position(l, &tree);
            p[2] += height - 1.3;
            app.viewer.camera.target = app.viewer.local(p);
            // Close to the stem and level with it, so that nothing else lies between.
            app.viewer.camera.distance = 2.0;
            app.viewer.camera.pitch = 0.0;
            app.viewer.camera.ortho = false;
        };
        aim(&mut app, 1.3);
        let centre = [size[0] * 0.5, size[1] * 0.5];
        use crate::viewer::Target;
        let first = app.viewer.pick_any(centre, size, 8.0);
        assert!(matches!(first, Some(Target::Point(_))), "the points are in front, not {first:?}");
        app.viewer.layer_mut(id).unwrap().set_shown(Product::Points, false);
        let on_model = app.viewer.pick_any(centre, size, 8.0);
        assert_eq!(on_model, Some(Target::Tree { layer: id, tree_id: tree.tree_id, product: Product::Models }));
        app.click_target(on_model);
        assert!(app.tab == Tab::Models && app.product == Some((id, Product::Models)) && app.pick.is_none());
        assert_eq!(app.viewer.layer(id).unwrap().selected_tree, Some(tree.tree_id));
        // The model of the tree chosen is drawn marked, and only it is made again.
        app.viewer.sync();
        assert_eq!(app.viewer.layer(id).unwrap().qsm_marked, Some(tree.tree_id));
        app.viewer.layer_mut(id).unwrap().set_shown(Product::Models, false);
        app.viewer.layer_mut(id).unwrap().set_shown(Product::Leaves, false);
        let on_stem = app.viewer.pick_any(centre, size, 8.0);
        assert_eq!(on_stem, Some(Target::Tree { layer: id, tree_id: tree.tree_id, product: Product::Stems }));
        app.click_target(on_stem);
        assert!(app.tab == Tab::Trees && app.product == Some((id, Product::Stems)));
        // With the stems hidden as well nothing of this layer is left to click on (another
        // layer's points may lie behind), and a click on nothing clears the point.
        app.viewer.layer_mut(id).unwrap().set_shown(Product::Stems, false);
        let behind = app.viewer.pick_any(centre, size, 8.0);
        assert!(match &behind {
            None => true,
            Some(Target::Point(p)) => p.layer != id,
            Some(Target::Tree { layer, .. } | Target::Product { layer, .. } | Target::Link { layer, .. }) => *layer != id,
        }, "{behind:?}");
        app.pick = Some(crate::viewer::Pick { layer: id, index: 0, point: [0.0; 3] });
        app.click_target(None);
        assert!(app.pick.is_none());
        // Leaves are taken in the crown, and a point selects its own tree as before.
        for product in [Product::Stems, Product::Leaves] {
            app.viewer.layer_mut(id).unwrap().set_shown(product, true);
        }
        aim(&mut app, 0.8 * tree.height);
        app.viewer.camera.distance = 3.0;
        let leaf = (0..40).flat_map(|i| (0..30).map(move |j| [i as f32 * 20.0, j as f32 * 20.0])).find_map(|at| app.viewer.pick_any(at, size, 8.0).filter(|t| matches!(t, Target::Product { product: Product::Leaves, .. })));
        assert!(leaf.is_some(), "no leaf under any of the pixels tried");
        app.click_target(leaf);
        assert_eq!(app.product, Some((id, Product::Leaves)));
        for product in [Product::Points, Product::Models] {
            app.viewer.layer_mut(id).unwrap().set_shown(product, true);
        }
        aim(&mut app, 1.3);
        let on_point = app.viewer.pick_any(centre, size, 8.0);
        app.click_target(on_point);
        assert!(app.pick.is_some() && app.product == Some((id, Product::Points)));
        assert_eq!(app.viewer.layer(id).unwrap().selected_tree, Some(tree.tree_id), "a point of the stem selects its tree");
        app.viewer.fit();
        let _ = ctx.run_ui(input(), |ui| app.ui(ui));

        // Before the trees are segmented a stem is taken by a point on it: the same cloud with
        // its stems and no tree labels. The click selects the stem, and Delete removes it.
        {
            let (mut bare, trees) = {
                let l = app.viewer.layer(id).unwrap();
                ((*l.cloud).clone(), l.trees.clone())
            };
            bare.attrs.remove("tree_id");
            let unsegmented = app.viewer.add_layer("unsegmented".into(), None, bare);
            app.viewer.layer_mut(unsegmented).unwrap().trees = trees;
            app.viewer.layer_mut(id).unwrap().visible = false;
            aim(&mut app, 1.3);
            let hit = app.viewer.pick_any(centre, size, 8.0);
            assert!(matches!(&hit, Some(Target::Point(p)) if p.layer == unsegmented), "{hit:?}");
            app.click_target(hit);
            assert_eq!(app.viewer.layer(unsegmented).unwrap().selected_tree, Some(tree.tree_id), "the stem under the point is selected");
            assert!(app.product == Some((unsegmented, Product::Stems)) && app.tab == Tab::Trees && app.pick.is_some());
            let n = app.viewer.layer(unsegmented).unwrap().trees.len();
            app.delete_selected();
            assert_eq!(app.viewer.layer(unsegmented).unwrap().trees.len(), n - 1);
            app.selected = Some(unsegmented);
            app.stem_history(true);
            assert_eq!(app.viewer.layer(unsegmented).unwrap().trees.len(), n);
            // A point away from every stem selects none.
            let l = app.viewer.layer(unsegmented).unwrap();
            assert_eq!(l.stem_at_point([tree.x + 0.5 * tree.dbh + 0.5, tree.y, 1.3]), None);
            assert_eq!(l.stem_at_point([tree.x + 0.5 * tree.dbh + 0.05, tree.y, 1.3]), Some(tree.tree_id));
            app.remove_layer(unsegmented);
            app.viewer.layer_mut(id).unwrap().visible = true;
            app.selected = Some(id);
            app.pick = None;
        }

        // The Delete key takes what is selected. With the models chosen and a tree selected, the
        // model of that tree alone; with the trees chosen, the tree; both come back with Ctrl+Z.
        // A whole product goes only after a question, and the points not at all.
        let n_models = app.viewer.layer(id).unwrap().qsm.as_ref().unwrap().table.len();
        let n = app.viewer.layer(id).unwrap().trees.len();
        app.viewer.layer_mut(id).unwrap().selected_tree = Some(tree.tree_id);
        app.product = Some((id, Product::Models));
        app.delete_selected();
        let l = app.viewer.layer(id).unwrap();
        assert_eq!((l.qsm.as_ref().unwrap().table.len(), l.trees.len()), (n_models - 1, n), "the model goes, the tree stays");
        app.selected = Some(id);
        app.stem_history(true);
        assert_eq!(app.viewer.layer(id).unwrap().qsm.as_ref().unwrap().table.len(), n_models);
        app.stem_history(false);
        app.stem_history(true);
        app.product = Some((id, Product::Stems));
        app.delete_selected();
        assert_eq!(app.viewer.layer(id).unwrap().trees.len(), n - 1);
        app.stem_history(true);
        assert_eq!((app.viewer.layer(id).unwrap().trees.len(), app.viewer.layer(id).unwrap().qsm.as_ref().unwrap().table.len()), (n, n_models));
        app.product = Some((id, Product::Points));
        app.delete_selected();
        assert!(app.confirm.is_none() && app.viewer.layer(id).unwrap().trees.len() == n);
        // A whole product goes at the key too, and comes back: a chart to its place, and all
        // the trees, where none is selected, with their crowns.
        let titles = |app: &App| app.viewer.layer(id).unwrap().charts.iter().map(|c| c.title.clone()).collect::<Vec<_>>();
        let charts = titles(&app);
        app.product = Some((id, Product::Chart(1)));
        app.delete_selected();
        assert_eq!(titles(&app).len(), charts.len() - 1);
        app.stem_history(true);
        assert_eq!(titles(&app), charts, "the chart is back where it was");
        let crowns = app.viewer.layer(id).unwrap().crowns.len();
        app.viewer.layer_mut(id).unwrap().selected_tree = None;
        app.product = Some((id, Product::Stems));
        app.delete_selected();
        assert!(app.viewer.layer(id).unwrap().trees.is_empty() && app.viewer.layer(id).unwrap().crowns.is_empty(), "all the trees are a product");
        app.stem_history(true);
        assert_eq!((app.viewer.layer(id).unwrap().trees.len(), app.viewer.layer(id).unwrap().crowns.len()), (n, crowns));
        app.stem_history(false);
        assert!(app.viewer.layer(id).unwrap().trees.is_empty());
        app.stem_history(true);
        // The models and the leaves are drawn again once they are back.
        for product in [Product::Models, Product::Leaves, Product::Terrain] {
            app.remove_product(id, product);
        }
        let l = app.viewer.layer(id).unwrap();
        assert!(l.qsm.is_none() && l.leaves.is_none() && l.dtm.is_none() && l.qsm_gpu.is_empty() && l.leaves_gpu.is_empty());
        for _ in 0..3 {
            app.stem_history(true);
        }
        app.viewer.sync();
        let l = app.viewer.layer(id).unwrap();
        assert!(l.qsm.as_ref().is_some_and(|q| q.table.len() == n_models) && l.leaves.is_some() && l.dtm.is_some() && !l.qsm_gpu.is_empty() && !l.leaves_gpu.is_empty());
        // A product made anew is not overwritten by one removed before it.
        let terrain = app.viewer.layer(id).unwrap().dtm.clone();
        app.remove_product(id, Product::Terrain);
        let dtm = sylva_rs::Raster::filled(2, 2, 0.0, 0.0, 1.0, 0.0);
        app.viewer.apply(Outcome::Update { layer: id, attrs: Vec::new(), colour_by: None, trees: None, dtm: Some(dtm), note: String::new() });
        app.stem_history(true);
        assert_eq!(app.viewer.layer(id).unwrap().dtm.as_ref().unwrap().nrows, 2, "the new terrain model stays");
        app.viewer.layer_mut(id).unwrap().dtm = terrain;

        // Stems by hand. One is deleted, with its points let go and its model; picking a point
        // on its surface and adding a stem there finds it again, to within a centimetre or two.
        let gone = app.viewer.layer(id).unwrap().trees[0].clone();
        let n_trees = app.viewer.layer(id).unwrap().trees.len();
        let labelled = |app: &App, t: i64| app.viewer.layer(id).unwrap().cloud.attr_f64("tree_id").unwrap().iter().filter(|l| **l as i64 == t).count();
        let (had_points, had_models) = (labelled(&app, gone.tree_id), app.viewer.layer(id).unwrap().qsm.as_ref().unwrap().table.len());
        assert!(had_points > 1000);
        app.delete_tree(id, gone.tree_id);
        let l = app.viewer.layer(id).unwrap();
        assert!(l.trees.len() == n_trees - 1 && l.trees.iter().all(|t| t.tree_id != gone.tree_id) && l.unsaved);
        assert_eq!(labelled(&app, gone.tree_id), 0);
        assert_eq!(l.qsm.as_ref().unwrap().table.len(), had_models - 1);
        // The deletion is undone and done again: the tree, its points and its model come and go whole.
        app.selected = Some(id);
        app.stem_history(true);
        let l = app.viewer.layer(id).unwrap();
        assert_eq!((l.trees.len(), l.trees[0].tree_id, labelled(&app, gone.tree_id), l.qsm.as_ref().unwrap().table.len()), (n_trees, gone.tree_id, had_points, had_models));
        assert!(l.qsm.as_ref().unwrap().table.windows(2).all(|w| w[0].tree_id < w[1].tree_id), "the models stay in order");
        assert_eq!(l.stem_edits(), (false, true));
        app.stem_history(false);
        let l = app.viewer.layer(id).unwrap();
        assert_eq!((l.trees.len(), labelled(&app, gone.tree_id), l.qsm.as_ref().unwrap().table.len()), (n_trees - 1, 0, had_models - 1));
        assert_eq!(l.stem_edits(), (true, false));
        let on_surface = {
            let h = l.cloud.attr_f64("height").unwrap();
            let i = (0..l.cloud.len()).find(|&i| (h[i] - 1.3).abs() < 0.1 && ((l.cloud.xyz[i][0] - gone.x).hypot(l.cloud.xyz[i][1] - gone.y) - 0.5 * gone.dbh).abs() < 0.03).expect("a point on the stem");
            l.cloud.xyz[i]
        };
        app.add_stem(id, on_surface);
        let l = app.viewer.layer(id).unwrap();
        let added = l.trees.last().unwrap();
        assert_eq!(l.trees.len(), n_trees);
        assert!(added.tree_id > gone.tree_id && l.selected_tree == Some(added.tree_id), "a new number, and selected");
        assert!((added.x - gone.x).hypot(added.y - gone.y) < 0.03 && (added.dbh - gone.dbh).abs() < 0.03, "added {added:?}, was {gone:?}");
        // Adding is undone and redone too, and both edits unwind in turn to where the plot began.
        let added = added.clone();
        app.stem_history(true);
        assert!(app.viewer.layer(id).unwrap().trees.iter().all(|t| t.tree_id != added.tree_id));
        app.stem_history(false);
        assert_eq!(app.viewer.layer(id).unwrap().trees.last().unwrap().tree_id, added.tree_id);
        app.stem_history(true);
        app.stem_history(true);
        let l = app.viewer.layer(id).unwrap();
        assert_eq!((l.trees.len(), l.trees[0].tree_id, labelled(&app, gone.tree_id), l.stem_edits()), (n_trees, gone.tree_id, had_points, (false, true)));
        app.stem_history(true);
        assert_eq!(app.viewer.layer(id).unwrap().trees.len(), n_trees, "nothing is left to undo");
        // A new edit drops what could be redone; finding the trees anew drops the list.
        app.delete_tree(id, gone.tree_id);
        assert_eq!(app.viewer.layer(id).unwrap().stem_edits(), (true, false));
        app.add_stem(id, on_surface);
        let l = app.viewer.layer(id).unwrap();
        let (trees, qsm, leaves, crowns, epochs) = (l.trees.clone(), l.qsm.clone(), l.leaves.clone(), l.crowns.clone(), l.epochs.clone());
        let (_, said) = app.viewer.apply(Outcome::Update { layer: id, attrs: Vec::new(), colour_by: None, trees: Some(trees), dtm: None, note: String::new() });
        let l = app.viewer.layer_mut(id).unwrap();
        assert_eq!(l.stem_edits(), (false, false));
        // What was computed for the old trees goes with them; the checks below take it up again.
        assert!(l.qsm.is_none() && l.leaves.is_none() && l.crowns.is_empty() && l.epochs.is_none(), "{said}");
        assert!(["structure models", "leaves", "crown metrics", "tree change"].iter().all(|w| said.contains(w)), "{said}");
        (l.qsm, l.leaves, l.crowns, l.epochs, l.qsm_stale, l.leaves_stale) = (qsm, leaves, crowns, epochs, true, true);
        // These are the very trees the points are labelled with.
        assert!(std::mem::take(&mut l.labels_outdated));
        // Where there is no stem, none is added.
        let (lo, hi) = app.viewer.layer(id).unwrap().bounds.unwrap();
        app.add_stem(id, [lo[0] - 50.0, lo[1] - 50.0, hi[2]]);
        assert_eq!(app.viewer.layer(id).unwrap().trees.len(), n_trees);
        assert!(app.alert.take().is_some_and(|a| a.contains("no stem")));
        app.log.retain(|(error, _)| !error);
        let _ = ctx.run_ui(input(), |ui| app.ui(ui));

        // What a layer holds is listed under it: chosen there, hidden and removed.
        let kinds = |app: &App| app.viewer.layer(id).unwrap().products().into_iter().map(|(p, _)| p).collect::<Vec<_>>();
        let had = kinds(&app);
        for product in [Product::Points, Product::Terrain, Product::Stems, Product::Models, Product::Leaves, Product::Change, Product::Chart(0)] {
            assert!(had.contains(&product), "{product:?} is not listed: {had:?}");
        }
        let n_charts = app.viewer.layer(id).unwrap().charts.len();
        app.choose_product(id, Product::Chart(n_charts - 1));
        assert!(app.selected == Some(id) && app.tab == Tab::Charts && app.chart == n_charts - 1);
        app.choose_product(id, Product::Models);
        assert!(app.tab == Tab::Models);
        // The terrain is drawn only once switched on; the models stop being drawn when switched off.
        let lines = |app: &mut App| {
            app.viewer.sync();
            app.viewer.layer(id).unwrap().overlay.as_ref().map_or(0, |o| o.len())
        };
        let before = lines(&mut app);
        app.viewer.layer_mut(id).unwrap().set_shown(Product::Terrain, true);
        let with_terrain = lines(&mut app);
        assert!(with_terrain > before, "{with_terrain} lines with the terrain, {before} without");
        app.viewer.layer_mut(id).unwrap().set_shown(Product::Stems, false);
        assert!(lines(&mut app) < with_terrain);
        app.viewer.layer_mut(id).unwrap().set_shown(Product::Stems, true);
        app.viewer.layer_mut(id).unwrap().set_shown(Product::Terrain, false);
        let _ = ctx.run_ui(input(), |ui| app.ui(ui));
        // A chart and the tree change go at once.
        app.remove_product(id, Product::Chart(0));
        assert_eq!(app.viewer.layer(id).unwrap().charts.len(), n_charts - 1);
        app.remove_product(id, Product::Change);
        assert!(app.viewer.layer(id).unwrap().epochs.is_none() && !kinds(&app).contains(&Product::Change));
        assert!(app.viewer.layer_mut(id).unwrap().remove_product(Product::Points).is_none(), "the points are the layer");

        // The settings as a parameter set: written out, changed, and taken up again.
        app.params.segment.max_reach = 7.5;
        app.params.voxels.params.lad = sylva_rs::voxel::Lad::Planophile;
        let document = app.settings_document();
        app.reset_tools();
        assert_eq!(app.params.segment.max_reach, 0.0);
        app.take_settings(&serde_json::from_str(&serde_json::to_string_pretty(&document).unwrap()).unwrap()).unwrap();
        assert!(app.params.segment.max_reach == 7.5 && app.params.voxels.params.lad == sylva_rs::voxel::Lad::Planophile);
        assert!(app.take_settings(&serde_json::json!({ "something": "else" })).is_err());
        app.reset_tools();

        // The steps that ran were noted, the first with the settings of every tool, and a
        // later one with them again only where they had changed.
        let steps: Vec<&str> = app.history.iter().map(|s| s.name.as_str()).collect();
        for step in ["Ground and heights", "Detecting stems", "Segmenting trees", "Pruning trees", "Building structure models"] {
            assert!(steps.contains(&step), "{step} is not in the history: {steps:?}");
        }
        assert!(app.history[0].settings.is_some() && app.history.iter().all(|s| s.ok && s.seconds >= 0.0));
        assert!(app.history.iter().filter(|s| s.settings.is_some()).count() < app.history.len(), "unchanged settings are not repeated");

        // A debug bundle of the session, with the points: every file it promises is there.
        let dir = std::env::temp_dir().join(format!("sylva_gui_bundle_{}", std::process::id()));
        app.bundle_points = true;
        let Ok(Outcome::Note(note)) = crate::bundle::export(&app.bundle(), &dir) else { panic!("no bundle") };
        assert!(note.contains("debug bundle") && !note.contains("could not"), "{note}");
        for file in ["README.txt", "environment.json", "settings.json", "history.json", "messages.txt", "layers.json"] {
            assert!(dir.join(file).is_file(), "{file} is missing");
        }
        assert!(!dir.join("problems.txt").exists());
        let layers: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(dir.join("layers.json")).unwrap()).unwrap();
        let layers = layers.as_array().unwrap();
        assert_eq!(layers.len(), app.viewer.layers.len());
        let plot = &layers[0];
        let folder = dir.join(plot["folder"].as_str().unwrap());
        for file in ["points.laz", "trees.csv", "terrain.tif", "models.csv", "leaves.obj"] {
            assert!(folder.join(file).is_file(), "{file} is missing from the plot's folder");
        }
        assert!(folder.join("cylinders").is_dir() && std::fs::read_dir(folder.join("charts")).unwrap().count() >= 2);
        assert_eq!(plot["points"].as_u64().unwrap() as usize, app.viewer.layers[0].cloud.len());
        assert!(plot["attributes"].as_array().unwrap().iter().any(|a| a["name"] == "tree_id" && a["type"] == "int32"));
        assert!(layers.iter().any(|l| l["written"].as_array().unwrap().iter().any(|w| w == "pulses.parquet")), "the pulses of the scan are in it");
        assert!(layers.iter().any(|l| l["written"].as_array().unwrap().iter().any(|w| w == "images")));
        let history: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(dir.join("history.json")).unwrap()).unwrap();
        assert_eq!(history.as_array().unwrap().len(), app.history.len());
        assert!(history[0]["settings"]["tools"]["stems"]["min_slices"] == 5 && history[0]["outcome"] == "done");
        // The settings of the bundle are a parameter set like any other.
        let stored: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(dir.join("settings.json")).unwrap()).unwrap();
        app.take_settings(&stored).unwrap();
        // Without the points the bundle names the sources and is small.
        std::fs::remove_dir_all(&dir).unwrap();
        app.bundle_points = false;
        crate::bundle::export(&app.bundle(), &dir).unwrap();
        assert!(!folder.join("points.laz").exists() && folder.join("trees.csv").is_file());
        std::fs::remove_dir_all(&dir).unwrap();
        app.show_bundle = true;
        let _ = ctx.run_ui(input(), |ui| app.ui(ui));
        app.show_bundle = false;

        // Editing the segmentation by hand. The review opens on a tree with
        // its neighbours; a lasso over the whole view restricted to that tree
        // takes every point of it, and split off they make a new tree. The
        // results that rested on the old labels are cleared at the end.
        app.start_editing(id);
        let _ = ctx.run_ui(input(), |ui| app.ui(ui));
        let whole = [[-10.0, -10.0], [5000.0, -10.0], [5000.0, 5000.0], [-10.0, 5000.0]];
        let first = app.viewer.layer(id).unwrap().review.as_ref().unwrap().current;
        assert!(first > 0);
        let count = |app: &App, tree: i32| app.viewer.layer(id).unwrap().labels().unwrap().iter().filter(|l| **l == tree).count();
        let before = count(&app, first);
        assert!(before > 1000);
        app.select_lasso(&whole, [800.0, 600.0], false, true);
        assert_eq!(app.viewer.layer(id).unwrap().selection.len(), before);
        let new_tree = 1 + app.viewer.layer(id).unwrap().trees.iter().map(|t| t.tree_id as i32).max().unwrap();
        app.split_selection();
        let l = app.viewer.layer(id).unwrap();
        assert!(l.selection.is_empty() && count(&app, first) == 0 && count(&app, new_tree) == before);
        let review = l.review.as_ref().unwrap();
        assert!(review.current > 0 && review.current != first, "the review moved on from the tree that lost its points");
        app.undo_edit();
        assert_eq!(count(&app, first), before);
        app.redo_edit();
        let _ = ctx.run_ui(input(), |ui| app.ui(ui));

        // The new tree is reviewed: a lasso takes only what is on display,
        // a neighbour gets the selection with its number key, and whole
        // trees are dismissed as noise or marked done.
        app.go_to_tree(new_tree);
        let review = app.viewer.layer(id).unwrap().review.as_ref().unwrap();
        let shown = review.shown.iter().filter(|s| **s).count();
        assert!(shown >= before && shown < app.viewer.layer(id).unwrap().cloud.len(), "a tree is shown with its neighbours, not the whole plot");
        if let Some(&(neighbour, _)) = review.neighbours.first() {
            let had = count(&app, neighbour);
            app.select_lasso(&whole, [800.0, 600.0], false, true);
            app.move_selection(0);
            assert_eq!(count(&app, neighbour), had + before);
            app.undo_edit();
            app.go_to_tree(new_tree);
        }
        app.invert_selection();
        assert_eq!(app.viewer.layer(id).unwrap().selection.len(), shown, "with nothing selected, everything shown");
        app.clear_selection();
        app.toggle_others(false);
        app.select_lasso(&whole, [800.0, 600.0], false, false);
        let l = app.viewer.layer(id).unwrap();
        assert!(l.selection.iter().all(|&i| l.labels().unwrap()[i as usize] <= 0 || l.labels().unwrap()[i as usize] == new_tree), "hidden trees are out of reach");
        app.clear_selection();
        app.toggle_others(false);
        app.mark_done();
        let review = app.viewer.layer(id).unwrap().review.as_ref().unwrap();
        assert!(review.done.contains(&new_tree) && review.current != new_tree);
        let dismissed = review.current;
        app.noise_selection();
        assert_eq!(count(&app, dismissed), 0);
        assert!(count(&app, crate::segedit::NOISE) > 0);
        let _ = ctx.run_ui(input(), |ui| app.ui(ui));
        app.finish_editing();
        let l = app.viewer.layer(id).unwrap();
        assert!(l.trees.iter().all(|t| t.tree_id != first as i64 && t.tree_id != dismissed as i64) && l.trees.iter().any(|t| t.tree_id == new_tree as i64 && t.n_points == before));
        assert!(l.qsm.is_none() && l.leaves.is_none() && l.crowns.is_empty() && l.epochs.is_none(), "results of the old labels are gone");
        assert!(l.review.is_none() && l.reviewed.contains(&new_tree), "the trees done are remembered");

        // The layer holds results that are in no file: removing it asks
        // first, and saving it clears the mark.
        assert!(app.unsaved_layers().contains(&"synthetic plot".to_string()));
        app.ask_remove_layer(id);
        assert_eq!(app.confirm, Some(ux::Confirm::RemoveLayer(id)));
        let _ = ctx.run_ui(input(), |ui| app.ui(ui));
        assert!(app.viewer.layer(id).is_some(), "nothing is removed until the question is answered");
        app.confirm = None;
        let path = std::env::temp_dir().join(format!("sylva_gui_saved_{}.laz", std::process::id()));
        let cloud = app.viewer.layer(id).unwrap().cloud.clone();
        app.viewer.apply(ops::save(id, &cloud, &path).unwrap());
        std::fs::remove_file(&path).unwrap();
        // The points are in the file now, the tree table and the rest are not.
        let l = app.viewer.layer(id).unwrap();
        assert!(!l.unsaved && l.holds_unsaved() && l.path.as_deref() == Some(path.as_path()));
        assert!(l.unsaved_work().iter().any(|w| w.contains("tree table")) && !l.unsaved_work().iter().any(|w| w.contains("attributes")));
        app.ask_remove_layer(id);
        assert_eq!(app.confirm.take(), Some(ux::Confirm::RemoveLayer(id)));
        // A project holds all of it.
        let l = app.viewer.layer_mut(id).unwrap();
        l.begin_save();
        l.end_save();
        assert!(!app.unsaved_layers().contains(&"synthetic plot".to_string()));
        app.ask_remove_layer(id);
        assert!(app.viewer.layer(id).is_none() && app.confirm.is_none(), "a saved layer goes without a question");
        // What the next run takes up: the display settings and the files opened.
        app.viewer.settings.point_size = 5.0;
        app.viewer.camera.ortho = true;
        app.recent = vec![PathBuf::from("/data/plot.laz")];
        // The settings of the tools are remembered with them, and can all be put back.
        app.params.stems.min_slices = 8;
        app.params.survey.config.icp.voxel_sizes = vec![0.2];
        app.rxp.options.shot_stride = 4;
        let remembered = crate::saved::Saved::from_json(&app.saved().to_json());
        app.reset_tools();
        assert_eq!((app.params.stems.min_slices, app.rxp.options.shot_stride), (5, 1));
        app.restore(&remembered);
        assert_eq!((app.params.stems.min_slices, app.params.survey.config.icp.voxel_sizes.clone(), app.rxp.options.shot_stride), (8, vec![0.2], 4));
        app.reset_tools();
        app.viewer.settings.point_size = 2.0;
        app.viewer.camera.ortho = false;
        app.recent.clear();
        app.restore(&remembered);
        assert!(app.viewer.settings.point_size == 5.0 && app.viewer.camera.ortho && app.recent.len() == 1);
        // With nothing open the welcome lists them; the menus and windows are laid out too.
        let last = app.viewer.layers.iter().map(|l| l.id).collect::<Vec<_>>();
        for id in last {
            app.remove_layer(id);
        }
        app.show_controls = true;
        let _ = ctx.run_ui(input(), |ui| app.ui(ui));
        // A failed step is held over the view until dismissed.
        app.note(true, "it broke".into());
        assert_eq!(app.alert.as_deref(), Some("it broke"));
        let _ = ctx.run_ui(input(), |ui| app.ui(ui));
        app.alert = None;
        app.log.pop();
        assert!(app.editing.is_none());
        assert!(app.log.iter().all(|(error, _)| !error), "{:?}", app.log);
    }

    /// The synthetic plot with its trees detected and segmented.
    fn segmented_plot() -> Option<(App, egui::Context, u64)> {
        let (mut app, ctx) = headless_app()?;
        app.jobs.push("Synthetic plot", ops::synthetic_plot);
        settle(&mut app, &ctx);
        let id = app.selected.expect("the plot is selected");
        app.run_steps(id, vec![Next::Ground, Next::Stems, Next::Segment]);
        settle(&mut app, &ctx);
        Some((app, ctx, id))
    }

    #[test]
    fn finding_the_trees_anew_clears_what_was_computed_for_the_old_ones() {
        let Some((mut app, ctx, id)) = segmented_plot() else { return };
        for (again, clears) in [(Next::Stems, true), (Next::Segment, true), (Next::Ground, false)] {
            app.run_steps(id, vec![Next::Segment, Next::Crowns]);
            settle(&mut app, &ctx);
            let l = app.viewer.layer_mut(id).unwrap();
            assert!(!l.crowns.is_empty());
            l.reviewed.insert(l.trees[0].tree_id as i32);
            app.run_steps(id, vec![again]);
            settle(&mut app, &ctx);
            let l = app.viewer.layer(id).unwrap();
            assert_eq!((l.crowns.is_empty(), l.reviewed.is_empty()), (clears, clears), "after {again:?}");
            let said = &app.log.last().unwrap().1;
            assert_eq!(said.contains("Cleared") && said.contains("crown metrics") && said.contains("review marks"), clears, "{said}");
            // Stems found anew leave the labels of the points as they were, and say so.
            assert_eq!(said.contains("still name the trees before"), again == Next::Stems, "{said}");
        }
        assert!(app.log.iter().all(|(error, _)| !error), "{:?}", app.log);
    }

    #[test]
    fn products_are_unsaved_work_until_a_file_holds_them() {
        let Some((mut app, ctx, id)) = segmented_plot() else { return };
        let saved = |app: &mut App| {
            let l = app.viewer.layer_mut(id).unwrap();
            l.unsaved = false;
            l.begin_save();
            l.end_save();
            assert!(!l.holds_unsaved(), "{:?}", l.unsaved_work());
        };
        // Crown metrics touch no attribute of the points, and are work all the same.
        saved(&mut app);
        app.run_steps(id, vec![Next::Crowns]);
        settle(&mut app, &ctx);
        let l = app.viewer.layer(id).unwrap();
        assert!(!l.unsaved && l.unsaved_work() == ["the tree table (Export CSV)"], "{:?}", l.unsaved_work());
        app.ask_remove_layer(id);
        assert_eq!(app.confirm.take(), Some(ux::Confirm::RemoveLayer(id)));

        // Saving the points does not save them; a file of them does, unless they changed while it was written.
        let dir = std::env::temp_dir().join(format!("sylva_gui_marks_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let (cloud, trees, crowns, mark) = {
            let l = app.viewer.layer(id).unwrap();
            (l.cloud.clone(), l.trees.clone(), l.crowns.clone(), l.marked(Product::Stems))
        };
        app.viewer.apply(ops::save(id, &cloud, &dir.join("plot.laz")).unwrap());
        assert!(app.viewer.layer(id).unwrap().holds_unsaved());
        let export = || ops::exported(ops::export_trees(&trees, &crowns, &dir.join("trees.csv")), id, Product::Stems, mark).unwrap();
        let first = trees[0].tree_id;
        app.delete_tree(id, first);
        app.viewer.apply(export());
        assert!(app.viewer.layer(id).unwrap().unsaved_work().iter().any(|w| w.contains("tree table")), "the table written still had the tree");
        saved(&mut app);
        app.viewer.layer_mut(id).unwrap().mark(Product::Stems);
        let mark = app.viewer.layer(id).unwrap().marked(Product::Stems);
        app.viewer.apply(ops::exported(ops::export_trees(&trees, &crowns, &dir.join("trees.csv")), id, Product::Stems, mark).unwrap());
        assert!(!app.viewer.layer(id).unwrap().holds_unsaved());

        // The points changed while they were being written: the file is behind them.
        let written = ops::save(id, &cloud, &dir.join("plot.laz")).unwrap();
        app.viewer.layer_mut(id).unwrap().labels_mut()[0] = 0;
        app.viewer.layer_mut(id).unwrap().unsaved = true;
        app.viewer.apply(written);
        assert!(app.viewer.layer(id).unwrap().unsaved);

        // A product removed while a project is saved is not in it, and is unsaved once it is put back.
        saved(&mut app);
        app.viewer.layer_mut(id).unwrap().mark(Product::Terrain);
        app.viewer.layer_mut(id).unwrap().remove_product(Product::Terrain).expect("the plot has a terrain model");
        saved(&mut app);
        app.viewer.layer_mut(id).unwrap().undo_stem();
        assert!(app.viewer.layer(id).unwrap().holds_unsaved());
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn steps_that_replace_work_by_hand_ask_first() {
        let Some((mut app, ctx, id)) = segmented_plot() else { return };
        // Nothing by hand: no question.
        app.request_steps(id, vec![Next::Stems, Next::Segment]);
        assert!(app.confirm.is_none() && app.busy());
        settle(&mut app, &ctx);
        let n = app.viewer.layer(id).unwrap().trees.len();
        let first = app.viewer.layer(id).unwrap().trees[0].tree_id;
        app.delete_tree(id, first);
        // Steps that leave the trees alone run as they did.
        app.request_steps(id, vec![Next::Crowns]);
        assert!(app.confirm.is_none());
        settle(&mut app, &ctx);
        app.request_steps(id, vec![Next::Ground, Next::Stems, Next::Segment, Next::Prune]);
        assert!(!app.busy(), "nothing runs until the question is answered");
        let _ = ctx.run_ui(egui::RawInput::default(), |ui| app.ui(ui));
        assert_eq!(app.viewer.layer(id).unwrap().trees.len(), n - 1);
        let Some(ux::Confirm::ReplaceTrees { layer, steps, lost }) = app.confirm.take() else { panic!("no question was asked") };
        assert!(lost.iter().any(|l| l.contains("stems added and deleted by hand")), "{lost:?}");
        // The question is still asked after the edits can no longer be undone singly, and of a project opened again.
        app.viewer.layer_mut(id).unwrap().forget_stem_edits();
        let state = crate::project::LayerState::of(app.viewer.layer(id).unwrap());
        assert!(state.stems_by_hand && !state.labels_by_hand);
        app.request_steps(id, vec![Next::Stems]);
        assert!(app.confirm.take().is_some());
        // Answered with yes, the steps run, and there is nothing by hand left to ask about.
        app.run_steps(layer, steps[..2].to_vec());
        settle(&mut app, &ctx);
        let l = app.viewer.layer(id).unwrap();
        assert!(l.trees.len() == n && !l.stems_made_by_hand());

        // Labels corrected in the editor are asked about before they are made anew.
        app.run_steps(id, vec![Next::Segment]);
        settle(&mut app, &ctx);
        app.start_editing(id);
        app.noise_selection();
        app.finish_editing();
        assert!(app.viewer.layer(id).unwrap().labels_by_hand);
        app.request_steps(id, vec![Next::Segment]);
        assert!(matches!(app.confirm.take(), Some(ux::Confirm::ReplaceTrees { lost, .. }) if lost.iter().any(|l| l.contains("labels corrected by hand"))));
        app.run_steps(id, vec![Next::Segment]);
        settle(&mut app, &ctx);
        assert!(!app.viewer.layer(id).unwrap().labels_by_hand);
        assert!(app.log.iter().all(|(error, _)| !error), "{:?}", app.log);
    }

    #[test]
    fn steps_by_tree_wait_for_the_trees_to_be_segmented_again() {
        let Some((mut app, ctx, id)) = segmented_plot() else { return };
        app.run_steps(id, vec![Next::Stems]);
        settle(&mut app, &ctx);
        let labels = app.viewer.layer(id).unwrap().cloud.attr_f64("tree_id").unwrap();
        for next in [Next::Prune, Next::Crowns, Next::Qsm, Next::LeafWood, Next::Leaves] {
            app.log.clear();
            // What was queued behind it does not run either.
            app.run_steps(id, vec![next, Next::Pad]);
            settle(&mut app, &ctx);
            assert!(app.log.iter().any(|(error, m)| *error && m.contains("segment the trees again first")), "{next:?}: {:?}", app.log);
            let l = app.viewer.layer(id).unwrap();
            assert!(l.qsm.is_none() && l.crowns.is_empty() && l.charts.is_empty() && l.cloud.attr("wood").is_none(), "{next:?}");
        }
        app.start_editing(id);
        assert!(app.editing.is_none(), "the editor would join the trees to the labels of others");
        // Deleting a tree leaves the points that carry its number, which are another tree's.
        let last = app.viewer.layer(id).unwrap().trees.last().unwrap().tree_id;
        assert!(labels.contains(&(last as f64)));
        app.delete_tree(id, last);
        assert_eq!(app.viewer.layer(id).unwrap().cloud.attr_f64("tree_id").unwrap(), labels);
        app.selected = Some(id);
        app.stem_history(true);
        // A project remembers that the labels are outdated.
        assert!(crate::project::LayerState::of(app.viewer.layer(id).unwrap()).labels_outdated);

        // Segmented again, everything runs.
        app.log.clear();
        app.alert = None;
        app.run_steps(id, vec![Next::Segment, Next::Crowns]);
        settle(&mut app, &ctx);
        let l = app.viewer.layer(id).unwrap();
        assert!(!l.labels_outdated && !l.crowns.is_empty());
        assert!(app.log.iter().all(|(error, _)| !error), "{:?}", app.log);
        app.start_editing(id);
        assert!(app.editing == Some(id));
    }

    #[test]
    fn a_finished_step_leaves_the_selection_alone() {
        let Some((mut app, ctx, first)) = segmented_plot() else { return };
        app.jobs.push("Synthetic plot", ops::synthetic_plot);
        settle(&mut app, &ctx);
        let second = app.selected.unwrap();
        assert_ne!(first, second, "a new layer is selected");
        // A step on the first layer, the second selected: neither the selection nor the results shown move.
        app.tab = Tab::Trees;
        app.run_steps(first, vec![Next::Pad]);
        settle(&mut app, &ctx);
        assert!(!app.viewer.layer(first).unwrap().charts.is_empty());
        assert!(app.selected == Some(second) && app.tab == Tab::Trees);
        // On the layer that is selected the result is shown.
        app.selected = Some(first);
        app.run_steps(first, vec![Next::Pad]);
        settle(&mut app, &ctx);
        assert!(app.selected == Some(first) && app.tab == Tab::Charts);
        // Another layer chosen while a new one is being made stays chosen.
        app.jobs.push("Synthetic plot", ops::synthetic_plot);
        app.poll_jobs(&ctx);
        app.selected = Some(second);
        settle(&mut app, &ctx);
        assert!(app.viewer.layers.len() == 3 && app.selected == Some(second));
        assert!(app.log.iter().all(|(error, _)| !error), "{:?}", app.log);
    }
}
