// Sylva: LiDAR processing for forest ecology and remote sensing research.
// Copyright (C) 2026 Tim Devereux, The University of Queensland.
// Free software under the GNU General Public License v3.0 or later;
// see the LICENSE file. There is no warranty, to the extent permitted by law.
//! `sylva-gui`: a desktop viewer and processing interface over `sylva-rs`.

mod align;
mod analysis;
mod app;
mod bundle;
mod camera;
mod colour;
mod epochs;
mod jobs;
mod kept;
mod layer;
mod ops;
mod project;
mod pulses;
mod render;
mod saved;
mod scanners;
mod segedit;
mod settings;
mod shapes;
mod store;
mod survey;
mod tips;
mod usage;
mod viewer;

use std::path::PathBuf;
use std::process::ExitCode;

use clap::{Parser, ValueEnum};

use crate::layer::Source;
use crate::viewer::Viewer;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, ValueEnum)]
enum ViewArg {
    /// From above and to one side.
    #[default]
    Oblique,
    /// Straight down, north up.
    Top,
    South,
    East,
    North,
    West,
}

/// View and process laser scanning point clouds.
///
/// With no options the files are opened in a window. With `--render` the
/// scene is drawn to an image instead and no window is opened.
#[derive(Debug, Parser)]
#[command(name = "sylva-gui", version)]
struct Args {
    /// Point clouds to open (LAS, LAZ, PLY, XYZ, CSV, PTS, RXP, RDBX), or a project (.sylva) saved from the window.
    files: Vec<PathBuf>,
    /// Open a small synthetic plot.
    #[arg(long)]
    demo: bool,
    /// Classify the ground, take heights, detect stems, segment trees and prune them on each cloud once it is read.
    #[arg(long)]
    process: bool,
    /// After --process, also measure crowns, separate leaves and wood, take the leaf angles, the plant area profile and the scan quality, and build structure models.
    #[arg(long)]
    analyse: bool,
    /// Simulate a scan of the first cloud read, with the pulses that return nothing, and run the pulse tools on it.
    #[arg(long)]
    demo_pulses: bool,
    /// Read the files as pulses rather than points: RIEGL .rxp scans with the pulses that returned nothing, shots files and ray clouds.
    #[arg(long)]
    pulses: bool,
    /// With --pulses, keep every n-th pulse fired of an .rxp scan.
    #[arg(long, default_value_t = 1, value_name = "N")]
    pulse_stride: usize,
    /// With --pulses, the first and last zenith of the mirror sweep of an .rxp scan in degrees, as FIRST,LAST; otherwise each line ends at its outermost return.
    #[arg(long, value_name = "FIRST,LAST")]
    sweep: Option<String>,
    /// With --pulses, a 4x4 matrix file that places an .rxp scan (its SOP); otherwise the scanner's own frame.
    #[arg(long, value_name = "FILE")]
    matrix: Option<PathBuf>,
    /// Coregister a simulated survey of five scans at the start.
    #[arg(long)]
    demo_survey: bool,
    /// Coregister the scans of this RiSCAN PRO project or scanner .PROJ folder at the start.
    #[arg(long, value_name = "FOLDER")]
    survey: Option<PathBuf>,
    /// Run the batch of this file (written by Batch jobs, Save batch) at the start, under the settings saved with it. With --snapshot it runs without a window.
    #[arg(long, value_name = "JSON")]
    batch: Option<PathBuf>,
    /// Draw the scene to this PNG file and exit, without opening a window.
    #[arg(long, value_name = "PNG")]
    render: Option<PathBuf>,
    /// Image size for --render, as WIDTHxHEIGHT.
    #[arg(long, default_value = "1600x1000", value_name = "WxH")]
    size: String,
    /// Direction the scene is seen from at the start.
    #[arg(long, value_enum, default_value = "oblique")]
    view: ViewArg,
    /// Orthographic rather than perspective projection.
    #[arg(long)]
    ortho: bool,
    /// Colour by this attribute; also "rgb", "elevation" or "solid".
    #[arg(long, value_name = "ATTRIBUTE")]
    colour: Option<String>,
    /// Point diameter in pixels.
    #[arg(long, value_name = "PIXELS")]
    point_size: Option<f32>,
    /// Leave the points out where a layer has structure models, to show the models alone.
    #[arg(long)]
    models_only: bool,
    /// Draw the whole interface to this PNG file with no window and exit (a check for development).
    #[arg(long, value_name = "PNG", hide = true)]
    snapshot: Option<PathBuf>,
    /// Open the segmentation editor on the first layer in the snapshot.
    #[arg(long, hide = true)]
    edit: bool,
    /// Show a tool in the snapshot: "batch", "crop-box", "polygon", "section", "tiles", "coreg-start", "coreg", "coreg-ties", "coreg-slice" or "coreg-targets".
    #[arg(long, hide = true)]
    show: Option<String>,
    /// Results tab to show in the snapshot: trees, models, charts or survey.
    #[arg(long, hide = true)]
    tab: Option<String>,
}

fn parse_size(s: &str) -> Result<[u32; 2], String> {
    let bad = || format!("--size must be WIDTHxHEIGHT in pixels, e.g. 1600x1000; got {s:?}");
    let (w, h) = s.split_once(['x', 'X']).ok_or_else(bad)?;
    let (w, h): (u32, u32) = (w.trim().parse().map_err(|_| bad())?, h.trim().parse().map_err(|_| bad())?);
    if w == 0 || h == 0 {
        return Err(bad());
    }
    Ok([w, h])
}

/// Options that concern the scene rather than what is read.
#[derive(Debug, Clone, Default)]
pub struct ViewOptions {
    view: ViewArg,
    ortho: bool,
    colour: Option<String>,
    point_size: Option<f32>,
    models_only: bool,
}

/// What to do once the window is up.
#[derive(Debug, Clone, Copy, Default)]
pub struct Start {
    pub demo: bool,
    pub process: bool,
    pub analyse: bool,
    pub demo_survey: bool,
    /// Simulate a scan of the first cloud and run the pulse tools on it.
    pub pulses: bool,
}

impl Args {
    /// How .rxp scans are read as pulses, when --pulses asks for that.
    fn rxp(&self) -> Result<Option<pulses::RxpSettings>, String> {
        if !self.pulses {
            return Ok(None);
        }
        let zenith = match &self.sweep {
            Some(s) => {
                let bad = || format!("--sweep must be FIRST,LAST in degrees of zenith, e.g. 30,130; got {s:?}");
                let (a, b) = s.split_once(',').ok_or_else(bad)?;
                Some((a.trim().parse().map_err(|_| bad())?, b.trim().parse().map_err(|_| bad())?))
            }
            None => None,
        };
        let mut settings = pulses::RxpSettings { matrix: self.matrix.clone(), ..Default::default() };
        settings.options.shot_stride = self.pulse_stride.max(1);
        settings.options.zenith_range = zenith;
        Ok(Some(settings))
    }
    fn start(&self) -> Start {
        Start { demo: self.demo, process: self.process || self.analyse, analyse: self.analyse, demo_survey: self.demo_survey, pulses: self.demo_pulses }
    }

    fn view_options(&self) -> ViewOptions {
        ViewOptions { view: self.view, ortho: self.ortho, colour: self.colour.clone(), point_size: self.point_size, models_only: self.models_only }
    }
}

/// Apply the options that concern the scene once the layers are in.
pub fn apply_view(viewer: &mut Viewer, args: &ViewOptions) -> Result<(), String> {
    if let Some(name) = &args.colour {
        let source = match name.to_ascii_lowercase().as_str() {
            "rgb" => Source::Rgb,
            "elevation" | "z" => Source::Elevation,
            "solid" => Source::Solid,
            _ => Source::Attr(name.clone()),
        };
        for l in &mut viewer.layers {
            match &source {
                Source::Attr(n) if l.cloud.attr(n).is_none() => return Err(format!("{}: no attribute {n:?}; it has {}", l.name, l.cloud.attrs.keys().cloned().collect::<Vec<_>>().join(", "))),
                Source::Rgb if !l.has_rgb() => return Err(format!("{}: no red, green and blue attributes", l.name)),
                _ => l.set_source(source.clone()),
            }
        }
    }
    if let Some(size) = args.point_size {
        viewer.settings.point_size = size.clamp(1.0, 20.0);
    }
    if args.ortho {
        viewer.camera.ortho = true;
    }
    if args.models_only {
        for l in viewer.layers.iter_mut().filter(|l| l.qsm.is_some()) {
            l.show_points = false;
        }
    }
    match args.view {
        ViewArg::Oblique => {}
        ViewArg::Top => viewer.camera.top(),
        ViewArg::South => viewer.camera.side(270.0),
        ViewArg::East => viewer.camera.side(0.0),
        ViewArg::North => viewer.camera.side(90.0),
        ViewArg::West => viewer.camera.side(180.0),
    }
    if args.view != ViewArg::Oblique {
        viewer.fit();
    }
    Ok(())
}

/// Queue the reading (and processing) the command line asks for.
fn queue_inputs(jobs: &mut jobs::Jobs, args: &Args, rxp: Option<&pulses::RxpSettings>) {
    for path in &args.files {
        match rxp {
            Some(settings) => {
                let (path, settings) = (path.clone(), settings.clone());
                jobs.push(format!("Reading the pulses of {}", ops::file_name(&path)), move || pulses::load_with(&path, &settings));
            }
            None => {
                let path = path.clone();
                jobs.push(format!("Reading {}", ops::file_name(&path)), move || ops::load(&path));
            }
        }
    }
    if args.demo {
        jobs.push("Synthetic plot", ops::synthetic_plot);
    }
}

/// The plot workflow on one cloud and, with `analyse`, the analyses that follow it, applied as they finish.
fn process(viewer: &mut Viewer, id: u64, analyse: bool) -> Result<Vec<String>, String> {
    type Step = dyn Fn(&sylva_rs::PointCloud, &[sylva_rs::trees::Tree]) -> ops::OpResult;
    let mut steps: Vec<Box<Step>> = vec![
        Box::new(move |c, _| ops::ground_and_heights(id, c, &ops::GroundMethod::Csf(Default::default()), 0.5)),
        Box::new(move |c, _| ops::detect_stems(id, c, &Default::default())),
        Box::new(move |c, t| ops::segment_trees(id, c, t, &Default::default(), 100.0)),
    ];
    if analyse {
        steps.push(Box::new(move |c, _| analysis::crown_metrics(id, c, 0.1)));
        steps.push(Box::new(move |c, _| analysis::leaf_wood(id, c, &Default::default())));
        steps.push(Box::new(move |c, _| analysis::leaf_angles(id, c, &Default::default())));
        steps.push(Box::new(move |c, _| analysis::pad_profile(id, c, &Default::default())));
        steps.push(Box::new(move |c, t| analysis::stem_quality(id, c, t, &Default::default())));
        steps.push(Box::new(move |c, t| analysis::build_qsms(id, c, t, &Default::default())));
    }
    let leaves = analyse;
    let mut notes = Vec::new();
    for step in steps {
        let layer = viewer.layer(id).ok_or("the layer is gone")?;
        let outcome = step(&layer.cloud.clone(), &layer.trees.clone())?;
        notes.push(viewer.apply(outcome).1);
    }
    if leaves {
        let layer = viewer.layer(id).ok_or("the layer is gone")?;
        let set = layer.qsm.clone().ok_or("no structure models were built")?;
        let outcome = analysis::add_leaves(id, &layer.cloud.clone(), &set, &Default::default())?;
        notes.push(viewer.apply(outcome).1);
    }
    Ok(notes)
}

/// The coregistration the command line asks for, if any.
fn survey_source(args: &Args) -> Result<Option<survey::Source>, String> {
    match (&args.survey, args.demo_survey) {
        (Some(dir), _) => survey::from_project(dir).map(Some),
        (None, true) => Ok(Some(survey::synthetic(5, 3))),
        (None, false) => Ok(None),
    }
}

fn render(args: &Args, out: &std::path::Path) -> Result<(), String> {
    let size = parse_size(&args.size)?;
    let source = survey_source(args)?;
    if args.files.is_empty() && !args.demo && source.is_none() {
        return Err("--render needs at least one file, --demo, --survey or --demo-survey".into());
    }
    let mut viewer = Viewer::new(Some(render::Renderer::headless()?));
    let mut jobs = jobs::Jobs::default();
    queue_inputs(&mut jobs, args, args.rxp()?.as_ref());
    for done in jobs.drain() {
        let (id, note) = viewer.apply(done.result?);
        eprintln!("{note}");
        if let (true, Some(id)) = (args.process || args.analyse, id) {
            for note in process(&mut viewer, id, args.analyse)? {
                eprintln!("{note}");
            }
        }
    }
    if let Some(source) = source {
        let (survey, merged) = survey::run(&source, &Default::default(), &|line| eprintln!("{line}"))?;
        let note = format!("{} of {} scans registered; {} points merged", survey.n_registered(), survey.scans.len(), merged.len());
        eprintln!("{}", viewer.apply(ops::Outcome::Survey { survey: Box::new(survey), merged, note }).1);
    }
    apply_view(&mut viewer, &args.view_options())?;
    viewer.fit();
    let (size, pixels) = viewer.image(size)?;
    ops::write_png(out, size, &pixels)?;
    eprintln!("Wrote {} x {} pixels to {}", size[0], size[1], out.display());
    Ok(())
}

struct Window {
    app: app::App,
}

/// Where the remembered state is kept in the window's storage.
const STORAGE_KEY: &str = "sylva";

impl eframe::App for Window {
    fn ui(&mut self, ui: &mut eframe::egui::Ui, _frame: &mut eframe::Frame) {
        self.app.ui(ui);
    }

    /// Called now and then and when the window closes.
    fn save(&mut self, storage: &mut dyn eframe::Storage) {
        storage.set_string(STORAGE_KEY, self.app.saved().to_json());
    }
}

fn window(args: &Args) -> Result<(), String> {
    let options = eframe::NativeOptions {
        viewport: eframe::egui::ViewportBuilder::default().with_title("Sylva").with_inner_size([1400.0, 900.0]).with_min_inner_size([800.0, 500.0]).with_drag_and_drop(true),
        renderer: eframe::Renderer::Wgpu,
        ..Default::default()
    };
    let rxp = args.rxp()?;
    let (files, start, view, survey, batch) = (args.files.clone(), args.start(), args.view_options(), args.survey.clone(), args.batch.clone());
    eframe::run_native(
        "Sylva",
        options,
        Box::new(move |cc| {
            let state = cc.wgpu_render_state.as_ref().ok_or("no graphics device is available")?;
            let mut app = match &rxp {
                Some(settings) => {
                    let mut app = app::App::new(state.device.clone(), state.queue.clone(), state.renderer.clone(), Vec::new(), start, view);
                    app.read_pulses(&files, settings);
                    app
                }
                None => app::App::new(state.device.clone(), state.queue.clone(), state.renderer.clone(), files, start, view),
            };
            // What the last run left; the options of this command line come after and win.
            if let Some(json) = cc.storage.and_then(|s| s.get_string(STORAGE_KEY)) {
                app.restore(&saved::Saved::from_json(&json));
            }
            if let Some(dir) = &survey {
                app.coregister_project(dir);
            }
            // After what the last run left, so that the batch runs under its own settings.
            if let Some(file) = &batch {
                app.run_batch_file(file);
            }
            Ok(Box::new(Window { app }))
        }),
    )
    .map_err(|e| e.to_string())
}

/// The interface drawn with no window: the frames a window would show, run
/// until the queued work is done, and the last of them written to a PNG.
fn snapshot(args: &Args, out: &std::path::Path) -> Result<(), String> {
    use eframe::egui;
    use eframe::egui::mutex::RwLock;
    use eframe::{egui_wgpu, wgpu};
    use std::sync::Arc;

    let size = parse_size(&args.size)?;
    let headless = render::Renderer::headless()?;
    let (device, queue) = (headless.device().clone(), headless.queue().clone());
    let format = wgpu::TextureFormat::Rgba8Unorm;
    let painter = Arc::new(RwLock::new(egui_wgpu::Renderer::new(&device, format, egui_wgpu::RendererOptions::default())));
    let rxp = args.rxp()?;
    let mut app = app::App::new(device.clone(), queue.clone(), painter.clone(), if rxp.is_some() { Vec::new() } else { args.files.clone() }, args.start(), args.view_options());
    if let Some(settings) = &rxp {
        app.read_pulses(&args.files, settings);
    }
    if let Some(dir) = &args.survey {
        app.coregister_project(dir);
    }
    if let Some(file) = &args.batch {
        app.run_batch_file(file);
    }
    if let Some(tab) = &args.tab {
        app.show_tab(tab);
    }
    let ctx = egui::Context::default();
    let input = || egui::RawInput { screen_rect: Some(egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(size[0] as f32, size[1] as f32))), ..Default::default() };
    // Textures must reach the painter every frame, or later frames refer to ones it never saw.
    let frame = |app: &mut app::App| {
        let output = ctx.run_ui(input(), |ui| app.ui(ui));
        let mut p = painter.write();
        for (id, deltas) in &output.textures_delta.set {
            for delta in deltas {
                p.update_texture(&device, &queue, *id, delta);
            }
        }
        output
    };
    let mut output = frame(&mut app);
    let mut settled = 0;
    let mut edited = !args.edit;
    let mut shown = args.show.is_none();
    while settled < 4 {
        if app.busy() {
            settled = 0;
            std::thread::sleep(std::time::Duration::from_millis(5));
        } else {
            settled += 1;
            // Long enough at rest for every point to be drawn.
            std::thread::sleep(std::time::Duration::from_millis(100));
        }
        if settled == 2 && !edited {
            edited = true;
            if let Some(id) = app.viewer.layers.first().map(|l| l.id) {
                app.start_editing(id);
            }
            settled = 0;
        }
        if settled == 2 && !shown {
            shown = true;
            app.show_tool(args.show.as_deref().unwrap_or_default());
            settled = 0;
        }
        output = frame(&mut app);
    }
    let jobs = ctx.tessellate(output.shapes, output.pixels_per_point);
    let screen = egui_wgpu::ScreenDescriptor { size_in_pixels: size, pixels_per_point: output.pixels_per_point };
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("snapshot"),
        size: wgpu::Extent3d { width: size[0], height: size[1], depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let view = texture.create_view(&Default::default());
    let mut encoder = device.create_command_encoder(&Default::default());
    let mut p = painter.write();
    let extra = p.update_buffers(&device, &queue, &mut encoder, &jobs, &screen);
    {
        let mut pass = encoder
            .begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("snapshot"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment { view: &view, depth_slice: None, resolve_target: None, ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store } })],
                ..Default::default()
            })
            .forget_lifetime();
        p.render(&mut pass, &jobs, &screen);
    }
    queue.submit(extra.into_iter().chain([encoder.finish()]));
    let pixels = render::read_texture(&device, &queue, &texture, size)?;
    ops::write_png(out, size, &pixels)?;
    eprintln!("Wrote {} x {} pixels to {}", size[0], size[1], out.display());
    Ok(())
}

fn main() -> ExitCode {
    let args = Args::parse();
    let result = match (&args.render, &args.snapshot) {
        (Some(out), _) => render(&args, out),
        (None, Some(out)) => snapshot(&args, out),
        (None, None) => window(&args),
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("sylva-gui: {e}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sizes_parse() {
        assert_eq!(parse_size("1600x1000"), Ok([1600, 1000]));
        assert_eq!(parse_size(" 64 X 48 "), Ok([64, 48]));
        for bad in ["", "1600", "0x10", "ax b", "10x-3"] {
            assert!(parse_size(bad).is_err(), "{bad:?}");
        }
    }

    #[test]
    fn the_command_line_is_consistent() {
        use clap::CommandFactory;
        Args::command().debug_assert();
    }
}
