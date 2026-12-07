// Sylva: LiDAR processing for forest ecology and remote sensing research.
// Copyright (C) 2026 Tim Devereux, The University of Queensland.
// Free software under the GNU General Public License v3.0 or later;
// see the LICENSE file. There is no warranty, to the extent permitted by law.
//! `sylva-gui`: a desktop viewer and processing interface over `sylva-rs`.

mod app;
mod camera;
mod colour;
mod jobs;
mod layer;
mod ops;
mod render;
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
    /// Point clouds to open (LAS, LAZ, PLY, XYZ, CSV, PTS, RXP, RDBX).
    files: Vec<PathBuf>,
    /// Open a small synthetic plot.
    #[arg(long)]
    demo: bool,
    /// Classify the ground, take heights, detect stems and segment trees on each cloud once it is read.
    #[arg(long)]
    process: bool,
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
    /// Draw the whole interface to this PNG file with no window and exit (a check for development).
    #[arg(long, value_name = "PNG", hide = true)]
    snapshot: Option<PathBuf>,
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
}

impl Args {
    fn view_options(&self) -> ViewOptions {
        ViewOptions { view: self.view, ortho: self.ortho, colour: self.colour.clone(), point_size: self.point_size }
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
fn queue_inputs(jobs: &mut jobs::Jobs, args: &Args) {
    for path in &args.files {
        let path = path.clone();
        jobs.push(format!("Reading {}", ops::file_name(&path)), move || ops::load(&path));
    }
    if args.demo {
        jobs.push("Synthetic plot", ops::synthetic_plot);
    }
}

/// The standard plot workflow on one cloud, step by step, applied as it goes.
fn process(viewer: &mut Viewer, id: u64) -> Result<Vec<String>, String> {
    let mut notes = Vec::new();
    let mut step = |viewer: &mut Viewer, f: &dyn Fn(&sylva_rs::PointCloud, &[sylva_rs::trees::Tree]) -> ops::OpResult| -> Result<(), String> {
        let layer = viewer.layer(id).ok_or("the layer is gone")?;
        let outcome = f(&layer.cloud.clone(), &layer.trees.clone())?;
        notes.push(viewer.apply(outcome).1);
        Ok(())
    };
    step(viewer, &|c, _| ops::ground_and_heights(id, c, &ops::GroundMethod::Csf(Default::default()), 0.5))?;
    step(viewer, &|c, _| ops::detect_stems(id, c, &Default::default()))?;
    step(viewer, &|c, t| ops::segment_trees(id, c, t, &Default::default()))?;
    Ok(notes)
}

fn render(args: &Args, out: &std::path::Path) -> Result<(), String> {
    let size = parse_size(&args.size)?;
    if args.files.is_empty() && !args.demo {
        return Err("--render needs at least one file, or --demo".into());
    }
    let mut viewer = Viewer::new(Some(render::Renderer::headless()?));
    let mut jobs = jobs::Jobs::default();
    queue_inputs(&mut jobs, args);
    for done in jobs.drain() {
        let (id, note) = viewer.apply(done.result?);
        eprintln!("{note}");
        if let (true, Some(id)) = (args.process, id) {
            for note in process(&mut viewer, id)? {
                eprintln!("{note}");
            }
        }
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

impl eframe::App for Window {
    fn ui(&mut self, ui: &mut eframe::egui::Ui, _frame: &mut eframe::Frame) {
        self.app.ui(ui);
    }
}

fn window(args: &Args) -> Result<(), String> {
    let options = eframe::NativeOptions {
        viewport: eframe::egui::ViewportBuilder::default().with_title("Sylva").with_inner_size([1400.0, 900.0]).with_min_inner_size([800.0, 500.0]).with_drag_and_drop(true),
        renderer: eframe::Renderer::Wgpu,
        ..Default::default()
    };
    let (files, demo, process, view) = (args.files.clone(), args.demo, args.process, args.view_options());
    eframe::run_native(
        "Sylva",
        options,
        Box::new(move |cc| {
            let state = cc.wgpu_render_state.as_ref().ok_or("no graphics device is available")?;
            Ok(Box::new(Window { app: app::App::new(state.device.clone(), state.queue.clone(), state.renderer.clone(), files, demo, process, view) }))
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
    let mut app = app::App::new(device.clone(), queue.clone(), painter.clone(), args.files.clone(), args.demo, args.process, args.view_options());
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
    while settled < 4 {
        if app.busy() {
            settled = 0;
            std::thread::sleep(std::time::Duration::from_millis(5));
        } else {
            settled += 1;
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
