// Sylva: LiDAR processing for forest ecology and remote sensing research.
// Copyright (C) 2026 Tim Devereux, The University of Queensland.
// Free software under the GNU General Public License v3.0 or later;
// see the LICENSE file. There is no warranty, to the extent permitted by law.
//! The coregistration workspace: it takes the place of the layers, the tools
//! and the view, with the scans of a survey on the left, what is done to them
//! on the right, and a view of its own in which they are seen to move.
//!
//! What it works on is in [`crate::align`]; here are the panels, the view
//! (one, or two beside each other for picking tie points), the handles that
//! move a scan, and the keys.

use std::collections::VecDeque;
use std::sync::Arc;

use eframe::egui::{self, Color32, Key, Pos2, Rect, Sense, Stroke};
use nalgebra::{Matrix4, Vector3};
use rayon::prelude::*;
use sylva_rs::coreg::icp::{transform_points, Mat4};
use sylva_rs::coreg::ties::TargetParams;
use sylva_rs::Point;

use super::{row, tools::HINT, App, REST};
use crate::align::{shift, turn_about, Bench, Done, Fit, Gauge, Kind, Target, TargetSettings};
use crate::camera::{self, Camera};
use crate::colour::{self, Ramp};
use crate::kept::Kept;
use crate::render::{Clip, GpuCloud, Renderer, Scene};
use crate::{settings, survey};

/// What the pointer does in the view.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum Tool {
    /// Turns the view, and moves the scan in hand by its handles.
    #[default]
    Move,
    /// Picks tie points.
    Tie,
}

/// What the points are coloured by.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum Paint {
    #[default]
    Scan,
    /// The scan in hand against all the others.
    Hand,
    Strength,
    Height,
}

/// What a click with the tie point tool takes.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum Snap {
    #[default]
    Point,
    /// The centre of the sphere clicked on.
    Sphere,
    /// The middle of the bright patch clicked on.
    Patch,
}

/// The slab of the scene that is drawn.
#[derive(Clone, Copy, PartialEq, Debug)]
struct Slice {
    /// 0 and 1: across x and y; 2: across z.
    axis: Option<usize>,
    at: f64,
    thickness: f64,
}

/// The tables under the view.
#[derive(Clone, Copy, PartialEq, Eq, Default)]
enum Sheet {
    #[default]
    Ties,
    Targets,
    Pairs,
}

/// A handle of the scan in hand.
#[derive(Clone, Copy, PartialEq, Debug)]
enum Handle {
    Axis(usize),
    Ring(usize),
    /// Along the ground.
    Plane,
}

/// A handle being dragged.
struct Drag {
    handle: Handle,
    /// The pose, and the place of the handles, where the drag began.
    pose: Mat4,
    centre: Point,
    /// Where the pointer last was along the handle, and how far the scan has gone.
    last: [f64; 3],
    gone: [f64; 3],
}

/// A step waiting for the one before it.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Step {
    Detect,
    Register,
}

/// What a view was drawn from.
#[derive(Clone, PartialEq)]
struct Drawn {
    camera: Camera,
    version: u64,
    size: [u32; 2],
    slice: Slice,
    shown: Vec<usize>,
    paint: Paint,
    active: usize,
    thinned: bool,
    look: (f32, bool, f32, [u8; 3]),
}

/// One view of the scans.
#[derive(Default)]
struct Pane {
    camera: Camera,
    renderer: Option<Renderer>,
    texture: Option<(egui::TextureId, [u32; 2])>,
    drawn: Option<Drawn>,
    moved: Option<std::time::Instant>,
    /// The camera as it was last fitted to the scans: while it is that, nobody has turned it.
    fitted: Option<Camera>,
    rect: Option<Rect>,
}

/// The points of a scan on the graphics card, what they were made from and how they are coloured.
struct Uploaded {
    cloud: GpuCloud,
    from: (usize, usize),
    colours: (Paint, bool),
}

pub struct Workspace {
    pub bench: Option<Bench>,
    sessions: u64,
    /// The name of the step that runs for the bench, and whether it is the last, which merges.
    running: Option<(String, bool)>,
    /// Steps to run after it.
    next: VecDeque<Step>,
    /// A survey to open once it is agreed that the one that is open may go.
    pub waiting: Option<Arc<survey::Source>>,
    panes: [Pane; 2],
    gpu: Vec<Option<Uploaded>>,
    /// What is taken from the coordinates of the world for drawing.
    origin: Point,
    /// Fit the view as soon as there are points.
    unfitted: bool,
    pub tool: Tool,
    /// Two views: the scans aligned to on the left, the scan in hand on the right.
    pub split: bool,
    /// The one scan shown on the left, or all the placed ones.
    left: Option<usize>,
    /// The two views turn together.
    linked: bool,
    paint: Paint,
    slice: Slice,
    /// How far a key moves the scan (m), and turns it (degrees).
    step: [f64; 2],
    drag: Option<Drag>,
    hover: Option<Handle>,
    snap: Snap,
    snap_targets: bool,
    /// The tie point that the next pick is added to.
    adding: Option<usize>,
    /// Scans are only turned about the vertical.
    level: bool,
    reach: f64,
    targets: TargetSettings,
    placing: TargetParams,
    from_here: bool,
    /// Register as soon as the scans are read.
    then_register: bool,
    fit: Option<Fit>,
    /// The version of the bench it was measured at.
    fitted: u64,
    show_links: bool,
    show_targets: bool,
    show_names: bool,
    sheet: Sheet,
    /// Bytes the kept scans take up, and when they were counted.
    kept_size: Option<(std::time::Instant, u64)>,
}

impl Default for Workspace {
    fn default() -> Self {
        Workspace {
            bench: None,
            sessions: 0,
            running: None,
            next: VecDeque::new(),
            waiting: None,
            panes: Default::default(),
            gpu: Vec::new(),
            origin: [0.0; 3],
            unfitted: true,
            tool: Tool::Move,
            split: false,
            left: None,
            linked: false,
            paint: Paint::Scan,
            slice: Slice { axis: None, at: 0.0, thickness: 0.5 },
            step: [0.05, 0.5],
            drag: None,
            hover: None,
            snap: Snap::Point,
            snap_targets: true,
            adding: None,
            level: true,
            reach: 1.0,
            targets: TargetSettings::default(),
            placing: TargetParams { level: true, ..Default::default() },
            from_here: false,
            then_register: false,
            fit: None,
            fitted: 0,
            show_links: true,
            show_targets: true,
            show_names: true,
            sheet: Sheet::Ties,
            kept_size: None,
        }
    }
}

const X: Vector3<f64> = Vector3::new(1.0, 0.0, 0.0);
const Y: Vector3<f64> = Vector3::new(0.0, 1.0, 0.0);
const Z: Vector3<f64> = Vector3::new(0.0, 0.0, 1.0);
const AXES: [Vector3<f64>; 3] = [X, Y, Z];
const AXIS_COLOURS: [Color32; 3] = [Color32::from_rgb(235, 90, 80), Color32::from_rgb(110, 200, 90), Color32::from_rgb(90, 150, 245)];
const TIE: Color32 = Color32::from_rgb(255, 235, 120);

fn scan_colour(k: usize) -> Color32 {
    let [r, g, b] = colour::label(k as i64 + 1);
    Color32::from_rgb(r, g, b)
}

fn v3(p: camera::Vec3) -> Vector3<f64> {
    Vector3::new(p[0] as f64, p[1] as f64, p[2] as f64)
}

/// Text with a dark edge, which reads on any points.
fn outlined(painter: &egui::Painter, pos: Pos2, anchor: egui::Align2, text: &str, colour: Color32) {
    let font = egui::FontId::proportional(13.0);
    for o in [egui::vec2(1.0, 1.0), egui::vec2(-1.0, 1.0), egui::vec2(1.0, -1.0), egui::vec2(-1.0, -1.0)] {
        painter.text(pos + o, anchor, text, font.clone(), Color32::from_black_alpha(200));
    }
    painter.text(pos, anchor, text, font, colour);
}

/// How far the pointer at `at` is from the segment from `a` to `b` (points).
fn off_segment(at: Pos2, a: Pos2, b: Pos2) -> f32 {
    let (d, w) = (b - a, at - a);
    let t = if d.length_sq() > 0.0 { (w.dot(d) / d.length_sq()).clamp(0.0, 1.0) } else { 0.0 };
    (w - d * t).length()
}

/// The handles of a scan as they lie in a view.
struct Handles<'a> {
    camera: &'a Camera,
    rect: Rect,
    /// In the coordinates drawn.
    centre: Vector3<f64>,
    /// Length of the arrows (m), which keeps them one size on the screen.
    reach: f64,
}

impl Handles<'_> {
    const RING: f64 = 0.8;

    fn screen(&self, p: Vector3<f64>) -> Option<Pos2> {
        let (px, _) = self.camera.to_screen([p.x as f32, p.y as f32, p.z as f32], [self.rect.width(), self.rect.height()])?;
        Some(self.rect.min + egui::vec2(px[0], px[1]))
    }

    fn ring(&self, axis: usize) -> Vec<Pos2> {
        let (a, b) = (AXES[(axis + 1) % 3], AXES[(axis + 2) % 3]);
        (0..=48).filter_map(|k| {
            let t = k as f64 / 48.0 * std::f64::consts::TAU;
            self.screen(self.centre + (a * t.cos() + b * t.sin()) * self.reach * Self::RING)
        }).collect()
    }

    /// The handle under the pointer.
    fn at(&self, pos: Pos2) -> Option<Handle> {
        let centre = self.screen(self.centre)?;
        if centre.distance(pos) < 10.0 {
            return Some(Handle::Plane);
        }
        let mut best: Option<(f32, Handle)> = None;
        let mut offer = |d: f32, h: Handle| {
            if d < 8.0 && best.is_none_or(|(b, _)| d < b) {
                best = Some((d, h));
            }
        };
        for (k, axis) in AXES.iter().enumerate() {
            if let Some(tip) = self.screen(self.centre + axis * self.reach) {
                offer(off_segment(pos, centre, tip), Handle::Axis(k));
            }
            for w in self.ring(k).windows(2) {
                offer(off_segment(pos, w[0], w[1]) + 1.0, Handle::Ring(k));
            }
        }
        best.map(|b| b.1)
    }

    /// Where the pointer is along a handle: metres along an axis or over the
    /// ground, radians round a ring. None where the view is along it.
    fn along(&self, handle: Handle, pos: Pos2) -> Option<[f64; 3]> {
        let at = pos - self.rect.min;
        let (o, d) = self.camera.ray([at.x, at.y], [self.rect.width(), self.rect.height()]);
        let (o, d) = (v3(o), v3(d).normalize());
        let (right, up, forward) = self.camera.axes();
        let (right, up, forward) = (v3(right), v3(up), v3(forward));
        let meet = |n: Vector3<f64>| {
            let slope = d.dot(&n);
            (slope.abs() > 0.08).then(|| o + d * ((self.centre - o).dot(&n) / slope) - self.centre)
        };
        match handle {
            Handle::Axis(k) => {
                let (a, w) = (AXES[k], o - self.centre);
                let c = a.dot(&d);
                (1.0 - c * c > 0.01).then(|| [(a.dot(&w) - c * d.dot(&w)) / (1.0 - c * c), 0.0, 0.0])
            }
            Handle::Plane => match meet(Z).filter(|_| d.z.abs() > 0.15) {
                Some(p) => Some([p.x, p.y, 0.0]),
                // Seen from the side the ground has no depth: along it, across the view.
                None => meet(Vector3::new(forward.x, forward.y, 0.0).normalize()).map(|p| [p.x, p.y, 0.0]),
            },
            Handle::Ring(k) => {
                let axis = AXES[k];
                if forward.dot(&axis).abs() > 0.25 {
                    let p = meet(axis)?;
                    Some([p.dot(&AXES[(k + 2) % 3]).atan2(p.dot(&AXES[(k + 1) % 3])), 0.0, 0.0])
                } else {
                    // Seen edge on: its near side runs with the pointer.
                    let near = axis.cross(&-forward);
                    let along = egui::vec2(near.dot(&right) as f32, -near.dot(&up) as f32).normalized();
                    let radius = self.screen(self.centre)?.distance(self.screen(self.centre + right * self.reach * Self::RING)?).max(1.0);
                    Some([(at.dot(along) / radius) as f64, 0.0, 0.0])
                }
            }
        }
    }

    fn paint(&self, painter: &egui::Painter, lit: Option<Handle>) {
        let Some(centre) = self.screen(self.centre) else { return };
        let width = |h: Handle| if lit == Some(h) { 4.0 } else { 2.0 };
        for k in 0..3 {
            painter.add(egui::Shape::line(self.ring(k), Stroke::new(width(Handle::Ring(k)), AXIS_COLOURS[k].gamma_multiply(if lit == Some(Handle::Ring(k)) { 1.0 } else { 0.7 }))));
        }
        for k in 0..3 {
            let Some(tip) = self.screen(self.centre + AXES[k] * self.reach) else { continue };
            painter.arrow(centre, tip - centre, Stroke::new(width(Handle::Axis(k)), AXIS_COLOURS[k]));
        }
        painter.circle(centre, if lit == Some(Handle::Plane) { 9.0 } else { 7.0 }, TIE, Stroke::new(1.5, Color32::BLACK));
    }
}

impl Workspace {
    /// Take up a survey, in the place of the one that is open.
    fn open(&mut self, source: &survey::Source) {
        self.sessions += 1;
        let bench = Bench::new(source, self.sessions);
        self.origin = bench.scans.get(bench.reference).map_or([0.0; 3], |s| [0, 1, 2].map(|k| s.pose[(k, 3)].round()));
        self.bench = Some(bench);
        self.gpu.clear();
        (self.unfitted, self.fit, self.fitted) = (true, None, 0);
        (self.left, self.adding, self.drag) = (None, None, None);
        self.slice.at = self.origin[self.slice.axis.unwrap_or(2)];
        self.next.clear();
        for pane in &mut self.panes {
            pane.drawn = None;
        }
    }

    /// From the levelled frame of a scan to the coordinates drawn.
    fn model(&self, pose: &Mat4) -> Mat4 {
        shift(self.origin.map(|v| -v)) * pose
    }

    fn local(&self, p: Point) -> camera::Vec3 {
        [0, 1, 2].map(|k| (p[k] - self.origin[k]) as f32)
    }

    /// The scans a view shows. `hidden` is the scan in hand while it is made to blink.
    fn shown(&self, pane: usize, hidden: Option<usize>) -> Vec<usize> {
        let Some(b) = &self.bench else { return Vec::new() };
        let all = 0..b.scans.len();
        match (self.split, pane) {
            (true, 1) => vec![b.active],
            (true, _) => match self.left {
                Some(k) if k != b.active && k < b.scans.len() => vec![k],
                _ => all.filter(|&k| k != b.active && b.scans[k].visible && b.scans[k].placed).collect(),
            },
            _ => all.filter(|&k| b.scans[k].visible && Some(k) != hidden).collect(),
        }
    }

    fn clip(&self) -> Option<Clip> {
        let axis = self.slice.axis?;
        let mut centre = [0.0f32; 3];
        centre[axis] = (self.slice.at - self.origin[axis]) as f32;
        let unit = |k: usize| [0, 1, 2].map(|j| if j == k { 1.0 } else { 0.0 });
        Some(Clip { centre, across: unit(axis), half_thickness: 0.5 * self.slice.thickness as f32, along: unit((axis + 1) % 3), half_length: 1.0e9 })
    }

    /// Corners of what a view shows, in the coordinates drawn.
    fn extent(&self, pane: usize) -> Option<(camera::Vec3, camera::Vec3)> {
        let b = self.bench.as_ref()?;
        let (mut lo, mut hi) = ([f32::INFINITY; 3], [f32::NEG_INFINITY; 3]);
        for k in self.shown(pane, None) {
            let Some((a, z)) = b.scans[k].bounds else { continue };
            let corners: Vec<Point> = (0..8).map(|c| [0, 1, 2].map(|j| if c >> j & 1 == 0 { a[j] } else { z[j] } as f64)).collect();
            for p in transform_points(&b.scans[k].pose, &corners) {
                let p = self.local(p);
                for j in 0..3 {
                    (lo[j], hi[j]) = (lo[j].min(p[j]), hi[j].max(p[j]));
                }
            }
        }
        (lo[0] <= hi[0]).then_some((lo, hi))
    }

    fn fit_view(&mut self) {
        for pane in 0..2 {
            if let Some((lo, hi)) = self.extent(pane) {
                self.panes[pane].camera.fit(lo, hi);
                self.panes[pane].fitted = Some(self.panes[pane].camera.clone());
            }
        }
    }

    /// Fit the views nobody has turned since they were last fitted.
    fn refit(&mut self) {
        if self.panes.iter().all(|p| p.fitted.as_ref() == Some(&p.camera)) {
            self.fit_view();
        }
    }

    /// Bring a place of the world close, in every view.
    fn go_to(&mut self, p: Point) {
        let at = self.local(p);
        for pane in &mut self.panes {
            pane.camera.target = at;
            pane.camera.distance = pane.camera.distance.min(4.0);
        }
    }

    fn handles(&self, pane: usize, rect: Rect) -> Option<Handles<'_>> {
        let b = self.bench.as_ref()?;
        if self.tool != Tool::Move || b.active_is_held() || b.scans.get(b.active)?.points.positions.is_empty() {
            return None;
        }
        // The arrows keep to where a drag of a ring began.
        let centre = b.active_pose()?.0;
        let camera = &self.panes[pane].camera;
        let centre = v3(self.local(centre));
        let depth = (centre - v3(camera.eye())).dot(&v3(camera.axes().2));
        let scale = if camera.ortho { 1.0 } else { (depth / camera.distance as f64).max(0.02) };
        Some(Handles { camera, rect, centre, reach: camera.span() as f64 * 0.16 * scale })
    }

    /// Move the scan in hand with the handle that is dragged.
    fn drag_to(&mut self, pane: usize, rect: Rect, pos: Pos2, fine: bool) {
        let Some(mut drag) = self.drag.take() else { return };
        let now = self.handles(pane, rect).map(|h| Handles { centre: v3(self.local(drag.centre)), ..h }).and_then(|h| h.along(drag.handle, pos));
        if let Some(now) = now {
            let slow = if fine { 0.1 } else { 1.0 };
            for k in 0..3 {
                let mut d = now[k] - drag.last[k];
                if matches!(drag.handle, Handle::Ring(_)) {
                    d = (d + std::f64::consts::PI).rem_euclid(std::f64::consts::TAU) - std::f64::consts::PI;
                }
                drag.gone[k] += slow * d;
            }
            drag.last = now;
            let by = match drag.handle {
                Handle::Axis(k) => shift((AXES[k] * drag.gone[0]).into()),
                Handle::Plane => shift(drag.gone),
                Handle::Ring(k) => turn_about(drag.centre, AXES[k].into(), drag.gone[0]),
            };
            if let Some(b) = &mut self.bench {
                b.set_active(by * drag.pose);
            }
        }
        self.drag = Some(drag);
    }

    /// The point drawn nearest the pointer, in front: its scan and its place in the levelled frame.
    fn point_at(&self, pane: usize, rect: Rect, pos: Pos2) -> Option<(usize, Point)> {
        const NEAR: f32 = 7.0;
        let b = self.bench.as_ref()?;
        let camera = &self.panes[pane].camera;
        let at = pos - rect.min;
        let view = camera.view(rect.width() / rect.height().max(1.0)).view_proj;
        let clip = self.clip();
        let mut best: Option<(f32, usize, Point)> = None;
        for k in self.shown(pane, None) {
            let model = self.model(&b.scans[k].pose);
            let m = camera::mul(&view, &columns(&model));
            let found = b.scans[k]
                .points
                .positions
                .par_iter()
                .filter_map(|p| {
                    let q = camera::project(&m, *p);
                    if q[3] <= 0.0 {
                        return None;
                    }
                    let px = egui::vec2((q[0] / q[3] * 0.5 + 0.5) * rect.width(), (0.5 - q[1] / q[3] * 0.5) * rect.height());
                    let off = (px - at).length();
                    if off > NEAR {
                        return None;
                    }
                    if let Some(c) = &clip {
                        let w = model.transform_point(&nalgebra::Point3::new(p[0] as f64, p[1] as f64, p[2] as f64));
                        let axis = self.slice.axis.unwrap_or(2);
                        if (w[axis] as f32 - c.centre[axis]).abs() > c.half_thickness {
                            return None;
                        }
                    }
                    // Depth first, and between points of one surface the one under the pointer.
                    let depth = if camera.ortho { q[2] * 1000.0 } else { q[3] };
                    Some((depth * (1.0 + 0.004 * off), *p))
                })
                .min_by(|a, b| a.0.total_cmp(&b.0));
            if let Some((depth, p)) = found.filter(|f| best.is_none_or(|b| f.0 < b.0)) {
                best = Some((depth, k, p.map(f64::from)));
            }
        }
        best.map(|(_, k, p)| (k, p))
    }

    /// The target drawn nearest the pointer.
    fn target_at(&self, pane: usize, rect: Rect, pos: Pos2) -> Option<(usize, Target)> {
        let b = self.bench.as_ref()?;
        let size = [rect.width(), rect.height()];
        self.shown(pane, None)
            .into_iter()
            .flat_map(|k| b.scans[k].targets.iter().map(move |t| (k, t)))
            .filter_map(|(k, t)| {
                let (px, _) = self.panes[pane].camera.to_screen(self.local(transform_points(&b.scans[k].pose, &[t.at])[0]), size)?;
                let d = (rect.min + egui::vec2(px[0], px[1])).distance(pos);
                (d < 11.0).then_some((d, k, t))
            })
            .min_by(|a, b| a.0.total_cmp(&b.0))
            .map(|(_, k, t)| (k, t.clone()))
    }

    /// Take the place under the pointer for a tie point.
    fn pick(&mut self, pane: usize, rect: Rect, pos: Pos2) -> Result<String, String> {
        let target = if self.snap_targets && self.show_targets { self.target_at(pane, rect, pos) } else { None };
        let (scan, at, how) = match target {
            Some((k, t)) => (k, t.at, format!(" (the {} there)", t.kind.name())),
            None => {
                let (k, p) = self.point_at(pane, rect, pos).ok_or("no point is there")?;
                let b = self.bench.as_ref().ok_or("no survey is open")?;
                match self.snap {
                    Snap::Point => (k, p, String::new()),
                    Snap::Sphere => (k, b.sphere_at(k, p, self.targets.sphere.radius)?, " (the centre of the sphere there)".into()),
                    Snap::Patch => (k, b.patch_at(k, p, self.targets.max_extent)?, " (the middle of the bright patch there)".into()),
                }
            }
        };
        let adding = self.adding.take();
        let b = self.bench.as_mut().ok_or("no survey is open")?;
        let said = match adding {
            Some(tie) => b.add_to_tie(tie, scan, at),
            None => b.pick(scan, at),
        };
        Ok(said + &how)
    }

    fn colours(&self, k: usize) -> Vec<[u8; 4]> {
        let Some(b) = &self.bench else { return Vec::new() };
        let p = &b.scans[k].points;
        let plain = |c: Color32| vec![[c.r(), c.g(), c.b(), 255]; p.positions.len()];
        let ramp = |values: &mut dyn Iterator<Item = f32>, ramp: Ramp| {
            let values: Vec<f32> = values.collect();
            let mut sorted: Vec<f32> = values.iter().take(50_000).copied().filter(|v| v.is_finite()).collect();
            sorted.sort_unstable_by(f32::total_cmp);
            let q = |f: f64| sorted.get(((sorted.len().max(1) - 1) as f64 * f) as usize).copied().unwrap_or(0.0) as f64;
            let (lo, hi) = (q(0.02), q(0.98));
            values
                .iter()
                .map(|v| {
                    let [r, g, b] = if v.is_finite() { ramp.sample((*v as f64 - lo) / (hi - lo).max(1e-9)) } else { colour::NO_VALUE };
                    [r, g, b, 255]
                })
                .collect()
        };
        match self.paint {
            Paint::Hand => plain(if k == b.active { Color32::from_rgb(255, 150, 50) } else { Color32::from_rgb(120, 165, 205) }),
            Paint::Strength if p.strength.len() == p.positions.len() => ramp(&mut p.strength.iter().copied(), Ramp::Viridis),
            Paint::Height => ramp(&mut p.positions.iter().map(|p| p[2]), Ramp::Spectrum),
            _ => plain(scan_colour(k)),
        }
    }

    /// Bring the points on the graphics card up to date.
    fn upload(&mut self) {
        let n = self.bench.as_ref().map_or(0, |b| b.scans.len());
        self.gpu.resize_with(n, || None);
        for k in 0..n {
            let b = self.bench.as_ref().expect("there are scans");
            let positions = &b.scans[k].points.positions;
            let from = (positions.as_ptr() as usize, positions.len());
            let colours = (self.paint, self.paint == Paint::Hand && k == b.active);
            if positions.is_empty() {
                self.gpu[k] = None;
                continue;
            }
            let Some(renderer) = &self.panes[0].renderer else { return };
            match &self.gpu[k] {
                Some(u) if u.from == from && u.colours == colours => {}
                Some(u) if u.from == from => {
                    renderer.update_colors(&u.cloud, &self.colours(k));
                    self.gpu[k].as_mut().expect("it is there").colours = colours;
                }
                _ => self.gpu[k] = Some(Uploaded { cloud: renderer.upload_cloud(positions, &self.colours(k)), from, colours }),
            }
        }
    }
}

/// A matrix by its columns, as the graphics card takes it.
fn columns(m: &Matrix4<f64>) -> camera::Mat4 {
    [0, 1, 2, 3].map(|c| [0, 1, 2, 3].map(|r| m[(r, c)] as f32))
}

impl App {
    // ------------------------------------------------------------ the steps

    /// Open the workspace, with the survey it was left with.
    pub fn open_coreg(&mut self) {
        // No step runs while labels are being edited.
        if self.editing.is_some() {
            self.finish_editing();
        }
        self.show_coreg = true;
    }

    /// Whether the bench may be changed: nothing runs, and nothing that was cancelled has yet to let go.
    fn coreg_idle(&self) -> bool {
        !self.jobs.busy() && !self.jobs.stopping() && self.coreg.running.is_none()
    }

    /// Open a survey, asking first if work on the one that is open would be lost.
    pub(super) fn choose_survey(&mut self, source: survey::Source) {
        let source = Arc::new(source);
        if self.coreg.bench.as_ref().is_some_and(|b| b.unsaved) {
            self.coreg.waiting = Some(source);
            self.confirm = Some(super::ux::Confirm::ReplaceSurvey);
        } else {
            self.take_survey(source);
        }
    }

    pub(super) fn take_survey(&mut self, source: Arc<survey::Source>) {
        self.coreg.open(&source);
        // Where the project says how the scans stand, that is where a registration starts.
        self.coreg.from_here = source.has_priors();
        self.survey_source = Some(source);
        self.read_scans();
    }

    /// Where scans are kept as they were prepared, if they are to be.
    fn kept(&self) -> Option<Kept> {
        let s = &self.params.survey;
        // The tests of the window leave the user's folder alone.
        (s.keep_prepared && !cfg!(test)).then(|| Kept::of_user((s.kept_gb.max(0.0) * 1e9) as u64))?
    }

    fn read_scans(&mut self) {
        self.coreg.kept_size = None;
        let budget = self.viewer.settings.budget;
        let kept = self.kept();
        let Some(b) = &mut self.coreg.bench else { return };
        b.kept = kept;
        let work = b.load(&self.params.survey.config, &self.coreg.targets, budget);
        let name = format!("Reading {}", b.label);
        if self.coreg.then_register {
            self.coreg.next.push_back(Step::Register);
        }
        self.coreg_push(name, work);
    }

    fn coreg_push(&mut self, name: String, work: impl FnOnce() -> crate::ops::OpResult + Send + 'static) {
        self.coreg.running = Some((name.clone(), false));
        self.jobs.push(name, work);
    }

    /// Queue what a bench made of a step, or say why it made nothing.
    fn coreg_try<W: FnOnce() -> crate::ops::OpResult + Send + 'static>(&mut self, name: &str, work: Result<W, String>) {
        match work {
            Ok(work) => self.coreg_push(name.to_string(), work),
            Err(e) => self.note(true, e),
        }
    }

    /// Lines for the messages from the thread of a step; each is also a place where a cancelled step stops.
    fn coreg_log(&self) -> impl Fn(&str) + Send + Sync + 'static {
        let progress = self.progress.clone();
        move |line: &str| {
            sylva_rs::util::progress::check();
            progress.lock().unwrap_or_else(|e| e.into_inner()).push(line.to_string());
        }
    }

    pub(super) fn coreg_step(&mut self, step: Step) {
        let log = self.coreg_log();
        let (cfg, from_here, targets) = (self.params.survey.config.clone(), self.coreg.from_here, self.coreg.targets.clone());
        let kept = self.kept();
        let Some(b) = &mut self.coreg.bench else { return };
        match step {
            Step::Detect => {
                b.kept = kept;
                let work = b.detect(&cfg, &targets);
                self.coreg.sheet = Sheet::Targets;
                self.coreg_push("Looking for targets".into(), work);
            }
            Step::Register => {
                let work = b.register(&cfg, from_here, log);
                self.coreg.sheet = Sheet::Pairs;
                self.coreg_try("Registering the scans", work);
            }
        }
    }

    /// Take up what a running step has said since the last frame, and see
    /// that a step that was dropped from the queue is not waited for.
    pub(super) fn coreg_live(&mut self, ctx: &egui::Context) {
        if self.coreg.running.is_none() {
            return;
        }
        if !self.jobs.busy() {
            self.coreg_stopped(None);
            return;
        }
        if let Some(b) = &mut self.coreg.bench {
            b.take_live();
        }
        if self.show_coreg {
            ctx.request_repaint_after(std::time::Duration::from_millis(33));
        }
    }

    /// A step of the bench ended without a result: `name` says which, None that whichever was waited for is gone.
    pub(super) fn coreg_stopped(&mut self, name: Option<&str>) {
        if self.coreg.running.as_ref().is_some_and(|(r, _)| name.is_none_or(|n| n == r)) {
            self.coreg.running = None;
            self.coreg.next.clear();
            if let Some(b) = &mut self.coreg.bench {
                b.abandon_step();
            }
        }
    }

    /// A step of the bench is done.
    pub(super) fn coreg_done(&mut self, done: Done) {
        self.coreg.running = None;
        if let Some(b) = self.coreg.bench.as_mut().filter(|b| b.session == done.session) {
            b.finish_step(done.what);
            self.coreg.refit();
        }
        if let Some(step) = self.coreg.next.pop_front() {
            self.coreg_step(step);
        }
    }

    /// The step called `name` made layers: if it was the merge of the bench, the work is done and the layers are shown.
    pub(super) fn coreg_merged(&mut self, name: &str) {
        if self.coreg.running.as_ref().is_some_and(|(r, last)| *last && r == name) {
            self.coreg.running = None;
            if let Some(b) = &mut self.coreg.bench {
                b.unsaved = false;
            }
            self.show_coreg = false;
        }
    }

    fn merge_bench(&mut self) {
        let log = self.coreg_log();
        let Some(b) = &self.coreg.bench else { return };
        match b.merge(&self.params.survey, log) {
            Ok(work) => {
                let name = format!("Merging {}", b.label);
                self.coreg.running = Some((name.clone(), true));
                self.jobs.push(name, work);
            }
            Err(e) => self.note(true, e),
        }
    }

    fn coreg_undo(&mut self, back: bool) {
        if !self.coreg_idle() {
            return;
        }
        if let Some(b) = &mut self.coreg.bench {
            if back { b.undo() } else { b.redo() }
        }
    }

    /// Say what a change of the bench came to.
    fn coreg_said(&mut self, said: Result<String, String>) {
        match said {
            Ok(text) => self.note(false, text),
            Err(text) => self.note(true, text),
        }
    }

    /// Open the workspace for a picture of it: "coreg", "coreg-ties", "coreg-slice", "coreg-targets" or "coreg-start".
    pub(super) fn show_bench(&mut self, what: &str) {
        self.open_coreg();
        if what == "coreg-start" {
            return;
        }
        self.coreg.targets.on_load = true;
        self.coreg.then_register = what != "coreg-ties";
        match what {
            "coreg-ties" => (self.coreg.tool, self.coreg.split) = (Tool::Tie, true),
            "coreg-targets" => (self.coreg.paint, self.coreg.sheet) = (Paint::Strength, Sheet::Targets),
            "coreg-slice" => {
                (self.coreg.paint, self.coreg.slice.axis) = (Paint::Hand, Some(2));
                self.coreg.panes.iter_mut().for_each(|p| p.camera.top());
            }
            _ => {}
        }
        self.choose_survey(survey::synthetic_with_targets(5, 3));
    }

    // --------------------------------------------------------- the interface

    /// The bar over the view: the tool in hand, how the points are shown, undo, and the way out.
    pub(super) fn coreg_bar(&mut self, ui: &mut egui::Ui) {
        let idle = self.coreg_idle();
        let mut undo = None;
        ui.horizontal_wrapped(|ui| {
            if ui.button("Back to layers").on_hover_text("Back to the layers. The survey stays as it is, to come back to").clicked() {
                self.show_coreg = false;
            }
            ui.separator();
            let ws = &mut self.coreg;
            let open = ws.bench.is_some();
            ui.add_enabled_ui(open, |ui| {
                if ui.selectable_label(ws.tool == Tool::Move, "Move").on_hover_text("Turn the view, and move the scan in hand by its handles (G)").clicked() {
                    ws.tool = Tool::Move;
                }
                if ui.selectable_label(ws.tool == Tool::Tie, "Tie points").on_hover_text("Click the same place in two scans to tie them together (P)").clicked() {
                    (ws.tool, ws.split) = (Tool::Tie, true);
                }
                ui.checkbox(&mut ws.split, "Two views").on_hover_text("The scans aligned to on the left, the scan in hand on the right (V)");
                if ws.split {
                    let names: Vec<String> = ws.bench.iter().flat_map(|b| b.scans.iter().map(|s| s.name.clone())).collect();
                    let active = ws.bench.as_ref().map_or(0, |b| b.active);
                    let mut left = ws.left.filter(|k| *k != active);
                    egui::ComboBox::from_id_salt("left view").selected_text(left.and_then(|k| names.get(k)).map_or("Placed scans", |s| s)).show_ui(ui, |ui| {
                        ui.selectable_value(&mut left, None, "Placed scans");
                        for (k, name) in names.iter().enumerate().filter(|(k, _)| *k != active) {
                            ui.selectable_value(&mut left, Some(k), name);
                        }
                    }).response.on_hover_text("What the left view shows");
                    if left != ws.left {
                        ws.left = left;
                        ws.fit_view();
                    }
                    ui.checkbox(&mut ws.linked, "Together").on_hover_text("The two views turn together. Of use once the scan is roughly in place");
                }
                ui.separator();
                egui::ComboBox::from_id_salt("paint").selected_text(match ws.paint { Paint::Scan => "By scan", Paint::Hand => "Scan in hand", Paint::Strength => "By reflectance", Paint::Height => "By height" }).show_ui(ui, |ui| {
                    ui.selectable_value(&mut ws.paint, Paint::Scan, "By scan");
                    ui.selectable_value(&mut ws.paint, Paint::Hand, "Scan in hand").on_hover_text("The scan in hand against all the others");
                    ui.selectable_value(&mut ws.paint, Paint::Strength, "By reflectance").on_hover_text("Or by amplitude or intensity, whichever the scan carries: reflectors stand out");
                    ui.selectable_value(&mut ws.paint, Paint::Height, "By height");
                }).response.on_hover_text("What the points are coloured by");
                let before = ws.slice.axis;
                egui::ComboBox::from_id_salt("slice").selected_text(match ws.slice.axis { None => "Everything", Some(2) => "Level slice", Some(0) => "Slice across x", _ => "Slice across y" }).show_ui(ui, |ui| {
                    ui.selectable_value(&mut ws.slice.axis, None, "Everything");
                    ui.selectable_value(&mut ws.slice.axis, Some(2), "Level slice").on_hover_text("Seen from above, the stems of scans that are aligned make one circle each");
                    ui.selectable_value(&mut ws.slice.axis, Some(0), "Slice across x");
                    ui.selectable_value(&mut ws.slice.axis, Some(1), "Slice across y");
                }).response.on_hover_text("Draw only a slab of the scene");
                if let Some(axis) = ws.slice.axis {
                    if before != ws.slice.axis {
                        // Through the scanner of the scan in hand.
                        ws.slice.at = ws.bench.as_ref().and_then(|b| b.active_pose()).map_or(0.0, |(p, _)| p[axis]);
                    }
                    ui.add(egui::DragValue::new(&mut ws.slice.at).speed(0.02).prefix("at ").suffix(" m").max_decimals(2));
                    ui.add(egui::DragValue::new(&mut ws.slice.thickness).range(0.01..=50.0).speed(0.01).prefix("thick ").suffix(" m").max_decimals(2));
                }
                ui.menu_button("Show", |ui| {
                    ui.checkbox(&mut ws.show_names, "Scanner positions");
                    ui.checkbox(&mut ws.show_links, "Pairs of scans");
                    ui.checkbox(&mut ws.show_targets, "Targets");
                    let mut ortho = ws.panes[0].camera.ortho;
                    if ui.checkbox(&mut ortho, "No perspective").changed() {
                        for pane in &mut ws.panes {
                            pane.camera.ortho = ortho;
                        }
                    }
                });
                if ui.button("Fit").on_hover_text("See everything (F)").clicked() {
                    ws.fit_view();
                }
                if ui.button("Top").on_hover_text("Look straight down (T)").clicked() {
                    for pane in &mut ws.panes {
                        pane.camera.top();
                    }
                }
                ui.separator();
                let (can_undo, can_redo) = ws.bench.as_ref().map_or((false, false), |b| (b.can_undo(), b.can_redo()));
                if ui.add_enabled(idle && can_undo, egui::Button::new("Undo")).on_hover_text("Ctrl+Z").clicked() {
                    undo = Some(true);
                }
                if ui.add_enabled(idle && can_redo, egui::Button::new("Redo")).on_hover_text("Ctrl+Shift+Z").clicked() {
                    undo = Some(false);
                }
            });
        });
        if let Some(back) = undo {
            self.coreg_undo(back);
        }
    }

    /// Whether prepared scans are kept, how much room they may take up, and how much they do.
    fn kept_settings(&mut self, ui: &mut egui::Ui, idle: bool) {
        let s = &mut self.params.survey;
        ui.checkbox(&mut s.keep_prepared, "Keep the scans as they were prepared").on_hover_text("What is drawn of a scan, its terrain, stems and ICP points, and the targets found in it are kept in the cache folder of the user (about 100 MB a scan), and opened from there the next time. A scan is prepared again if its file changed, or a setting that bears on it");
        if !s.keep_prepared {
            return;
        }
        ui.horizontal(|ui| {
            ui.label("At most");
            ui.add(egui::DragValue::new(&mut self.params.survey.kept_gb).range(1.0..=10_000.0).speed(1.0).max_decimals(0).suffix(" GB")).on_hover_text("When there is more, the scans that were not opened for longest go first");
            let Some(kept) = self.kept() else { return };
            let size = match self.coreg.kept_size {
                Some((at, size)) if at.elapsed().as_secs() < 3 => size,
                _ => kept.size(),
            };
            if !self.coreg.kept_size.is_some_and(|(at, _)| at.elapsed().as_secs() < 3) {
                self.coreg.kept_size = Some((std::time::Instant::now(), size));
            }
            ui.weak(format!("{:.1} GB now", size as f64 / 1e9));
            if ui.add_enabled(idle && size > 0, egui::Button::new("Clear").small()).on_hover_text("Delete all that was kept. The scans themselves are not touched").clicked() {
                kept.clear();
                self.coreg.kept_size = None;
            }
        });
    }

    /// The buttons that choose a survey.
    fn coreg_sources(&mut self, ui: &mut egui::Ui, size: egui::Vec2) {
        let idle = self.coreg_idle();
        let mut chosen: Option<Result<survey::Source, String>> = None;
        ui.add_enabled_ui(idle, |ui| {
            if ui.add_sized(size, egui::Button::new("Project folder…")).on_hover_text("A RiSCAN PRO project or a scanner .PROJ folder, with the levelling, the targets and the scanner poses it records").clicked() {
                if let Some(dir) = rfd::FileDialog::new().pick_folder() {
                    chosen = Some(survey::from_project(&dir));
                }
            }
            if ui.add_sized(size, egui::Button::new("Scan files…")).on_hover_text("One file a scan position, each in its scanner's own frame with the scanner at its origin").clicked() {
                if let Some(paths) = rfd::FileDialog::new().add_filter("Point clouds", &super::CLOUD_EXTENSIONS).pick_files() {
                    chosen = Some(Ok(survey::from_files(&paths)));
                }
            }
            let layers: Vec<_> = self.viewer.layers.iter().filter(|l| l.visible && !l.cloud.is_empty()).map(|l| (l.name.clone(), l.cloud.clone())).collect();
            if ui.add_enabled_ui(layers.len() >= 2, |ui| ui.add_sized(size, egui::Button::new("Visible layers"))).inner.on_hover_text("Align the layers that are shown, from where they stand: the first stays, the others move to it").on_disabled_hover_text("Needs two layers that are shown").clicked() {
                chosen = Some(Ok(survey::from_layers(layers)));
            }
            if ui.add_sized(size, egui::Button::new("Simulated survey")).on_hover_text("Five scans of a simulated plot with spheres and reflectors set out in it, for trying the tool").clicked() {
                chosen = Some(Ok(survey::synthetic_with_targets(5, 3)));
            }
        });
        match chosen {
            Some(Ok(source)) if source.len() < 2 => self.note(true, "a survey is two scans or more".into()),
            Some(Ok(source)) => self.choose_survey(source),
            Some(Err(e)) => self.note(true, e),
            None => {}
        }
    }

    /// The scans, on the left.
    pub(super) fn coreg_scans(&mut self, ui: &mut egui::Ui) {
        ui.heading("Coregistration");
        let Some(b) = &mut self.coreg.bench else {
            ui.weak("No survey is open.");
            return;
        };
        ui.add(egui::Label::new(format!("{}: {} of {} scans placed", b.label, b.n_placed(), b.scans.len())).wrap());
        let idle = !self.jobs.busy() && !self.jobs.stopping();
        let mut go = None;
        let mut take = None;
        ui.horizontal(|ui| {
            if ui.small_button("Show all").clicked() {
                b.scans.iter_mut().for_each(|s| s.visible = true);
                b.touch();
            }
            if ui.small_button("Only in hand").on_hover_text("Hide every scan but the reference and the one in hand").clicked() {
                let (a, r) = (b.active, b.reference);
                b.scans.iter_mut().enumerate().for_each(|(k, s)| s.visible = k == a || k == r);
                b.touch();
            }
        });
        ui.separator();
        for k in 0..b.scans.len() {
            let (active, reference) = (b.active == k, b.reference == k);
            let s = &mut b.scans[k];
            let mut touched = false;
            let r = ui.horizontal(|ui| {
                let (rect, _) = ui.allocate_exact_size(egui::vec2(10.0, 14.0), Sense::hover());
                ui.painter().rect_filled(rect, 2.0, scan_colour(k));
                touched |= ui.checkbox(&mut s.visible, "").on_hover_text("Show the scan").changed();
                let r = ui.add(egui::Button::selectable(active, egui::RichText::new(&s.name).strong()).truncate()).on_hover_text("Take this scan in hand: it is the one that is moved. Double-click to go to it");
                if reference {
                    ui.weak("reference");
                } else {
                    ui.add_enabled_ui(idle, |ui| ui.checkbox(&mut s.locked, "hold")).inner.on_hover_text("Keep the scan where it is: nothing moves it, and the others are aligned to it");
                }
                r
            }).inner;
            if r.clicked() {
                take = Some(k);
            }
            if r.double_clicked() {
                go = Some(transform_points(&s.pose, &[s.pivot])[0]);
            }
            let (mut refer, mut unplace) = (false, false);
            r.context_menu(|ui| {
                if ui.add_enabled(idle && !reference, egui::Button::new("Make it the reference")).on_hover_text("The scan that stays where it is").clicked() {
                    refer = true;
                    ui.close();
                }
                if ui.add_enabled(idle && !reference && s.placed, egui::Button::new("Take it as not placed")).on_hover_text("It is not merged, and nothing is aligned to it").clicked() {
                    unplace = true;
                    ui.close();
                }
            });
            ui.horizontal_wrapped(|ui| {
                ui.add_space(38.0);
                if !s.error.is_empty() {
                    ui.colored_label(ui.visuals().error_fg_color, &s.error);
                } else {
                    let stems = s.features.as_ref().map_or_else(String::new, |f| format!(", {} stems", f.stems.len()));
                    let targets = if s.targets.is_empty() { String::new() } else { format!(", {} targets", s.targets.len()) };
                    let state = if s.placed { "placed" } else { "not placed" };
                    let text = egui::RichText::new(format!("{state}{stems}{targets}")).small();
                    ui.label(if s.placed { text.weak() } else { text.color(HINT) });
                }
            });
            if refer || unplace {
                b.remember();
                if refer {
                    b.scans[k].placed = true;
                    b.reference = k;
                } else {
                    b.scans[k].placed = false;
                }
                touched = true;
            }
            if touched {
                b.touch();
            }
        }
        if let Some(k) = take {
            self.take_scan(k);
        }
        if let Some(p) = go {
            self.coreg.go_to(p);
        }
    }

    /// Take a scan in hand.
    fn take_scan(&mut self, k: usize) {
        if let Some(b) = self.coreg.bench.as_mut().filter(|b| b.active != k && k < b.scans.len()) {
            b.active = k;
            b.touch();
            self.coreg.drag = None;
            if self.coreg.split {
                if let Some((lo, hi)) = self.coreg.extent(1) {
                    self.coreg.panes[1].camera.fit(lo, hi);
                }
            }
        }
    }

    /// What can be done with the scans, on the right.
    pub(super) fn coreg_tools(&mut self, ui: &mut egui::Ui) {
        let idle = self.coreg_idle();
        let open = self.coreg.bench.is_some();
        let part = |title: &'static str, open: bool| egui::CollapsingHeader::new(egui::RichText::new(title).size(15.0).strong()).id_salt(("bench", title)).default_open(open);

        part("1. Survey", !open).show(ui, |ui| {
            ui.checkbox(&mut self.coreg.targets.on_load, "Look for targets as the scans are read").on_hover_text("With the settings under Targets. Spares reading the scans a second time");
            ui.checkbox(&mut self.coreg.then_register, "Register as soon as they are read");
            self.kept_settings(ui, idle);
            if open {
                self.coreg_sources(ui, egui::vec2(ui.available_width(), 24.0));
                if ui.add_enabled(idle, egui::Button::new("Read the scans again")).on_hover_text("After the settings of the reading or of the stems were changed").clicked() {
                    self.read_scans();
                }
            }
        });
        if !open {
            return;
        }

        part("2. Register automatically", true).show(ui, |ui| {
            let p = &mut self.params.survey;
            egui::Grid::new("bench register").num_columns(2).show(ui, |ui| {
                row(ui, "Farthest pair of positions (m)", egui::DragValue::new(&mut p.config.max_pair_distance).range(1.0..=1000.0).speed(0.5));
                row(ui, "Threads (0 = automatic)", egui::DragValue::new(&mut p.config.workers).range(0..=256));
            });
            ui.checkbox(&mut p.config.use_reflectors, "Use the targets where scans share them");
            ui.checkbox(&mut p.config.refine_multiview, "Refine all scans jointly afterwards");
            ui.checkbox(&mut self.coreg.from_here, "Start from where the scans stand now").on_hover_text("A placed scan may then not end far from where it is: for a survey roughly in place already, from the project or by hand. A scan that is not placed is free");
            let mut run = None;
            ui.horizontal(|ui| {
                if ui.add_enabled(idle, egui::Button::new(egui::RichText::new("Register").strong())).on_hover_text("Match the stems, the terrain and the targets of every pair of scans, fit them to each other, and solve all together. The scans move as pairs are found. Those held stay").clicked() {
                    run = Some(true);
                }
                if ui.add_enabled(idle, egui::Button::new("Refine")).on_hover_text("Fit every placed scan to its neighbours at once, from where it stands").clicked() {
                    run = Some(false);
                }
                if ui.small_button("Command").on_hover_text("Copy the sylva command that coregisters these scans with these settings. Settings the command line cannot carry are listed with it").clicked() {
                    self.copy_coreg = true;
                }
            });
            let p = &mut self.params.survey;
            if settings::section(ui, "coreg", |ui| {
                egui::ScrollArea::vertical().max_height(360.0).show(ui, |ui| settings::coreg_config(ui, &mut p.config));
            }) {
                p.config = survey::Settings::default().config;
            }
            match run {
                Some(true) => self.coreg_step(Step::Register),
                Some(false) => {
                    let (cfg, log) = (self.params.survey.config.clone(), self.coreg_log());
                    if let Some(b) = &mut self.coreg.bench {
                        let work = b.refine(&cfg, log);
                        self.coreg_try("Refining the scans", work);
                    }
                }
                None => {}
            }
        });

        part("3. Targets", true).show(ui, |ui| {
            let t = &mut self.coreg.targets;
            ui.checkbox(&mut t.reflectors, "Reflectors").on_hover_text("Small patches that return far more strongly than what is round them");
            ui.add_enabled_ui(t.reflectors, |ui| {
                egui::Grid::new("bench reflectors").num_columns(2).show(ui, |ui| {
                    row(ui, "Least reflectance (dB)", egui::DragValue::new(&mut t.min_reflectance).range(-50.0..=50.0).speed(0.1));
                    row(ui, "Else the brightest (%)", egui::DragValue::new(&mut t.brightest).range(0.0001..=5.0).speed(0.001).max_decimals(4));
                    row(ui, "Widest target (m)", egui::DragValue::new(&mut t.max_extent).range(0.02..=5.0).speed(0.01));
                    row(ui, "Fewest returns", egui::DragValue::new(&mut t.min_points).range(3..=100_000));
                });
            });
            ui.checkbox(&mut t.spheres, "Spheres").on_hover_text("Spheres of one known size, found by their shape");
            ui.add_enabled_ui(t.spheres, |ui| {
                egui::Grid::new("bench spheres").num_columns(2).show(ui, |ui| {
                    let mut diameter = 2000.0 * t.sphere.radius;
                    row(ui, "Sphere diameter (mm)", egui::DragValue::new(&mut diameter).range(20.0..=1000.0).speed(0.5));
                    t.sphere.radius = diameter / 2000.0;
                    row(ui, "Farthest sphere (m)", egui::DragValue::new(&mut t.sphere.max_range).range(1.0..=200.0).speed(0.5));
                    row(ui, "Fewest returns of a sphere", egui::DragValue::new(&mut t.sphere.min_points).range(10..=100_000));
                });
            });
            let mut run = None;
            if ui.add_enabled(idle && (self.coreg.targets.reflectors || self.coreg.targets.spheres), egui::Button::new("Find targets")).on_hover_text("In every point of every scan. They take the place of those found before").clicked() {
                run = Some(0);
            }
            ui.separator();
            let p = &mut self.coreg.placing;
            egui::Grid::new("bench placing").num_columns(2).show(ui, |ui| {
                row(ui, "Targets agree within (m)", egui::DragValue::new(&mut p.tolerance).range(0.001..=1.0).speed(0.001).max_decimals(3));
                row(ui, "Fewest shared targets", egui::DragValue::new(&mut p.min_matches).range(3..=50));
            });
            ui.horizontal(|ui| {
                if ui.add_enabled(idle, egui::Button::new("Place by targets")).on_hover_text("Find which targets are the same from the distances between them, wherever the scans stand, and place the scans on them").clicked() {
                    run = Some(1);
                }
                if ui.add_enabled(idle, egui::Button::new("Tie those that coincide")).on_hover_text("Make tie points of the targets that lie together where the scans stand now").clicked() {
                    run = Some(2);
                }
            });
            match run {
                Some(0) => self.coreg_step(Step::Detect),
                Some(1) => {
                    let p = TargetParams { level: self.coreg.level, ..self.coreg.placing.clone() };
                    if let Some(b) = &mut self.coreg.bench {
                        let work = b.place(&p);
                        self.coreg.sheet = Sheet::Ties;
                        self.coreg_try("Placing the scans by their targets", work);
                    }
                }
                Some(_) => {
                    let near = self.coreg.placing.tolerance;
                    let said = self.coreg.bench.as_mut().map(|b| b.link_near(near)).unwrap_or_default();
                    self.coreg.sheet = Sheet::Ties;
                    self.note(false, said);
                }
                None => {}
            }
        });

        part("4. Move the scan in hand", true).show(ui, |ui| self.coreg_hand(ui, idle));

        part("5. Tie points", true).show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.label("A click takes");
                ui.selectable_value(&mut self.coreg.snap, Snap::Point, "the point");
                ui.selectable_value(&mut self.coreg.snap, Snap::Sphere, "a sphere").on_hover_text("The centre of the sphere clicked on, of the diameter under Targets");
                ui.selectable_value(&mut self.coreg.snap, Snap::Patch, "a reflector").on_hover_text("The middle of the bright patch clicked on");
            });
            ui.checkbox(&mut self.coreg.snap_targets, "Take a target that was found, near the click");
            ui.checkbox(&mut self.coreg.level, "The scans are level").on_hover_text("Turn them only about the vertical. Two tie points then place a scan; otherwise three that are not on one line. Applies to targets too");
            let mut said = None;
            ui.horizontal(|ui| {
                let level = self.coreg.level;
                let Some(b) = &mut self.coreg.bench else { return };
                if ui.add_enabled(idle && !b.active_is_held(), egui::Button::new("Align the scan in hand")).on_hover_text("Onto the placed scans, by the tie points it shares with them (Enter)").clicked() {
                    said = Some(b.align_active(level));
                }
                if ui.add_enabled(idle, egui::Button::new("Adjust all")).on_hover_text("Solve every scan that is not held on all the tie points together").clicked() {
                    said = Some(b.adjust_all(level));
                }
            });
            if let Some(said) = said {
                self.coreg_said(said);
            }
        });

        part("6. Finish", true).show(ui, |ui| {
            let layers = self.coreg.bench.as_ref().is_some_and(|b| b.layers.is_some());
            if !layers {
                egui::Grid::new("bench merge").num_columns(2).show(ui, |ui| {
                    row(ui, "Merged cloud spacing (m, 0 = every point)", egui::DragValue::new(&mut self.params.survey.merged_voxel).range(0.0..=1.0).speed(0.005));
                });
            }
            ui.horizontal(|ui| {
                let (text, tip) = if layers { ("Make layers of them", "The layers that were moved, as new layers") } else { ("Merge into a layer", "The placed scans as one layer, coloured by scan, with the scanner positions, the pairs and the report") };
                if ui.add_enabled(idle, egui::Button::new(egui::RichText::new(text).strong())).on_hover_text(tip).clicked() {
                    self.merge_bench();
                }
                if ui.add_enabled(idle && !layers, egui::Button::new("Save transforms…")).on_hover_text("transforms.json, report.txt and one matrix a placed scan, as the coreg command writes them").on_disabled_hover_text("For scans, not layers").clicked() {
                    if let Some(dir) = rfd::FileDialog::new().pick_folder() {
                        let said = self.coreg.bench.as_ref().map_or(Err("no survey is open".into()), |b| b.survey().and_then(|s| survey::save(&s, &dir)));
                        if let (Ok(_), Some(b)) = (&said, &mut self.coreg.bench) {
                            b.unsaved = false;
                        }
                        self.coreg_said(said);
                    }
                }
            });
        });
    }

    /// Where the scan in hand stands, how well it lies on the others, and the fit from there.
    fn coreg_hand(&mut self, ui: &mut egui::Ui, idle: bool) {
        // Measured only while nothing runs: a step being stopped would stop this too.
        if let (true, Some(b)) = (idle, &mut self.coreg.bench) {
            if self.coreg.fitted != b.version {
                self.coreg.fit = b.fit();
                self.coreg.fitted = b.version;
            }
        }
        let Some(b) = &mut self.coreg.bench else { return };
        let Some(name) = b.scans.get(b.active).map(|s| s.name.clone()) else { return };
        ui.horizontal(|ui| {
            let (rect, _) = ui.allocate_exact_size(egui::vec2(10.0, 14.0), Sense::hover());
            ui.painter().rect_filled(rect, 2.0, scan_colour(b.active));
            ui.strong(name);
        });
        let held = b.active_is_held();
        if held {
            ui.colored_label(HINT, if b.active == b.reference { "It is the reference, which stays. Take another scan in hand in the list on the left." } else { "It is held." });
        }
        let Some((mut at, mut angles)) = b.active_pose() else { return };
        let mut set = false;
        let mut began = false;
        ui.add_enabled_ui(idle && !held, |ui| {
            egui::Grid::new("bench pose").num_columns(4).show(ui, |ui| {
                let mut field = |ui: &mut egui::Ui, v: &mut f64, speed: f64, suffix: &str| {
                    // Of one width: a panel that grew with the digits would shift the view under a drag.
                    let r = ui.add_sized([68.0, 18.0], egui::DragValue::new(v).speed(speed).suffix(suffix).fixed_decimals(3).update_while_editing(false));
                    set |= r.changed();
                    began |= r.drag_started() || (r.changed() && !r.dragged());
                };
                ui.label("x, y, z");
                at.iter_mut().for_each(|v| field(ui, v, 0.01, " m"));
                ui.end_row();
                ui.label("Roll, pitch, heading");
                angles.iter_mut().for_each(|v| field(ui, v, 0.05, "°"));
                ui.end_row();
            });
        });
        if began {
            b.remember();
        }
        if set {
            let pose = b.pose_of(at, angles);
            b.set_active(pose);
        }
        ui.horizontal(|ui| {
            ui.label("A key moves");
            ui.add(egui::DragValue::new(&mut self.coreg.step[0]).range(0.001..=10.0).speed(0.005).suffix(" m").max_decimals(3)).on_hover_text("Arrows along the ground as the view lies, Page up and Page down in height. Shift: a tenth of it");
            ui.label("turns");
            ui.add(egui::DragValue::new(&mut self.coreg.step[1]).range(0.001..=90.0).speed(0.05).suffix("°").max_decimals(3)).on_hover_text("Q and E about the vertical. Shift: a tenth of it");
        });
        match self.coreg.fit {
            Some(f) => {
                let good = Color32::from_rgb(110, 210, 110);
                let colour = if f.overlap > 0.4 { good } else if f.overlap > 0.2 { TIE } else { Color32::from_rgb(240, 130, 110) };
                let at = if f.median.is_finite() { format!(", median {:.0} mm", 1000.0 * f.median) } else { String::new() };
                ui.add(egui::ProgressBar::new(f.overlap as f32).fill(colour.gamma_multiply(0.6)).text(format!("{:.0} % on the others{at}", 100.0 * f.overlap))).on_hover_text(format!("Share of the scan's points above the ground with a point of another placed scan within {:.0} cm, and the median distance of those. It rises as the scan falls into place; how high depends on how much the scans share", 100.0 * Gauge::REACH));
            }
            None => {
                ui.weak("No other placed scan is shown to compare with.");
            }
        }
        let mut go = false;
        ui.horizontal(|ui| {
            go = ui.add_enabled(idle && !held, egui::Button::new("Fit from here")).on_hover_text("Let the scan settle onto the scans round it by ICP, from where it stands (I)").clicked();
            ui.add(egui::DragValue::new(&mut self.coreg.reach).range(0.05..=10.0).speed(0.05).prefix("within ").suffix(" m").max_decimals(2)).on_hover_text("How far off the scan may be now. Larger finds its way from farther, and to a wrong place more easily");
        });
        if go {
            self.fit_in_hand();
        }
    }

    fn fit_in_hand(&mut self) {
        let (cfg, reach) = (self.params.survey.config.clone(), self.coreg.reach);
        if let Some(b) = &mut self.coreg.bench {
            let work = b.fit_active(&cfg, reach);
            self.coreg_try("Fitting the scan in hand", work);
        }
    }

    /// The tables under the view.
    pub(super) fn coreg_sheet(&mut self, ui: &mut egui::Ui) {
        let idle = self.coreg_idle();
        let ws = &mut self.coreg;
        let Some(b) = &mut ws.bench else { return };
        ui.horizontal(|ui| {
            ui.selectable_value(&mut ws.sheet, Sheet::Ties, format!("Tie points ({})", b.ties.len()));
            ui.selectable_value(&mut ws.sheet, Sheet::Targets, format!("Targets ({})", b.scans.iter().map(|s| s.targets.len()).sum::<usize>()));
            ui.selectable_value(&mut ws.sheet, Sheet::Pairs, format!("Pairs ({})", b.links.len()));
            ui.separator();
            match ws.sheet {
                Sheet::Ties => {
                    if let Some(rms) = b.tie_rms() {
                        ui.label(format!("RMS {:.1} mm", 1000.0 * rms)).on_hover_text("Of the distances of the observations from their mean, over the tie points in use, where the scans stand now");
                    }
                    if ui.add_enabled(idle && !b.ties.is_empty(), egui::Button::new("Delete all").small()).clicked() {
                        b.remember();
                        b.ties.clear();
                        ws.adding = None;
                        b.touch();
                    }
                }
                Sheet::Pairs => {
                    ui.weak(format!("{} accepted", b.links.iter().filter(|l| l.accepted).count()));
                }
                Sheet::Targets => {}
            }
        });
        let mut go: Option<Point> = None;
        let place = |b: &Bench, k: usize, p: Point| transform_points(&b.scans[k].pose, &[p])[0];
        egui::ScrollArea::both().auto_shrink(false).show(ui, |ui| match ws.sheet {
            Sheet::Ties => {
                if b.ties.is_empty() {
                    ui.weak("None yet. With the Tie points tool, click a place in one view and the same place in the other; or find targets, and place the scans by them.");
                    return;
                }
                let residuals = b.residuals();
                let worst = b.tie_rms().unwrap_or(f64::INFINITY);
                let (mut delete, mut toggle) = (None, None);
                egui::Grid::new("bench ties").striped(true).num_columns(4).show(ui, |ui| {
                    for (i, t) in b.ties.iter().enumerate() {
                        let mut used = t.used;
                        if ui.add_enabled(idle, egui::Checkbox::new(&mut used, &t.name)).on_hover_text("Use it").changed() {
                            toggle = Some(i);
                        }
                        ui.horizontal(|ui| {
                            for ((k, p), r) in t.seen.iter().zip(&residuals[i]) {
                                let text = if r.is_finite() { format!("{} {:.1} mm", b.scans[*k].name, 1000.0 * r) } else { b.scans[*k].name.clone() };
                                let far = t.used && *r > 0.01 && *r > 2.0 * worst;
                                let text = egui::RichText::new(text).color(if far { Color32::from_rgb(240, 130, 110) } else { scan_colour(*k) });
                                if ui.link(text).on_hover_text("Its distance from the mean of the observations of this tie point. Click to go there").clicked() {
                                    go = Some(place(b, *k, *p));
                                }
                            }
                        });
                        let on = ws.adding == Some(i);
                        if ui.add_enabled(idle, egui::Button::selectable(on, "Add or replace").small()).on_hover_text("The next pick is the place of this tie point in the scan it falls on").clicked() {
                            ws.adding = (!on).then_some(i);
                            ws.tool = Tool::Tie;
                            b.pending = None;
                        }
                        if ui.add_enabled(idle, egui::Button::new("Delete").small()).clicked() {
                            delete = Some(i);
                        }
                        ui.end_row();
                    }
                });
                if toggle.is_some() || delete.is_some() {
                    b.remember();
                    if let Some(t) = toggle.and_then(|i| b.ties.get_mut(i)) {
                        t.used = !t.used;
                    }
                    if let Some(i) = delete {
                        b.ties.remove(i);
                        ws.adding = None;
                    }
                    b.touch();
                }
            }
            Sheet::Targets => {
                if b.scans.iter().all(|s| s.targets.is_empty()) {
                    ui.weak("None. Find targets looks for reflectors and spheres in every scan.");
                    return;
                }
                let mut changed = false;
                egui::Grid::new("bench targets").striped(true).num_columns(4).show(ui, |ui| {
                    for k in 0..b.scans.len() {
                        for t in 0..b.scans[k].targets.len() {
                            let at = place(b, k, b.scans[k].targets[t].at);
                            let name = b.scans[k].name.clone();
                            let target = &mut b.scans[k].targets[t];
                            changed |= ui.add_enabled(idle, egui::Checkbox::without_text(&mut target.used)).on_hover_text("Use it in the registration").changed();
                            if ui.link(egui::RichText::new(name).color(scan_colour(k))).on_hover_text("Go to it").clicked() {
                                go = Some(at);
                            }
                            ui.label(target.kind.name());
                            ui.label(&target.about);
                            ui.end_row();
                        }
                    }
                });
                if changed {
                    b.touch();
                }
            }
            Sheet::Pairs => {
                if b.links.is_empty() {
                    ui.weak("None. Register tries the scans pair by pair, and lists here what came of each.");
                    return;
                }
                egui::Grid::new("bench pairs").striped(true).num_columns(4).show(ui, |ui| {
                    for l in &b.links {
                        ui.label(egui::RichText::new(if l.accepted { "accepted" } else { "refused" }).color(if l.accepted { Color32::from_rgb(110, 210, 110) } else { Color32::from_rgb(240, 130, 110) }));
                        ui.label(format!("{} to {}", b.scans[l.i].name, b.scans[l.j].name));
                        ui.label(if l.fitness.is_finite() && l.rmse.is_finite() { format!("fitness {:.2}, RMSE {:.1} mm", l.fitness, 1000.0 * l.rmse) } else { String::new() });
                        ui.label(&l.reason);
                        ui.end_row();
                    }
                });
            }
        });
        if let Some(p) = go {
            ws.go_to(p);
        }
    }

    // --------------------------------------------------------------- the view

    fn coreg_keys(&mut self, ui: &egui::Ui) {
        if ui.ctx().text_edit_focused() || self.confirm.is_some() {
            return;
        }
        let idle = self.coreg_idle();
        let (undo, redo) = ui.input_mut(|i| {
            use egui::{KeyboardShortcut as S, Modifiers as M};
            let redo = i.consume_shortcut(&S::new(M::COMMAND | M::SHIFT, Key::Z)) || i.consume_shortcut(&S::new(M::COMMAND, Key::Y));
            (!redo && i.consume_shortcut(&S::new(M::COMMAND, Key::Z)), redo)
        });
        if undo || redo {
            self.coreg_undo(undo);
        }
        let pressed = |key: Key| ui.input(|i| i.key_pressed(key) && !i.modifiers.command);
        let ws = &mut self.coreg;
        let Some(b) = &mut ws.bench else { return };
        if pressed(Key::G) {
            ws.tool = Tool::Move;
        }
        if pressed(Key::P) {
            (ws.tool, ws.split) = (Tool::Tie, true);
        }
        if pressed(Key::V) {
            ws.split = !ws.split;
        }
        if pressed(Key::Escape) {
            if b.pending.take().is_none() && ws.adding.take().is_none() {
                ws.tool = Tool::Move;
            }
            b.touch();
        }
        // The next scan that is not held, or the one before.
        let turn = if pressed(Key::N) { 1 } else if pressed(Key::B) { b.scans.len().saturating_sub(1) } else { 0 };
        let mut take = None;
        if turn > 0 {
            let n = b.scans.len();
            take = (1..=n).map(|s| (b.active + s * turn) % n).find(|&k| k != b.reference && !b.scans[k].locked);
        }
        // How the scan is moved: along the ground as the view lies, to the nearest axis of the world.
        let fine = ui.input(|i| i.modifiers.shift);
        let [metres, degrees] = ws.step.map(|s| if fine { 0.1 * s } else { s });
        let (right, _, _) = ws.panes[0].camera.axes();
        let right = if right[0].abs() >= right[1].abs() { X * f64::from(right[0].signum()) } else { Y * f64::from(right[1].signum()) };
        let ahead = Z.cross(&right);
        let mut by: Option<Mat4> = None;
        for (key, way) in [(Key::ArrowLeft, -right), (Key::ArrowRight, right), (Key::ArrowUp, ahead), (Key::ArrowDown, -ahead), (Key::PageUp, Z), (Key::PageDown, -Z)] {
            if pressed(key) {
                by = Some(shift((way * metres).into()));
            }
        }
        if let Some((centre, _)) = b.active_pose() {
            for (key, sign) in [(Key::Q, 1.0), (Key::E, -1.0)] {
                if pressed(key) {
                    by = Some(turn_about(centre, Z.into(), sign * degrees.to_radians()));
                }
            }
        }
        if let Some(by) = by.filter(|_| idle && !b.active_is_held()) {
            b.remember();
            b.move_active(&by);
        }
        let mut said = None;
        if pressed(Key::Enter) && idle && !b.active_is_held() {
            said = Some(b.align_active(ws.level));
        }
        if pressed(Key::F) {
            ws.fit_view();
        }
        if pressed(Key::T) {
            ws.panes.iter_mut().for_each(|p| p.camera.top());
        }
        if let Some(k) = take {
            self.take_scan(k);
        }
        if let Some(said) = said {
            self.coreg_said(said);
        }
        if pressed(Key::I) && idle {
            self.fit_in_hand();
        }
    }

    pub(super) fn coreg_view(&mut self, ui: &mut egui::Ui) {
        let rect = ui.available_rect_before_wrap();
        self.view_rect = rect;
        if self.coreg.bench.is_none() {
            let [r, g, b] = self.viewer.settings.background;
            ui.painter().rect_filled(rect, 0.0, Color32::from_rgb(r, g, b));
            let column = Rect::from_center_size(rect.center(), egui::vec2(380.0, 300.0));
            ui.scope_builder(egui::UiBuilder::new().max_rect(column).layout(egui::Layout::top_down(egui::Align::Center)), |ui| {
                ui.label(egui::RichText::new("Bring the scans of a survey together").size(22.0).strong());
                ui.label("Automatically from their stems, terrain and targets; by tie points; or by hand.");
                ui.add_space(14.0);
                self.coreg_sources(ui, egui::vec2(300.0, 32.0));
            });
            self.alert_banner(ui.ctx(), rect);
            return;
        }
        self.coreg_keys(ui);
        if self.coreg.unfitted && self.coreg.bench.as_ref().is_some_and(|b| b.scans.iter().any(|s| s.bounds.is_some())) {
            self.coreg.fit_view();
            // Until every scan has come in.
            self.coreg.unfitted = self.coreg.running.is_some();
        }
        let n = if self.coreg.split { 2 } else { 1 };
        let gap = 3.0;
        let width = (rect.width() - gap * (n - 1) as f32) / n as f32;
        for k in 0..n {
            let at = Rect::from_min_size(rect.min + egui::vec2(k as f32 * (width + gap), 0.0), egui::vec2(width.max(1.0), rect.height().max(1.0)));
            self.coreg_pane(ui, k, at);
        }
        let painter = ui.painter_at(rect);
        self.busy_chip(&painter, rect);
        self.alert_banner(ui.ctx(), rect);
    }

    fn coreg_pane(&mut self, ui: &mut egui::Ui, pane: usize, rect: Rect) {
        let idle = self.coreg_idle();
        let response = ui.interact(rect, ui.scope_id().with(("bench view", pane)), Sense::click_and_drag());
        let ws = &mut self.coreg;
        ws.panes[pane].rect = Some(rect);
        let (pointer, fine) = (ui.input(|i| i.pointer.latest_pos()), ui.input(|i| i.modifiers.shift));

        // The handles of the scan in hand come first, then the camera.
        let handles = idle && (!ws.split || pane == 0);
        if ws.drag.is_none() && handles {
            ws.hover = pointer.filter(|p| response.hovered() && rect.contains(*p)).and_then(|p| ws.handles(pane, rect)?.at(p));
            if response.drag_started_by(egui::PointerButton::Primary) {
                let from = ui.input(|i| i.pointer.press_origin()).or(pointer);
                let taken = from.and_then(|p| {
                    let h = ws.handles(pane, rect)?;
                    let handle = h.at(p)?;
                    Some((handle, h.along(handle, p)?))
                });
                if let (Some((handle, last)), Some(b)) = (taken, &mut ws.bench) {
                    if let Some((centre, _)) = b.active_pose() {
                        b.remember();
                        ws.drag = Some(Drag { handle, pose: b.scans[b.active].pose, centre, last, gone: [0.0; 3] });
                    }
                }
            }
        }
        if ws.drag.is_some() && handles {
            match pointer.filter(|_| response.dragged_by(egui::PointerButton::Primary)) {
                Some(p) => ws.drag_to(pane, rect, p, fine),
                None => ws.drag = None,
            }
        } else {
            let d = response.drag_delta();
            let before = ws.panes[pane].camera.clone();
            let cam = &mut ws.panes[pane].camera;
            if response.dragged_by(egui::PointerButton::Primary) && !fine {
                cam.orbit(d.x, d.y);
            } else if response.dragged() {
                cam.pan(d.x, d.y, rect.height());
            }
            if response.hovered() {
                let (scroll, pinch) = ui.input(|i| (i.smooth_scroll_delta.y, i.zoom_delta()));
                if scroll != 0.0 || pinch != 1.0 {
                    cam.zoom((-scroll * 0.0025).exp() / pinch);
                }
            }
            if ws.linked && ws.split && before != ws.panes[pane].camera {
                ws.panes[1 - pane].camera = ws.panes[pane].camera.clone();
            }
        }
        let clicked = response.clicked().then(|| response.interact_pointer_pos()).flatten();
        if let Some(pos) = clicked {
            if ws.tool == Tool::Tie {
                if idle {
                    let said = ws.pick(pane, rect, pos);
                    match said {
                        Ok(text) => self.note(false, text),
                        // A miss is said in the status bar, and stops nothing.
                        Err(text) => self.note(false, format!("Nothing picked: {text}")),
                    }
                }
            } else if let Some((k, p)) = ws.point_at(pane, rect, pos) {
                let at = ws.bench.as_ref().map(|b| transform_points(&b.scans[k].pose, &[p])[0]);
                if let Some(at) = at {
                    ws.panes[pane].camera.target = ws.local(at);
                }
            }
        }
        if response.double_clicked() && self.coreg.tool == Tool::Move {
            if let Some((k, _)) = response.interact_pointer_pos().and_then(|p| self.coreg.point_at(pane, rect, p)) {
                self.take_scan(k);
            }
        }
        self.coreg_draw(ui, pane, rect);
        let painter = ui.painter_at(rect);
        self.coreg_overlays(&painter, pane, rect, idle);
    }

    /// Draw a view if anything it is made from changed, and show it.
    fn coreg_draw(&mut self, ui: &egui::Ui, pane: usize, rect: Rect) {
        let ppp = ui.ctx().pixels_per_point();
        let size = [rect.width(), rect.height()].map(|v| (v * ppp).round().max(1.0) as u32);
        let (device, queue) = (&self.device, &self.viewer.renderer);
        let ws = &mut self.coreg;
        for p in &mut ws.panes {
            if p.renderer.is_none() {
                let Some(main) = queue else { return };
                p.renderer = Some(Renderer::new(device.clone(), main.queue().clone()));
            }
        }
        ws.upload();
        // Space takes the scan in hand away while it is down: what moves is what does not fit.
        let blink = !ui.ctx().text_edit_focused() && ui.input(|i| i.key_down(Key::Space));
        let hidden = ws.bench.as_ref().filter(|_| blink).map(|b| b.active);
        let shown = ws.shown(pane, hidden);
        if ws.bench.is_none() {
            return;
        }
        // Out of its place while the scene borrows the rest.
        let mut renderer = ws.panes[pane].renderer.take();
        let Some(b) = &ws.bench else { return };
        let clouds: Vec<(usize, &GpuCloud)> = shown.iter().filter_map(|&k| ws.gpu[k].as_ref().map(|u| (k, &u.cloud))).collect();
        let total: usize = clouds.iter().map(|(_, c)| c.len()).sum();
        let p = &ws.panes[pane];
        let moving_now = p.drawn.as_ref().is_some_and(|d| d.camera != p.camera) || ws.drag.is_some();
        let moved = if moving_now { Some(std::time::Instant::now()) } else { p.moved.filter(|t| t.elapsed() < REST) };
        let fraction = if moved.is_some() { self.pace.fraction(total) } else { 1.0 };
        let s = &self.viewer.settings;
        let now = Drawn { camera: p.camera.clone(), version: b.version, size, slice: ws.slice, shown, paint: ws.paint, active: b.active, thinned: fraction < 1.0, look: (s.point_size, s.edl, s.edl_strength, s.background) };
        if p.drawn.as_ref() != Some(&now) {
            let start = std::time::Instant::now();
            let scene = Scene {
                view: p.camera.view(size[0] as f32 / size[1] as f32),
                span: p.camera.span(),
                point_size: s.point_size,
                edl_strength: if s.edl { s.edl_strength } else { 0.0 },
                edl_radius: (s.point_size * 0.5).max(1.0),
                background: s.background.map(|v| v as f32 / 255.0),
                clouds: clouds.iter().map(|(k, c)| (*c, fraction, columns(&ws.model(&b.scans[*k].pose)))).collect(),
                lines: Vec::new(),
                meshes: Vec::new(),
                section: ws.clip(),
            };
            if let Some(r) = &mut renderer {
                r.resize(size);
                r.render(&scene);
                if moved.is_some() && total > super::Pace::MIN && r.finish(std::time::Duration::from_millis(250)) {
                    self.pace.timed((fraction as f64 * total as f64) as usize, fraction < 1.0, start.elapsed().as_secs_f64());
                }
            }
            ws.panes[pane].drawn = Some(now);
        }
        ws.panes[pane].renderer = renderer;
        ws.panes[pane].moved = moved;
        if moved.is_some() {
            ui.ctx().request_repaint_after(REST + std::time::Duration::from_millis(5));
        }
        let p = &mut ws.panes[pane];
        if let Some((renderer, output)) = p.renderer.as_ref().and_then(|r| Some((r, r.output()?))) {
            let mut er = self.egui_renderer.write();
            match &mut p.texture {
                Some((id, registered)) if *registered != renderer.size() => {
                    er.update_egui_texture_from_wgpu_texture(device, output, eframe::wgpu::FilterMode::Nearest, *id);
                    *registered = renderer.size();
                }
                Some(_) => {}
                None => p.texture = Some((er.register_native_texture(device, output, eframe::wgpu::FilterMode::Nearest), renderer.size())),
            }
        }
        if let Some((id, _)) = p.texture {
            ui.painter_at(rect).image(id, rect, Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)), Color32::WHITE);
        }
    }

    /// Marks over a view: the scanners, the pairs, the targets, the tie points and the handles.
    fn coreg_overlays(&self, painter: &egui::Painter, pane: usize, rect: Rect, idle: bool) {
        let ws = &self.coreg;
        let Some(b) = &ws.bench else { return };
        let camera = &ws.panes[pane].camera;
        let shown = ws.shown(pane, None);
        let screen = |p: Point| camera.to_screen(ws.local(p), [rect.width(), rect.height()]).map(|(px, _)| rect.min + egui::vec2(px[0], px[1]));
        let world = |k: usize, p: Point| transform_points(&b.scans[k].pose, &[p])[0];
        let edge = Stroke::new(3.0, Color32::from_black_alpha(160));
        let line = |a: Pos2, z: Pos2, stroke: Stroke| {
            painter.line_segment([a, z], Stroke::new(stroke.width + 1.5, Color32::from_black_alpha(140)));
            painter.line_segment([a, z], stroke);
        };

        let scanner = |k: usize| screen(world(k, b.scans[k].pivot));
        if ws.show_links && !ws.split {
            for l in b.links.iter().filter(|l| b.scans[l.i].placed && b.scans[l.j].placed && shown.contains(&l.i) && shown.contains(&l.j)) {
                if let (Some(p), Some(q)) = (scanner(l.i), scanner(l.j)) {
                    if l.accepted {
                        line(p, q, Stroke::new(1.5, Color32::from_rgb(110, 210, 110)));
                    } else {
                        painter.line_segment([p, q], Stroke::new(1.0, Color32::from_rgba_unmultiplied(240, 110, 100, 90)));
                    }
                }
            }
        }
        if ws.show_targets {
            for &k in &shown {
                for t in &b.scans[k].targets {
                    let Some(p) = screen(world(k, t.at)).filter(|p| rect.contains(*p)) else { continue };
                    // White, with a dot in the colour of the scan, which its own points would hide a mark of.
                    let c = if t.used { Color32::WHITE } else { Color32::from_gray(120) };
                    painter.circle(p, 2.5, scan_colour(k), Stroke::new(1.0, Color32::BLACK));
                    if t.kind == Kind::Sphere {
                        painter.circle_stroke(p, 7.0, edge);
                        painter.circle_stroke(p, 7.0, Stroke::new(1.5, c));
                    } else {
                        let at = Rect::from_center_size(p, egui::vec2(12.0, 12.0));
                        painter.rect_stroke(at, 0.0, edge, egui::StrokeKind::Middle);
                        painter.rect_stroke(at, 0.0, Stroke::new(1.5, c), egui::StrokeKind::Middle);
                    }
                }
            }
        }
        for t in &b.ties {
            let c = if t.used { TIE } else { Color32::from_gray(150) };
            let at: Vec<Pos2> = t.seen.iter().filter(|(k, _)| shown.contains(k)).filter_map(|(k, p)| screen(world(*k, *p))).collect();
            // Between its observations: what the alignment closes.
            for w in at.windows(2) {
                line(w[0], w[1], Stroke::new(1.5, c));
            }
            for p in &at {
                painter.circle(*p, 4.0, c, Stroke::new(1.0, Color32::BLACK));
            }
            if let Some(p) = at.first() {
                outlined(painter, *p + egui::vec2(7.0, -7.0), egui::Align2::LEFT_BOTTOM, &t.name, c);
            }
        }
        if let Some((k, p)) = b.pending.filter(|(k, _)| shown.contains(k)) {
            if let Some(p) = screen(world(k, p)) {
                painter.circle_stroke(p, 8.0, edge);
                painter.circle_stroke(p, 8.0, Stroke::new(2.0, TIE));
                painter.circle_filled(p, 2.5, TIE);
            }
        }
        if ws.show_names {
            for &k in shown.iter().filter(|&&k| !b.scans[k].points.positions.is_empty()) {
                let Some(p) = scanner(k).filter(|p| rect.contains(*p)) else { continue };
                painter.circle(p, 5.0, scan_colour(k), Stroke::new(1.0, Color32::WHITE));
                outlined(painter, p + egui::vec2(8.0, -8.0), egui::Align2::LEFT_BOTTOM, &b.scans[k].name, if k == b.active { Color32::from_rgb(255, 190, 90) } else { Color32::WHITE });
            }
        }
        if idle && (!ws.split || pane == 0) {
            if let Some(h) = ws.handles(pane, rect).filter(|_| !ws.split || shown.contains(&b.active)) {
                h.paint(painter, ws.drag.as_ref().map(|d| d.handle).or(ws.hover));
            }
        }

        // What to do next, and how far a drag has gone.
        let hint = match (&ws.drag, ws.tool, ws.adding.and_then(|i| b.ties.get(i)), b.pending) {
            (Some(d), ..) => match d.handle {
                Handle::Ring(_) => format!("{:.3}°", d.gone[0].to_degrees()),
                Handle::Axis(_) => format!("{:.3} m", d.gone[0]),
                Handle::Plane => format!("{:.3}, {:.3} m", d.gone[0], d.gone[1]),
            },
            (_, Tool::Tie, Some(t), _) => format!("Click the place of {} in the scan it is to be added to", t.name),
            (_, Tool::Tie, _, None) => "Click a place that another scan sees too".into(),
            (_, Tool::Tie, _, Some((k, _))) if !ws.split || !shown.contains(&k) => format!("Now click the place picked in {} here", b.scans[k].name),
            _ => String::new(),
        };
        let mut top = rect.center_top() + egui::vec2(0.0, 10.0);
        if ws.split {
            let name = if pane == 1 { format!("In hand: {}", b.scans[b.active].name) } else { ws.left.filter(|k| *k != b.active).map_or("Placed scans".into(), |k| b.scans[k].name.clone()) };
            outlined(painter, top, egui::Align2::CENTER_TOP, &name, Color32::from_gray(210));
            top.y += 18.0;
        }
        outlined(painter, top, egui::Align2::CENTER_TOP, &hint, TIE);

        // The axes, bottom left.
        let (r, u, _) = camera.axes();
        let centre = rect.left_bottom() + egui::vec2(40.0, -40.0);
        for (k, name) in ["x", "y", "z"].into_iter().enumerate() {
            let a = [0, 1, 2].map(|j| if j == k { 1.0 } else { 0.0 });
            let v = egui::vec2(camera::dot(a, r), -camera::dot(a, u)) * 28.0;
            painter.line_segment([centre, centre + v], Stroke::new(2.0, AXIS_COLOURS[k]));
            if v.length() > 6.0 {
                outlined(painter, centre + v * 1.3, egui::Align2::CENTER_CENTER, name, AXIS_COLOURS[k]);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::tests::{headless_app, settle};
    use super::*;

    fn frame(app: &mut App, ctx: &egui::Context, events: Vec<egui::Event>) {
        let input = egui::RawInput { screen_rect: Some(Rect::from_min_size(Pos2::ZERO, egui::vec2(1600.0, 1000.0))), events, ..Default::default() };
        let _ = ctx.run_ui(input, |ui| app.ui(ui));
    }

    fn button(pos: Pos2, pressed: bool) -> egui::Event {
        egui::Event::PointerButton { pos, button: egui::PointerButton::Primary, pressed, modifiers: Default::default() }
    }

    /// Where a place of the world is on the screen, in a view.
    fn on_screen(app: &App, pane: usize, p: Point) -> Pos2 {
        let rect = app.coreg.panes[pane].rect.unwrap();
        let (px, _) = app.coreg.panes[pane].camera.to_screen(app.coreg.local(p), [rect.width(), rect.height()]).unwrap();
        rect.min + egui::vec2(px[0], px[1])
    }

    #[test]
    fn a_survey_is_read_registered_and_merged_in_the_workspace() {
        let Some((mut app, ctx)) = headless_app() else { return };
        app.open_coreg();
        frame(&mut app, &ctx, vec![]);
        app.coreg.targets.on_load = true;
        app.coreg.then_register = true;
        app.choose_survey(survey::synthetic_with_targets(3, 3));
        settle(&mut app, &ctx);
        let b = app.coreg.bench.as_ref().unwrap();
        assert_eq!(b.n_placed(), 3, "{:?}", app.log);
        assert!(b.scans.iter().all(|s| !s.targets.is_empty() && !s.points.positions.is_empty()) && b.links.len() == 3 && b.unsaved);
        let truth = survey::synthetic_poses(3, 3);
        for (k, s) in b.scans.iter().enumerate() {
            let want = sylva_rs::coreg::transforms::invert(&truth[0]) * truth[k];
            let (turn, off) = sylva_rs::coreg::transforms::transform_difference(&s.pose, &want);
            assert!(off < 0.02 && turn.to_degrees() < 0.1, "scan {k} is {off} m and {turn} off");
        }
        // Every point is drawn again once the view has come to rest.
        for _ in 0..3 {
            std::thread::sleep(REST);
            frame(&mut app, &ctx, vec![]);
        }
        assert!(app.coreg.panes[0].drawn.as_ref().is_some_and(|d| !d.thinned));
        // Every table and tool lays out.
        for sheet in [Sheet::Ties, Sheet::Targets, Sheet::Pairs] {
            app.coreg.sheet = sheet;
            app.coreg.split = !app.coreg.split;
            app.coreg.slice.axis = Some(2);
            frame(&mut app, &ctx, vec![]);
        }
        // Another survey does not take its place unasked.
        app.choose_survey(survey::synthetic(2, 1));
        assert!(app.confirm == Some(super::super::ux::Confirm::ReplaceSurvey) && app.coreg.bench.as_ref().unwrap().scans.len() == 3);
        (app.confirm, app.coreg.waiting) = (None, None);

        app.merge_bench();
        settle(&mut app, &ctx);
        assert!(!app.show_coreg && !app.coreg.bench.as_ref().unwrap().unsaved);
        let layer = app.viewer.layers.first().expect("the scans were merged");
        assert_eq!(layer.survey.as_ref().unwrap().n_registered(), 3);
        // The work is there to come back to.
        app.open_coreg();
        frame(&mut app, &ctx, vec![]);
        assert_eq!(app.coreg.bench.as_ref().unwrap().n_placed(), 3);
    }

    #[test]
    fn a_scan_is_moved_by_its_handles_and_keys_and_put_back() {
        let Some((mut app, ctx)) = headless_app() else { return };
        app.open_coreg();
        app.choose_survey(survey::synthetic_with_targets(2, 3));
        settle(&mut app, &ctx);
        frame(&mut app, &ctx, vec![]);
        // The panels take a few frames to come to their sizes.
        for _ in 0..4 {
            frame(&mut app, &ctx, vec![]);
        }
        let start = app.coreg.bench.as_ref().unwrap().scans[1].pose;
        let pane = app.coreg.panes[0].rect.unwrap();
        let (from, to) = {
            let h = app.coreg.handles(0, pane).unwrap();
            assert_eq!(h.at(h.screen(h.centre + Z * h.reach * 0.9).unwrap()), Some(Handle::Axis(2)));
            (h.screen(h.centre + X * h.reach * 0.6).unwrap(), h.screen(h.centre + X * (h.reach * 0.6 + 2.0)).unwrap())
        };
        frame(&mut app, &ctx, vec![egui::Event::PointerMoved(from)]);
        frame(&mut app, &ctx, vec![button(from, true)]);
        for k in 1..=10 {
            frame(&mut app, &ctx, vec![egui::Event::PointerMoved(from.lerp(to, k as f32 / 10.0))]);
        }
        let camera = app.coreg.panes[0].camera.clone();
        frame(&mut app, &ctx, vec![button(to, false)]);
        frame(&mut app, &ctx, vec![]);
        let moved = app.coreg.bench.as_ref().unwrap().scans[1].pose;
        assert!((moved[(0, 3)] - start[(0, 3)] - 2.0).abs() < 0.15 && (moved[(1, 3)] - start[(1, 3)]).abs() < 1e-9, "{moved}");
        assert!(app.coreg.bench.as_ref().unwrap().scans[1].placed && app.coreg.panes[0].camera == camera && app.coreg.drag.is_none());

        // A ring turns it about where it stands.
        let (from, to) = {
            let h = app.coreg.handles(0, pane).unwrap();
            let on = |deg: f64| h.screen(h.centre + (X * deg.to_radians().cos() + Y * deg.to_radians().sin()) * h.reach * Handles::RING).unwrap();
            (on(40.0), on(70.0))
        };
        frame(&mut app, &ctx, vec![egui::Event::PointerMoved(from)]);
        frame(&mut app, &ctx, vec![button(from, true)]);
        for k in 1..=10 {
            frame(&mut app, &ctx, vec![egui::Event::PointerMoved(from.lerp(to, k as f32 / 10.0))]);
        }
        frame(&mut app, &ctx, vec![button(to, false)]);
        let turned = app.coreg.bench.as_ref().unwrap().scans[1].pose;
        let (angle, _) = sylva_rs::coreg::transforms::transform_difference(&moved, &turned);
        assert!((angle.to_degrees() - 30.0).abs() < 2.0 && (turned[(0, 3)] - moved[(0, 3)]).abs() < 1e-6, "{}", angle.to_degrees());

        // A key takes one step up; undo goes back one change at a time.
        let key = |key| egui::Event::Key { key, physical_key: None, pressed: true, repeat: false, modifiers: Default::default() };
        frame(&mut app, &ctx, vec![key(Key::PageUp)]);
        assert!((app.coreg.bench.as_ref().unwrap().scans[1].pose[(2, 3)] - turned[(2, 3)] - 0.05).abs() < 1e-9);
        for want in [turned, moved, start] {
            app.coreg_undo(true);
            assert!((app.coreg.bench.as_ref().unwrap().scans[1].pose - want).norm() < 1e-12);
        }
        assert!(!app.coreg.bench.as_ref().unwrap().scans[1].placed);
        // The reference does not move.
        app.take_scan(0);
        frame(&mut app, &ctx, vec![key(Key::PageUp)]);
        assert_eq!(app.coreg.bench.as_ref().unwrap().scans[0].pose, Matrix4::identity());
    }

    #[test]
    fn tie_points_are_picked_in_two_views_and_align_a_scan() {
        let Some((mut app, ctx)) = headless_app() else { return };
        app.open_coreg();
        app.coreg.targets.on_load = true;
        app.choose_survey(survey::synthetic_with_targets(2, 3));
        settle(&mut app, &ctx);
        (app.coreg.tool, app.coreg.split) = (Tool::Tie, true);
        let truth = survey::synthetic_poses(2, 3);
        let into = sylva_rs::coreg::transforms::invert(&truth[0]) * truth[1];
        let spheres = |app: &App, k: usize| app.coreg.bench.as_ref().unwrap().scans[k].targets.iter().filter(|t| t.kind == Kind::Sphere).map(|t| t.at).collect::<Vec<_>>();
        let pairs: Vec<(Point, Point)> = spheres(&app, 1).into_iter().filter_map(|q| {
            let w = transform_points(&into, &[q])[0];
            spheres(&app, 0).into_iter().find(|p| (Vector3::from(*p) - Vector3::from(w)).norm() < 0.05).map(|p| (p, q))
        }).collect();
        assert!(pairs.len() >= 3, "{} spheres in both", pairs.len());
        for (p, q) in pairs.iter().take(3) {
            for (pane, at) in [(0, *p), (1, *q)] {
                app.coreg.go_to(at);
                frame(&mut app, &ctx, vec![]);
                let pos = on_screen(&app, pane, at);
                frame(&mut app, &ctx, vec![egui::Event::PointerMoved(pos)]);
                frame(&mut app, &ctx, vec![button(pos, true)]);
                frame(&mut app, &ctx, vec![button(pos, false)]);
            }
        }
        assert_eq!(app.coreg.bench.as_ref().unwrap().ties.len(), 3, "{:?}", app.log);
        let key = egui::Event::Key { key: Key::Enter, physical_key: None, pressed: true, repeat: false, modifiers: Default::default() };
        frame(&mut app, &ctx, vec![key]);
        let b = app.coreg.bench.as_ref().unwrap();
        let (turn, off) = sylva_rs::coreg::transforms::transform_difference(&b.scans[1].pose, &into);
        assert!(off < 0.03 && turn.to_degrees() < 0.3 && b.tie_rms().unwrap() < 0.01, "{off} m, {turn}");
        // A click on a sphere without a target there finds its centre from the points.
        let c = pairs[0].0;
        let near = app.coreg.bench.as_ref().unwrap().scans[0].points.positions.iter().map(|p| p.map(f64::from)).filter(|p| (Vector3::from(*p) - Vector3::from(c)).norm() < 0.08).min_by(|a, b| Vector3::from(*a).norm().total_cmp(&Vector3::from(*b).norm())).unwrap();
        let found = b.sphere_at(0, near, 0.0725).unwrap();
        assert!((Vector3::from(found) - Vector3::from(c)).norm() < 0.005);
    }

    #[test]
    fn a_cancelled_registration_puts_the_scans_back() {
        let Some((mut app, ctx)) = headless_app() else { return };
        app.jobs = crate::jobs::Jobs::unheard();
        app.open_coreg();
        app.choose_survey(survey::synthetic_with_targets(4, 3));
        settle(&mut app, &ctx);
        let before: Vec<Mat4> = app.coreg.bench.as_ref().unwrap().scans.iter().map(|s| s.pose).collect();
        app.coreg_step(Step::Register);
        // Until a scan is seen to move.
        for _ in 0..200_000 {
            frame(&mut app, &ctx, vec![]);
            if !app.jobs.busy() || app.coreg.bench.as_ref().unwrap().scans.iter().zip(&before).any(|(s, p)| s.pose != *p) {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        assert!(app.jobs.busy(), "the scans move while it runs");
        app.jobs.cancel();
        settle(&mut app, &ctx);
        assert!(!app.jobs.busy());
        // The computation runs on for a while, and moves nothing more.
        while app.jobs.stopping() {
            frame(&mut app, &ctx, vec![]);
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        let b = app.coreg.bench.as_ref().unwrap();
        assert!(b.scans.iter().zip(&before).all(|(s, p)| s.pose == *p) && app.coreg.running.is_none() && b.links.is_empty());
    }
}
