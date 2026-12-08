// Sylva: LiDAR processing for forest ecology and remote sensing research.
// Copyright (C) 2026 Tim Devereux, The University of Queensland.
// Free software under the GNU General Public License v3.0 or later;
// see the LICENSE file. There is no warranty, to the extent permitted by law.
//! Cropping to a shape placed in the view: a box whose faces are dragged,
//! or a polygon drawn corner by corner over the scene.

use eframe::egui::{self, Color32, Pos2, Rect, Stroke};

use super::App;
use crate::camera::Camera;
use crate::ops;

/// How near the pointer must be to a handle of the box to take it (points).
const GRAB: f32 = 12.0;

/// A polygon drawn over the view: its corners in points of the view, and the
/// view they were placed in. It stands for the prism of everything behind it.
#[derive(Clone, PartialEq)]
pub(super) struct Drawn {
    pub points: Vec<[f32; 2]>,
    pub camera: Camera,
    pub size: [f32; 2],
}

/// The shape being placed.
#[derive(Clone, PartialEq)]
pub(super) enum Shape {
    /// An axis-aligned box, in the coordinates of the cloud.
    Box { min: [f64; 3], max: [f64; 3] },
    /// A polygon over the view; None until its first corner is placed.
    Polygon(Option<Drawn>),
}

/// The crop tool while a shape is being placed.
#[derive(Clone, PartialEq)]
pub(super) struct Tool {
    pub shape: Shape,
    /// The face of the box in hand: axis, and whether it is the upper face.
    pub grab: Option<(usize, bool)>,
    /// Where the pointer took the face, and where the face stood then: the
    /// face follows the pointer from there, so it does not lag behind it.
    pub anchor: Option<(Pos2, f64)>,
}

/// The centre of each face of a box, with its axis and whether it is the upper face.
pub(super) fn faces(min: [f64; 3], max: [f64; 3]) -> [([f64; 3], usize, bool); 6] {
    let mid = [0.5 * (min[0] + max[0]), 0.5 * (min[1] + max[1]), 0.5 * (min[2] + max[2])];
    std::array::from_fn(|k| {
        let (axis, upper) = (k / 2, k % 2 == 1);
        let mut c = mid;
        c[axis] = if upper { max[axis] } else { min[axis] };
        (c, axis, upper)
    })
}

/// How far (m) a face moves along its axis for a pointer movement `drag`,
/// when a metre along the axis runs from `from` to `to` on screen; None
/// when the axis points at the viewer and the movement says nothing.
pub(super) fn face_shift(from: Pos2, to: Pos2, drag: egui::Vec2) -> Option<f64> {
    let metre = to - from;
    let length2 = metre.length_sq();
    (length2 > 1.0).then(|| (drag.dot(metre) / length2) as f64)
}

/// Move one face of a box by `shift`, keeping the box at least a centimetre thick.
pub(super) fn move_face(min: &mut [f64; 3], max: &mut [f64; 3], axis: usize, upper: bool, shift: f64) {
    if upper {
        max[axis] = (max[axis] + shift).max(min[axis] + 0.01);
    } else {
        min[axis] = (min[axis] + shift).min(max[axis] - 0.01);
    }
}

/// A box to start from: the bounds of a layer, drawn in a little at the sides.
pub(super) fn starting_box(lo: [f64; 3], hi: [f64; 3]) -> Shape {
    let inset = |k: usize| 0.1 * (hi[k] - lo[k]);
    Shape::Box { min: [lo[0] + inset(0), lo[1] + inset(1), lo[2]], max: [hi[0] - inset(0), hi[1] - inset(1), hi[2]] }
}

/// The crop tool's part of the tools panel, for a layer with `bounds`.
/// True when the crop to the shape in hand is asked for.
pub(super) fn panel(ui: &mut egui::Ui, crop: &mut Option<Tool>, outside: &mut bool, bounds: Option<([f64; 3], [f64; 3])>, idle: bool) -> bool {
    ui.horizontal(|ui| {
        let boxed = matches!(crop, Some(Tool { shape: Shape::Box { .. }, .. }));
        let polygon = matches!(crop, Some(Tool { shape: Shape::Polygon(_), .. }));
        if ui.selectable_label(boxed, "Box…").on_hover_text("Place a box in the view and crop to it").clicked() {
            *crop = match bounds {
                Some((lo, hi)) if !boxed => Some(Tool { shape: starting_box(lo, hi), grab: None, anchor: None }),
                _ => None,
            };
        }
        if ui.selectable_label(polygon, "Polygon…").on_hover_text("Draw a polygon over the view and crop to everything behind it").clicked() {
            *crop = (!polygon).then_some(Tool { shape: Shape::Polygon(None), grab: None, anchor: None });
        }
        ui.checkbox(outside, "keep what is outside").on_hover_text("Cut the shape out of the cloud instead of keeping what is in it");
    });
    let (mut apply, mut cancel) = (false, false);
    match crop.as_mut().map(|t| &mut t.shape) {
        Some(Shape::Box { min, max }) => {
            ui.weak("Drag the squares on the faces of the box in the view, or set its corners here.");
            egui::Grid::new("crop box").num_columns(3).show(ui, |ui| {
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
            ui.weak(format!("{:.2} × {:.2} × {:.2} m", max[0] - min[0], max[1] - min[1], max[2] - min[2]));
            ui.horizontal(|ui| {
                apply = ui.add_enabled(idle, egui::Button::new("Crop to box")).clicked();
                if ui.button("Whole layer").on_hover_text("Set the box to the bounds of the layer").clicked() {
                    if let Some((lo, hi)) = bounds {
                        (*min, *max) = (lo, hi);
                    }
                }
                cancel = ui.button("Cancel").clicked();
            });
        }
        Some(Shape::Polygon(drawn)) => {
            let corners = drawn.as_ref().map_or(0, |d| d.points.len());
            ui.weak("Click in the view to place corners. Backspace takes the last one back; Enter or a double click crops; Escape puts the tool away. The view is held while a polygon is drawn: turn it first, to the top view for a polygon on the ground.");
            ui.label(format!("{corners} corners"));
            ui.horizontal(|ui| {
                apply = ui.add_enabled(idle && corners >= 3, egui::Button::new("Crop to polygon")).clicked();
                if ui.add_enabled(corners > 0, egui::Button::new("Clear")).clicked() {
                    *drawn = None;
                }
                cancel = ui.button("Cancel").clicked();
            });
        }
        None => {}
    }
    if cancel {
        *crop = None;
    }
    apply && !cancel
}

impl App {
    /// Put a tool on show, for a picture of the interface: the batch window,
    /// or the crop box on the selected layer.
    pub fn show_tool(&mut self, what: &str) {
        let bounds = self.selected_layer().and_then(|l| l.bounds);
        match (what, bounds) {
            ("batch", _) => {
                self.batch_plan.inputs = ["plot_a.laz", "plot_b.laz", "plot_c.laz"].iter().map(|n| std::path::PathBuf::from("/data/survey").join(n)).collect();
                self.show_batch = true;
            }
            ("crop-box", Some((lo, hi))) => self.crop = Some(Tool { shape: starting_box(lo, hi), grab: None, anchor: None }),
            _ => {}
        }
    }

    /// Queue the crop of the selected layer to the shape in hand, and put the tool away.
    pub(super) fn apply_crop(&mut self) {
        let Some(tool) = self.crop.clone() else { return };
        let Some((name, cloud)) = self.selected_layer().map(|l| (l.name.clone(), l.cloud.clone())) else { return };
        let outside = self.crop_outside;
        match tool.shape {
            Shape::Box { min, max } => self.jobs.push("Cropping to a box", move || ops::crop_box(&name, &cloud, min, max, outside)),
            Shape::Polygon(Some(drawn)) if drawn.points.len() >= 3 => {
                let vp = drawn.camera.view(drawn.size[0] / drawn.size[1]).view_proj;
                let origin = self.viewer.origin.unwrap_or([0.0; 3]);
                self.jobs.push("Cropping to a polygon", move || ops::crop_polygon(&name, &cloud, origin, &vp, drawn.size, &drawn.points, outside));
            }
            Shape::Polygon(_) => {
                self.note(true, "A polygon needs three corners: click in the view to place them".into());
                return;
            }
        }
        self.crop = None;
    }

    /// What the crop tool does with the pointer and the keys this frame.
    /// True when the camera must leave the pointer alone: a face of the box
    /// is in hand, or a polygon is being drawn in this view.
    pub(super) fn crop_input(&mut self, ui: &egui::Ui, response: &egui::Response, rect: Rect) -> bool {
        if self.crop.is_none() || self.editing.is_some() {
            return false;
        }
        let size = [rect.width().max(1.0), rect.height().max(1.0)];
        let camera = self.viewer.camera.clone();
        let screen = |viewer: &crate::viewer::Viewer, p: [f64; 3]| camera.to_screen(viewer.local(p), size).map(|(px, _)| Pos2::new(rect.left() + px[0], rect.top() + px[1]));
        let keys = !ui.ctx().text_edit_focused();
        let (enter, backspace, escape) = ui.input(|i| (i.key_pressed(egui::Key::Enter), i.key_pressed(egui::Key::Backspace), i.key_pressed(egui::Key::Escape)));
        if keys && escape {
            self.crop = None;
            return false;
        }
        let Some(tool) = self.crop.as_mut() else { return false };
        match &mut tool.shape {
            Shape::Box { min, max } => {
                if response.drag_started_by(egui::PointerButton::Primary) {
                    let press = ui.input(|i| i.pointer.press_origin());
                    tool.grab = press.and_then(|press| {
                        faces(*min, *max)
                            .into_iter()
                            .filter_map(|(c, axis, upper)| screen(&self.viewer, c).map(|s| (s.distance(press), axis, upper)))
                            .filter(|(d, ..)| *d <= GRAB)
                            .min_by(|a, b| a.0.total_cmp(&b.0))
                            .map(|(_, axis, upper)| (axis, upper))
                    });
                    tool.anchor = tool.grab.zip(press).map(|((axis, upper), press)| (press, if upper { max[axis] } else { min[axis] }));
                }
                let (Some((axis, upper)), Some((press, start))) = (tool.grab, tool.anchor) else { return false };
                let pointer = response.interact_pointer_pos();
                if !response.dragged_by(egui::PointerButton::Primary) || pointer.is_none() {
                    (tool.grab, tool.anchor) = (None, None);
                    return false;
                }
                let (centre, ..) = faces(*min, *max)[2 * axis + upper as usize];
                let mut along = centre;
                along[axis] += 1.0;
                if let (Some(from), Some(to), Some(pointer)) = (screen(&self.viewer, centre), screen(&self.viewer, along), pointer) {
                    if let Some(shift) = face_shift(from, to, pointer - press) {
                        let now = if upper { max[axis] } else { min[axis] };
                        move_face(min, max, axis, upper, start + shift - now);
                    }
                }
                true
            }
            Shape::Polygon(drawn) => {
                // A polygon belongs to the view it was drawn in: one that has changed drops it.
                if drawn.as_ref().is_some_and(|d| d.camera != camera || d.size != size) {
                    *drawn = None;
                }
                if keys && backspace {
                    if let Some(d) = drawn {
                        d.points.pop();
                        if d.points.is_empty() {
                            *drawn = None;
                        }
                    }
                }
                let at = response.interact_pointer_pos().map(|pos| [pos.x - rect.left(), pos.y - rect.top()]);
                let finish = response.double_clicked() || (keys && enter);
                if response.clicked() && !response.double_clicked() {
                    if let Some(at) = at {
                        drawn.get_or_insert_with(|| Drawn { points: Vec::new(), camera: camera.clone(), size }).points.push(at);
                    }
                }
                let hold = drawn.is_some();
                if finish && drawn.as_ref().is_some_and(|d| d.points.len() >= 3) && !self.jobs.busy() {
                    self.apply_crop();
                }
                hold
            }
        }
    }

    /// Whether a click in the view belongs to the crop tool, not to selection.
    pub(super) fn crop_takes_clicks(&self) -> bool {
        self.editing.is_none() && matches!(self.crop, Some(Tool { shape: Shape::Polygon(_), .. }))
    }

    /// The shape in hand, drawn over the scene.
    pub(super) fn crop_overlays(&self, painter: &egui::Painter, rect: Rect) {
        let Some(tool) = &self.crop else { return };
        if self.editing.is_some() {
            return;
        }
        let size = [rect.width().max(1.0), rect.height().max(1.0)];
        let (dark, bright) = (Stroke::new(3.0, Color32::from_black_alpha(160)), Stroke::new(1.5, Color32::from_rgb(255, 235, 120)));
        match &tool.shape {
            Shape::Box { min, max } => {
                let screen = |p: [f64; 3]| self.viewer.camera.to_screen(self.viewer.local(p), size).map(|(px, _)| Pos2::new(rect.left() + px[0], rect.top() + px[1]));
                let corner = |k: usize| [if k & 1 == 0 { min[0] } else { max[0] }, if k & 2 == 0 { min[1] } else { max[1] }, if k & 4 == 0 { min[2] } else { max[2] }];
                for stroke in [dark, bright] {
                    for a in 0..8usize {
                        for bit in [1usize, 2, 4] {
                            if a & bit == 0 {
                                if let (Some(p), Some(q)) = (screen(corner(a)), screen(corner(a | bit))) {
                                    painter.line_segment([p, q], stroke);
                                }
                            }
                        }
                    }
                }
                for (centre, axis, upper) in faces(*min, *max) {
                    if let Some(p) = screen(centre) {
                        let held = tool.grab == Some((axis, upper));
                        let half = if held { 6.0 } else { 4.5 };
                        let fill = [Color32::from_rgb(235, 100, 90), Color32::from_rgb(110, 200, 120), Color32::from_rgb(110, 150, 240)][axis];
                        painter.rect_filled(Rect::from_center_size(p, egui::vec2(2.0 * half + 3.0, 2.0 * half + 3.0)), 1.0, Color32::from_black_alpha(200));
                        painter.rect_filled(Rect::from_center_size(p, egui::vec2(2.0 * half, 2.0 * half)), 1.0, if held { Color32::WHITE } else { fill });
                    }
                }
            }
            Shape::Polygon(Some(drawn)) => {
                let points: Vec<Pos2> = drawn.points.iter().map(|p| Pos2::new(rect.left() + p[0], rect.top() + p[1])).collect();
                if points.len() > 1 {
                    painter.add(egui::Shape::closed_line(points.clone(), dark));
                    painter.add(egui::Shape::closed_line(points.clone(), bright));
                }
                for p in points {
                    painter.circle_filled(p, 4.5, Color32::from_black_alpha(200));
                    painter.circle_filled(p, 3.0, Color32::from_rgb(255, 235, 120));
                }
            }
            Shape::Polygon(None) => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_box_has_a_handle_on_each_face() {
        let f = faces([0.0, 0.0, 0.0], [2.0, 4.0, 6.0]);
        assert_eq!(f[0], ([0.0, 2.0, 3.0], 0, false));
        assert_eq!(f[1], ([2.0, 2.0, 3.0], 0, true));
        assert_eq!(f[5], ([1.0, 2.0, 6.0], 2, true));
    }

    #[test]
    fn a_face_follows_the_pointer_along_its_axis() {
        // A metre along the axis is 50 points to the right on screen.
        let (from, to) = (Pos2::new(100.0, 100.0), Pos2::new(150.0, 100.0));
        assert_eq!(face_shift(from, to, egui::vec2(25.0, 0.0)), Some(0.5));
        assert_eq!(face_shift(from, to, egui::vec2(0.0, 40.0)), Some(0.0), "movement across the axis moves nothing");
        assert_eq!(face_shift(from, to, egui::vec2(-100.0, 7.0)), Some(-2.0));
        // An axis seen end on gives no direction to follow.
        assert_eq!(face_shift(from, Pos2::new(100.2, 100.0), egui::vec2(25.0, 0.0)), None);

        let (mut min, mut max) = ([0.0; 3], [2.0, 2.0, 2.0]);
        move_face(&mut min, &mut max, 0, true, 1.5);
        move_face(&mut min, &mut max, 2, false, 0.5);
        assert_eq!((min, max), ([0.0, 0.0, 0.5], [3.5, 2.0, 2.0]));
        // A face does not pass the one opposite.
        move_face(&mut min, &mut max, 0, true, -10.0);
        move_face(&mut min, &mut max, 1, false, 10.0);
        assert_eq!((max[0], min[1]), (0.01, 1.99));
    }
}
