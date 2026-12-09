// Sylva: LiDAR processing for forest ecology and remote sensing research.
// Copyright (C) 2026 Tim Devereux, The University of Queensland.
// Free software under the GNU General Public License v3.0 or later;
// see the LICENSE file. There is no warranty, to the extent permitted by law.
//! The spread of the values a layer is coloured by, under its appearance: a
//! histogram over all its points, in the colours the points are drawn in. A
//! drag across it leaves only the points of that range in view, and the
//! range is made a layer of its own, or the layer split at it.

use eframe::egui::{self, Color32, Pos2, Rect, Sense, Stroke};

use super::App;
use crate::layer::{Histogram, Source};
use crate::ops;

/// Height of the histogram (points of the screen).
const HEIGHT: f32 = 84.0;
/// Past this many points on display a range is put to the view when the
/// drag ends, not as it moves: every change colours the layer anew.
const LIVE_POINTS: usize = 5_000_000;

/// The points a histogram counts between two values, to the nearest bin.
fn counted(h: &Histogram, lo: f64, hi: f64) -> u64 {
    (0..h.counts.len()).filter(|&k| h.bin(k).1 > lo && h.bin(k).0 <= hi).map(|k| h.counts[k]).sum()
}

fn number(v: f64) -> String {
    if v == v.round() && v.abs() < 1e9 {
        format!("{v:.0}")
    } else {
        format!("{v:.4}")
    }
}

impl App {
    /// The histogram of the selected layer's values, with the range on show.
    pub(super) fn distribution(&mut self, ui: &mut egui::Ui) {
        let Some(id) = self.selected else { return };
        let idle = !self.jobs.busy();
        let Some(layer) = self.viewer.layer_mut(id) else { return };
        // While the segmentation is edited the colours are the editor's.
        if layer.review.is_some() {
            return;
        }
        let Some(h) = layer.histogram().cloned() else { return };
        let style = layer.style.clone();
        let what = match &style.source {
            Source::Attr(name) => name.clone(),
            _ => "z".to_string(),
        };
        let total: u64 = h.counts.iter().sum();
        ui.add_space(4.0);
        ui.horizontal(|ui| {
            ui.label(format!("Distribution of {what}")).on_hover_text("How the values are spread over all the points of the layer, in the colours the points are drawn in. Drag across it to leave only that range in view; double-click to show every point again");
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                ui.checkbox(&mut self.hist_log, "log").on_hover_text("Bars by the logarithm of the count, so that the thin ends of the distribution can be seen beside its peak");
            });
        });

        let (rect, response) = ui.allocate_exact_size(egui::vec2(ui.available_width(), HEIGHT), Sense::click_and_drag());
        let span = if h.hi > h.lo { h.hi - h.lo } else { 1.0 };
        let value_at = |x: f32| h.lo + ((x - rect.left()) / rect.width()).clamp(0.0, 1.0) as f64 * span;
        let x_of = |v: f64| rect.left() + ((v - h.lo) / span).clamp(0.0, 1.0) as f32 * rect.width();

        // A drag marks out the range to show; a double click shows everything again.
        let mut show = style.show;
        let mut put = false;
        if response.drag_started() {
            self.hist_drag = response.interact_pointer_pos().map(|p| (value_at(p.x), value_at(p.x)));
        }
        if let (true, Some((from, _)), Some(p)) = (response.dragged(), self.hist_drag, response.interact_pointer_pos()) {
            self.hist_drag = Some((from, value_at(p.x)));
        }
        let dragged = self.hist_drag.map(|(a, b)| (a.min(b), a.max(b)));
        if let Some(range) = dragged {
            let live = self.viewer.layer(id).is_some_and(|l| l.order.len() <= LIVE_POINTS);
            if response.drag_stopped() {
                self.hist_drag = None;
                // A drag of no width is a slip of the hand, not a range.
                if range.1 > range.0 {
                    (show, put) = (Some(range), true);
                }
            } else if live && range.1 > range.0 {
                (show, put) = (Some(range), style.show != Some(range));
            }
        }
        if response.double_clicked() {
            (show, put) = (None, style.show.is_some());
            self.hist_drag = None;
        }
        let band = dragged.filter(|r| r.1 > r.0).or(show);

        // The bars.
        let painter = ui.painter_at(rect);
        painter.rect_filled(rect, 2.0, Color32::from_gray(18));
        let scale = |n: u64| if self.hist_log { ((n as f64) + 1.0).ln() } else { n as f64 };
        let peak = h.counts.iter().map(|&n| scale(n)).fold(0.0, f64::max).max(1e-12);
        let colour_span = if style.max > style.min { style.max - style.min } else { 1.0 };
        let bins = h.counts.len();
        for (k, &n) in h.counts.iter().enumerate() {
            if n == 0 {
                continue;
            }
            let (lo, hi) = h.bin(k);
            let centre = 0.5 * (lo + hi);
            let c = if style.labels { [120, 170, 220] } else { style.ramp.sample((centre - style.min) / colour_span) };
            let seen = band.is_none_or(|(a, b)| hi > a && lo <= b);
            let colour = if seen { Color32::from_rgb(c[0], c[1], c[2]) } else { Color32::from_rgb(c[0], c[1], c[2]).gamma_multiply(0.25) };
            let (x0, x1) = (rect.left() + rect.width() * k as f32 / bins as f32, rect.left() + rect.width() * (k + 1) as f32 / bins as f32);
            let top = rect.bottom() - (rect.height() - 4.0) * (scale(n) / peak) as f32;
            painter.rect_filled(Rect::from_min_max(Pos2::new(x0, top.min(rect.bottom() - 1.0)), Pos2::new(x1.max(x0 + 1.0), rect.bottom())), 0.0, colour);
        }
        // The two ends of the colour ramp, and the range on show.
        if !style.labels {
            for v in [style.min, style.max] {
                if v >= h.lo && v <= h.hi {
                    painter.line_segment([Pos2::new(x_of(v), rect.top()), Pos2::new(x_of(v), rect.top() + 7.0)], Stroke::new(2.0, Color32::WHITE));
                }
            }
        }
        if let Some((a, b)) = band {
            for v in [a, b] {
                painter.line_segment([Pos2::new(x_of(v), rect.top()), Pos2::new(x_of(v), rect.bottom())], Stroke::new(1.0, Color32::from_rgb(255, 235, 120)));
            }
        }
        if let Some(p) = response.hover_pos() {
            let k = (((p.x - rect.left()) / rect.width()) * bins as f32).clamp(0.0, bins as f32 - 1.0) as usize;
            let (lo, hi) = h.bin(k);
            response.clone().on_hover_text_at_pointer(format!("{what} {} to {}: {} points", number(lo), number(hi), h.counts[k]));
        }

        // The range in numbers, and what is made of it.
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 4.0;
            let (mut lo, mut hi) = show.unwrap_or((h.lo, h.hi));
            let speed = (span * 0.005).max(1e-6);
            ui.label("Show");
            let a = ui.add(egui::DragValue::new(&mut lo).speed(speed).max_decimals(4)).on_hover_text("Only the points whose value is at least this are drawn");
            ui.label("to");
            let b = ui.add(egui::DragValue::new(&mut hi).speed(speed).max_decimals(4)).on_hover_text("Only the points whose value is at most this are drawn");
            if a.changed() || b.changed() {
                (show, put) = (Some((lo.min(hi), lo.max(hi))), true);
            }
            if ui.add_enabled(show.is_some(), egui::Button::new("All").small()).on_hover_text("Show every point again").clicked() {
                (show, put) = (None, true);
            }
        });
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 4.0;
            let ready = show.is_some() && idle;
            let why = if show.is_none() { "Mark out a range first: drag across the histogram" } else { "Wait for the running step to finish" };
            let mut filter = None;
            if ui.add_enabled(ready, egui::Button::new("As a layer").small()).on_hover_text("The points whose value lies in the range on show, as a layer of their own").on_disabled_hover_text(why).clicked() {
                filter = Some(false);
            }
            if ui.add_enabled(ready, egui::Button::new("Split").small()).on_hover_text("Two layers: the points in the range on show, and the rest").on_disabled_hover_text(why).clicked() {
                filter = Some(true);
            }
            if let (Some(split), Some((lo, hi)), Some(l)) = (filter, show, self.viewer.layer(id)) {
                let (name, cloud) = (l.name.clone(), l.cloud.clone());
                let attribute = match &style.source {
                    Source::Attr(name) => Some(name.clone()),
                    _ => None,
                };
                self.jobs.push("Filtering by value", move || ops::filter_values(&name, &cloud, attribute.as_deref(), lo, hi, split));
            }
            match show {
                Some((lo, hi)) => ui.weak(format!("about {} of {} points", ops::thousands(counted(&h, lo, hi) as usize), ops::thousands(total as usize))),
                None => ui.weak(format!("{} to {}", number(h.lo), number(h.hi))),
            };
        });
        if h.missing > 0 {
            ui.weak(format!("{} points have no value; a range leaves them out", ops::thousands(h.missing as usize)));
        }
        if put {
            if let Some(l) = self.viewer.layer_mut(id) {
                l.style.show = show;
                l.colours_stale = true;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::tests::{headless_app, settle};
    use super::super::Next;
    use super::*;

    #[test]
    fn a_range_on_show_hides_points_and_is_made_a_layer() {
        let Some((mut app, ctx)) = headless_app() else { return };
        app.jobs.push("Synthetic plot", ops::synthetic_plot);
        settle(&mut app, &ctx);
        let id = app.selected.expect("the plot is selected");
        app.queue_step(id, Next::Ground);
        settle(&mut app, &ctx);
        let n = app.viewer.layer(id).unwrap().cloud.len();
        // Coloured by height above ground: its spread is counted over every point.
        let l = app.viewer.layer_mut(id).unwrap();
        l.set_source(Source::Attr("height".into()));
        let h = l.histogram().cloned().expect("heights have a spread");
        assert_eq!(h.counts.iter().sum::<u64>() + h.missing, n as u64);
        assert!(h.lo < 0.5 && h.hi > 15.0, "{} to {} m", h.lo, h.hi);
        // The stems and crowns only: from 2 m up. The ground is then neither drawn nor picked.
        app.viewer.camera.ortho = true;
        app.viewer.camera.top();
        app.viewer.fit();
        app.viewer.layer_mut(id).unwrap().style.show = Some((2.0, h.hi));
        app.viewer.layer_mut(id).unwrap().colours_stale = true;
        app.hist_log = true;
        settle(&mut app, &ctx);
        let size = [app.view_rect.width(), app.view_rect.height()];
        let heights = app.viewer.layer(id).unwrap().cloud.attr("height").unwrap().clone();
        let mut picked = 0;
        for (fx, fy) in [(0.3, 0.3), (0.5, 0.5), (0.7, 0.6), (0.4, 0.7), (0.62, 0.38), (0.25, 0.55)] {
            if let Some(p) = app.viewer.pick([fx * size[0], fy * size[1]], size, 8.0) {
                assert!(heights.get_f64(p.index) >= 2.0, "a point at {} m was picked under a range from 2 m", heights.get_f64(p.index));
                picked += 1;
            }
        }
        assert!(picked >= 2, "the crowns are still there to pick: {picked}");
        assert!((counted(&h, 2.0, h.hi) as f64) < 0.9 * n as f64 && counted(&h, h.lo, h.hi) == h.counts.iter().sum::<u64>());

        // The range as a layer, and the layer split at it.
        let (name, cloud) = (app.viewer.layer(id).unwrap().name.clone(), app.viewer.layer(id).unwrap().cloud.clone());
        app.jobs.push("Filtering by value", move || ops::filter_values(&name, &cloud, Some("height"), 2.0, 1.0e9, true));
        settle(&mut app, &ctx);
        let [.., rest, inside] = app.viewer.layers.as_slice() else { panic!("a split is two layers") };
        assert_eq!(inside.cloud.len() + rest.cloud.len(), n);
        let lowest = |l: &crate::layer::Layer| (0..l.cloud.len()).map(|i| l.cloud.attr("height").unwrap().get_f64(i)).fold(f64::INFINITY, f64::min);
        assert!(lowest(inside) >= 2.0 && lowest(rest) < 2.0 && inside.name.contains("height 2 to"));
        assert!(app.log.iter().all(|(error, _)| !error), "{:?}", app.log);
    }
}
