// Sylva: LiDAR processing for forest ecology and remote sensing research.
// Copyright (C) 2026 Tim Devereux, The University of Queensland.
// Free software under the GNU General Public License v3.0 or later;
// see the LICENSE file. There is no warranty, to the extent permitted by law.
//! The segmentation editor: the review of a layer's trees one at a time,
//! with its tools, its keys and its panel. The logic it drives is in
//! [`crate::segedit`].

use std::time::Instant;

use eframe::egui::{self, Color32, Pos2, Rect, Stroke};

use super::App;
use crate::layer::Layer;
use crate::segedit::{self, Review, GAP_STEPS, NOISE, UNASSIGNED};

/// What the left mouse button does in the view while editing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Tool {
    /// Turns the view, as when not editing.
    #[default]
    Navigate,
    /// Selects the points inside a loop drawn round them.
    Lasso,
    /// As the lasso, but only points of the tree under review.
    LassoCurrent,
    /// Selects the connected patch of the tree clicked.
    Cluster,
    /// Draws the outline of a section: only the points inside stay on display.
    Outline,
}

/// A second click this near the last (pixels) and this soon after it (s) loosens the cluster gap rather than starting afresh.
const CHAIN_PIXELS: f32 = 30.0;
const CHAIN_SECONDS: f32 = 2.5;

/// Most neighbours that have a number key.
const KEYED: usize = 5;

/// The first number that neither a point nor a tree record carries: a tree
/// that lost all its points still has its record until the editing ends.
fn next_tree(layer: &Layer) -> i32 {
    let recorded = layer.trees.iter().map(|t| t.tree_id as i32).max().unwrap_or(0);
    layer.labels().map_or(1, segedit::next_id).max(recorded + 1)
}

fn tree_colour(id: i32) -> Color32 {
    let c = crate::colour::label(id as i64);
    Color32::from_rgb(c[0], c[1], c[2])
}

impl App {
    fn edit_layer(&mut self) -> Option<&mut Layer> {
        self.editing.and_then(|id| self.viewer.layer_mut(id))
    }

    /// Run `f` on the review of the layer being edited with its points and labels.
    fn with_review<R>(&mut self, f: impl FnOnce(&mut Review, &[sylva_rs::Point], &[i32]) -> R) -> Option<R> {
        let layer = self.edit_layer()?;
        let mut review = layer.review.take()?;
        let out = layer.labels().map(|labels| f(&mut review, &layer.cloud.xyz, labels));
        layer.review = Some(review);
        layer.colours_stale = true;
        out
    }

    fn review(&self) -> Option<&Review> {
        self.editing.and_then(|id| self.viewer.layer(id)).and_then(|l| l.review.as_deref())
    }

    /// Begin reviewing the segmentation of a layer: its tree labels become
    /// editable (made, all unassigned, if it has none) and the first tree
    /// not yet done is shown with its neighbours.
    pub fn start_editing(&mut self, id: u64) {
        self.finish_editing();
        let Some(layer) = self.viewer.layer_mut(id) else { return };
        // The editor changes the labels and the trees with its own undo.
        layer.forget_stem_edits();
        layer.labels_mut();
        layer.set_source(crate::layer::Source::Attr("tree_id".into()));
        let labels = layer.labels().expect("the labels were just made");
        let mut review = Review::new(&layer.cloud.xyz, labels);
        review.done = layer.reviewed.iter().copied().filter(|t| review.members.contains_key(t)).collect();
        let first = layer.selected_tree.map(|t| t as i32).filter(|t| review.members.contains_key(t)).or_else(|| review.next_unfinished()).or_else(|| review.queue().first().copied());
        review.set_current(&layer.cloud.xyz, labels, first.unwrap_or(0));
        layer.review = Some(Box::new(review));
        layer.selection.clear();
        layer.colours_stale = true;
        layer.overlay_stale = true;
        self.editing = Some(id);
        self.selected = Some(id);
        self.edit_tool = Tool::Navigate;
        // The editor has the pointer: whatever tool of the view was in hand is put away.
        self.tools.tool = Default::default();
        self.tools.ring.clear();
        self.tools.section_start = None;
        self.measure.clear();
        self.crop = None;
        self.pick = None;
        self.focus_current();
    }

    /// End the editing: bring the tree records up to date with the labels
    /// and clear the results that were computed from the labels as they were.
    pub fn finish_editing(&mut self) {
        let Some(id) = self.editing.take() else { return };
        self.lasso.clear();
        self.edit_tool = Tool::Navigate;
        let Some(layer) = self.viewer.layer_mut(id) else { return };
        if let Some(review) = layer.review.take() {
            layer.reviewed = review.done;
        }
        layer.selection.clear();
        layer.colours_stale = true;
        layer.overlay_stale = true;
        if !layer.labels_edited {
            return;
        }
        layer.labels_edited = false;
        let heights = layer.cloud.attr_f64("height");
        let labels = layer.labels().map(<[i32]>::to_vec).unwrap_or_default();
        let before = layer.trees.len();
        layer.trees = segedit::refresh_trees(&layer.cloud.xyz, heights.as_deref(), &labels, &layer.trees);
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
        let noise = labels.iter().filter(|l| **l == NOISE).count();
        let noise = if noise > 0 { format!(" {noise} points are marked as noise (tree_id -1).") } else { String::new() };
        let (edits, after, name, done) = (layer.history.len(), layer.trees.len(), layer.name.clone(), layer.reviewed.len());
        let cleared = if cleared.is_empty() { String::new() } else { format!(" Cleared, to be computed again from the corrected trees: {}.", cleared.join(", ")) };
        self.note(false, format!("Segmentation of {name} edited ({edits} changes): {before} trees before, {after} now, {done} marked done.{noise}{cleared}{stale}"));
    }

    /// Turn the camera's pivot and distance to the tree under review.
    pub(super) fn focus_current(&mut self) {
        let Some((lo, hi)) = self.review().and_then(|r| r.boxes.get(&r.current).copied()) else { return };
        let (lo, hi) = (self.viewer.local(lo), self.viewer.local(hi));
        self.viewer.camera.fit(lo, hi);
    }

    /// Make tree `id` the one under review.
    pub(super) fn go_to_tree(&mut self, id: i32) {
        self.with_review(|r, xyz, labels| r.set_current(xyz, labels, id));
        self.clear_selection();
        self.focus_current();
    }

    pub(super) fn clear_selection(&mut self) {
        if let Some(layer) = self.edit_layer() {
            layer.selection.clear();
            layer.colours_stale = true;
            if let Some(r) = layer.review.as_deref_mut() {
                r.cluster = None;
                r.gap_step = 0;
            }
        }
    }

    /// Give `indices` the label `label`, as one change that can be undone.
    /// If the tree under review loses its last point the review moves on.
    fn relabel(&mut self, indices: &[u32], label: i32) -> usize {
        let Some(layer) = self.edit_layer() else { return 0 };
        let Some(edit) = segedit::assign(layer.labels_mut(), indices, label) else {
            self.clear_selection();
            return 0;
        };
        let n = edit.indices.len();
        layer.history.push(edit);
        layer.labels_edited = true;
        layer.unsaved = true;
        self.clear_selection();
        let lost = self.with_review(|r, xyz, labels| {
            r.relabelled(xyz, labels);
            r.current == 0 && !r.members.is_empty()
        });
        if lost == Some(true) {
            if let Some(next) = self.review().and_then(|r| r.next_unfinished().or_else(|| r.queue().first().copied())) {
                self.go_to_tree(next);
            }
        }
        n
    }

    fn selection(&self) -> Vec<u32> {
        self.editing.and_then(|id| self.viewer.layer(id)).map(|l| l.selection.clone()).unwrap_or_default()
    }

    /// The selection, or with nothing selected every point of the tree under review.
    fn selection_or_current(&self) -> Vec<u32> {
        let selection = self.selection();
        if !selection.is_empty() {
            return selection;
        }
        self.review().and_then(|r| r.members.get(&r.current).cloned()).unwrap_or_default()
    }

    /// Add the selection to the tree under review: a missing branch, a
    /// fragment that was split from it, unassigned canopy.
    pub(super) fn add_selection(&mut self) {
        let Some(current) = self.review().map(|r| r.current).filter(|c| *c > 0) else { return };
        let selection = self.selection();
        let n = self.relabel(&selection, current);
        self.edit_status = format!("{n} points added to tree {current}");
    }

    /// Move the selection into the `k`-th nearest neighbour of the tree under review.
    pub(super) fn move_selection(&mut self, k: usize) {
        let Some(tree) = self.review().and_then(|r| r.neighbours.get(k).map(|n| n.0)) else { return };
        let selection = self.selection();
        let n = self.relabel(&selection, tree);
        self.edit_status = format!("{n} points moved into tree {tree}");
    }

    /// Split the selection off as a new tree, which joins the queue not done.
    pub(super) fn split_selection(&mut self) {
        let selection = self.selection();
        if selection.is_empty() {
            return;
        }
        let Some(new) = self.edit_layer().map(|l| next_tree(l)) else { return };
        let had_current = self.review().is_some_and(|r| r.current > 0);
        let n = self.relabel(&selection, new);
        if !had_current {
            // The first tree of a layer that had none.
            self.go_to_tree(new);
        }
        self.edit_status = format!("{n} points split off as tree {new}");
    }

    /// Return the selection, or with nothing selected the whole tree under review, to the unassigned points.
    pub(super) fn unassign_selection(&mut self) {
        let points = self.selection_or_current();
        let n = self.relabel(&points, UNASSIGNED);
        self.edit_status = format!("{n} points unassigned");
    }

    /// Mark the selection, or with nothing selected the whole tree under review, as noise.
    pub(super) fn noise_selection(&mut self) {
        let points = self.selection_or_current();
        let n = self.relabel(&points, NOISE);
        self.edit_status = format!("{n} points marked as noise");
    }

    /// Select what is on display and not selected; with nothing selected, everything on display.
    pub(super) fn invert_selection(&mut self) {
        let Some(layer) = self.edit_layer() else { return };
        let Some(review) = layer.review.as_deref_mut() else { return };
        let mut chosen = vec![false; review.shown.len()];
        for &i in &layer.selection {
            chosen[i as usize] = true;
        }
        layer.selection = (0..review.shown.len() as u32).filter(|&i| review.shown[i as usize] && !chosen[i as usize]).collect();
        review.cluster = None;
        layer.colours_stale = true;
    }

    /// Mark the tree under review done and move to the next one that is not.
    pub(super) fn mark_done(&mut self) {
        let Some(layer) = self.edit_layer() else { return };
        let Some(review) = layer.review.as_deref_mut() else { return };
        if review.current <= 0 {
            return;
        }
        review.done.insert(review.current);
        let (done, total, next) = (review.done.len(), review.members.len(), review.next_unfinished());
        match next {
            Some(next) => {
                self.go_to_tree(next);
                self.edit_status = format!("{done} of {total} trees done");
            }
            None => self.edit_status = format!("All {total} trees are done"),
        }
    }

    /// Move along the queue without marking anything done.
    pub(super) fn step_tree(&mut self, step: isize) {
        if let Some(tree) = self.review().and_then(|r| r.step(step)) {
            self.go_to_tree(tree);
        }
    }

    fn undo_or_redo(&mut self, redo: bool) {
        let Some(layer) = self.edit_layer() else { return };
        let mut history = std::mem::take(&mut layer.history);
        let changed = if redo { history.redo(layer.labels_mut()) } else { history.undo(layer.labels_mut()) };
        layer.history = history;
        if !changed {
            return;
        }
        layer.labels_edited = true;
        layer.unsaved = true;
        self.clear_selection();
        let lost = self.with_review(|r, xyz, labels| {
            let was = r.current;
            r.relabelled(xyz, labels);
            (r.current == 0).then_some(was)
        });
        if let Some(Some(_)) = lost {
            if let Some(next) = self.review().and_then(|r| r.queue().first().copied()) {
                self.go_to_tree(next);
            }
        }
        self.edit_status = if redo { "Redone".into() } else { "Undone".into() };
    }

    pub(super) fn undo_edit(&mut self) {
        self.undo_or_redo(false);
    }

    pub(super) fn redo_edit(&mut self) {
        self.undo_or_redo(true);
    }

    /// Hide (or with `fade`, fade) every loaded tree but the one under review; again to bring them back.
    pub(super) fn toggle_others(&mut self, fade: bool) {
        self.with_review(|r, xyz, labels| {
            let others: Vec<i32> = if r.whole_plot { r.queue().into_iter().filter(|t| *t != r.current).collect() } else { r.neighbours.iter().map(|n| n.0).collect() };
            let set = if fade { &mut r.faded } else { &mut r.hidden };
            if !others.is_empty() && others.iter().all(|t| set.contains(t)) {
                set.clear();
            } else {
                *set = others.into_iter().collect();
            }
            r.show(xyz, labels);
        });
        self.drop_hidden_selection();
    }

    /// Points that left the view cannot stay selected.
    fn drop_hidden_selection(&mut self) {
        if let Some(layer) = self.edit_layer() {
            if let Some(review) = layer.review.as_deref() {
                layer.selection.retain(|&i| review.shown[i as usize]);
            }
            layer.colours_stale = true;
        }
    }

    /// Work out again what is on display, after a setting of the view changed.
    fn reshow(&mut self) {
        self.with_review(|r, xyz, labels| r.show(xyz, labels));
        self.drop_hidden_selection();
    }

    /// Turn the cross section on or off. Turned on over the whole extent, it
    /// starts as a slab a metre thick through the middle of the tree under review.
    pub(super) fn toggle_slab(&mut self) {
        self.with_review(|r, xyz, labels| {
            r.slab_on = !r.slab_on;
            if r.slab_on {
                if let (Some((lo, hi)), Some((a, b))) = (r.extent(), r.boxes.get(&r.current)) {
                    let k = r.slab.axis;
                    if r.slab.lo <= lo[k] && r.slab.hi >= hi[k] {
                        let mid = 0.5 * (a[k] + b[k]);
                        r.slab.lo = mid - 0.5;
                        r.slab.hi = mid + 0.5;
                    }
                }
            }
            r.show(xyz, labels);
        });
        self.drop_hidden_selection();
    }

    /// Set the cluster tool's gap to step `step` of [`GAP_STEPS`] and select again from the last click.
    pub(super) fn set_gap(&mut self, step: isize) {
        let Some(layer) = self.edit_layer() else { return };
        let Some(mut review) = layer.review.take() else { return };
        let step = step.clamp(0, GAP_STEPS.len() as isize - 1) as usize;
        let changed = step != review.gap_step;
        review.gap_step = step;
        if let (true, Some((seed, base)), Some(labels)) = (changed, review.cluster.clone(), layer.labels()) {
            let mut patch = segedit::connected_patch(&layer.cloud.xyz, labels, Some(&review.shown), seed, review.gap());
            patch.extend_from_slice(&base);
            patch.sort_unstable();
            patch.dedup();
            layer.selection = patch;
            layer.colours_stale = true;
        }
        layer.review = Some(review);
        if !changed {
            return;
        }
        self.edit_status = format!("Cluster gap {} x the point spacing", GAP_STEPS[step]);
    }

    fn gap_step(&self) -> isize {
        self.review().map_or(0, |r| r.gap_step as isize)
    }

    /// Select the points under a lasso drawn in a view of `size` pixels;
    /// `add` keeps what was selected, `current_only` takes only points of the tree under review.
    pub(super) fn select_lasso(&mut self, polygon: &[[f32; 2]], size: [f32; 2], add: bool, current_only: bool) {
        let vp = self.viewer.camera.view(size[0] / size[1]).view_proj;
        let origin = self.viewer.origin.unwrap_or([0.0; 3]);
        let Some(layer) = self.edit_layer() else { return };
        let (Some(labels), Some(review)) = (layer.labels(), layer.review.as_deref()) else { return };
        let only = current_only.then_some(review.current);
        let mut hit = segedit::lasso(&layer.cloud.xyz, labels, origin, &vp, size, polygon, Some(&review.shown), only);
        if add {
            hit.extend_from_slice(&layer.selection);
            hit.sort_unstable();
            hit.dedup();
        }
        let n = hit.len();
        layer.selection = hit;
        layer.colours_stale = true;
        if let Some(r) = layer.review.as_deref_mut() {
            r.cluster = None;
        }
        self.edit_status = format!("{n} points selected");
    }

    /// Keep on display only the points inside an outline drawn in the view.
    /// The outline is fixed to the points when it is drawn, so the view can turn afterwards.
    fn set_outline(&mut self, polygon: &[[f32; 2]], size: [f32; 2]) {
        let vp = self.viewer.camera.view(size[0] / size[1]).view_proj;
        let origin = self.viewer.origin.unwrap_or([0.0; 3]);
        self.with_review(|r, xyz, labels| {
            let mut mask = vec![false; xyz.len()];
            for i in segedit::lasso(xyz, labels, origin, &vp, size, polygon, None, None) {
                mask[i as usize] = true;
            }
            r.outline = Some(mask);
            r.outline_on = true;
            r.show(xyz, labels);
        });
        self.drop_hidden_selection();
        self.edit_tool = Tool::Navigate;
    }

    /// A click with the cluster tool at `at`: the connected patch of the
    /// tree under the pointer. A second click on the same spot soon after
    /// loosens the gap one step and grows the patch.
    pub(super) fn cluster_click(&mut self, at: [f32; 2], size: [f32; 2], add: bool) {
        let Some(id) = self.editing else { return };
        let now = Instant::now();
        let chained = self.cluster_chain.is_some_and(|(t, p)| now.duration_since(t).as_secs_f32() <= CHAIN_SECONDS && (p[0] - at[0]).hypot(p[1] - at[1]) <= CHAIN_PIXELS);
        if chained && self.review().is_some_and(|r| r.cluster.is_some()) {
            self.cluster_chain = Some((now, at));
            self.set_gap(self.gap_step() + 1);
            return;
        }
        let Some(seed) = self.viewer.pick(at, size, 8.0).filter(|p| p.layer == id).map(|p| p.index as u32) else {
            // A click on nothing clears the selection; with Shift it does nothing.
            self.cluster_chain = None;
            if !add {
                self.clear_selection();
            }
            return;
        };
        let Some(layer) = self.viewer.layer_mut(id) else { return };
        let (Some(labels), Some(review)) = (layer.labels(), layer.review.as_deref()) else { return };
        let base = if add { layer.selection.clone() } else { Vec::new() };
        let mut patch = segedit::connected_patch(&layer.cloud.xyz, labels, Some(&review.shown), seed, review.gap());
        let n = patch.len();
        patch.extend_from_slice(&base);
        patch.sort_unstable();
        patch.dedup();
        layer.selection = patch;
        layer.colours_stale = true;
        if let Some(r) = layer.review.as_deref_mut() {
            r.cluster = Some((seed, base));
        }
        self.cluster_chain = Some((now, at));
        self.edit_status = format!("{n} points in the patch");
    }

    fn set_tool(&mut self, tool: Tool) {
        self.edit_tool = if self.edit_tool == tool { Tool::Navigate } else { tool };
        self.lasso.clear();
        if self.edit_tool != Tool::Cluster {
            self.cluster_chain = None;
            if let Some(r) = self.edit_layer().and_then(|l| l.review.as_deref_mut()) {
                r.cluster = None;
                r.gap_step = 0;
            }
        }
    }

    /// The keys of the editor, taken wherever the pointer is unless text is being typed.
    fn edit_keys(&mut self, ui: &egui::Ui) {
        use egui::Key;
        if ui.ctx().text_edit_focused() {
            return;
        }
        let (shift, command) = ui.input(|i| (i.modifiers.shift, i.modifiers.command));
        let key = |k: Key| ui.input(|i| i.key_pressed(k));
        if command {
            if key(Key::Z) {
                self.undo_or_redo(shift);
            } else if key(Key::Y) {
                self.redo_edit();
            }
            return;
        }
        if key(Key::Space) {
            self.mark_done();
        } else if key(Key::Z) {
            self.step_tree(-1);
        } else if key(Key::V) {
            self.step_tree(1);
        } else if key(Key::Q) {
            self.set_tool(if shift { Tool::Outline } else { Tool::Lasso });
        } else if key(Key::W) {
            self.set_tool(Tool::LassoCurrent);
        } else if key(Key::E) {
            self.set_tool(Tool::Cluster);
        } else if key(Key::R) {
            self.set_gap(self.gap_step() - 1);
        } else if key(Key::T) {
            self.set_gap(self.gap_step() + 1);
        } else if key(Key::Escape) {
            if self.edit_tool == Tool::Navigate {
                self.clear_selection();
            } else {
                self.set_tool(Tool::Navigate);
            }
        } else if key(Key::A) {
            self.add_selection();
        } else if key(Key::B) {
            self.invert_selection();
        } else if key(Key::S) {
            self.split_selection();
        } else if key(Key::D) {
            self.unassign_selection();
        } else if key(Key::X) || key(Key::Delete) || key(Key::Backspace) {
            self.noise_selection();
        } else if key(Key::F) {
            self.with_review(|r, _, _| r.show_rest = !r.show_rest);
            self.reshow();
        } else if key(Key::G) {
            self.toggle_others(shift);
        } else if key(Key::C) {
            if shift {
                self.with_review(|r, _, _| r.outline_on = r.outline.is_some() && !r.outline_on);
                self.reshow();
            } else {
                self.toggle_slab();
            }
        } else {
            for (k, number) in [Key::Num1, Key::Num2, Key::Num3, Key::Num4, Key::Num5].into_iter().enumerate() {
                if key(number) {
                    self.move_selection(k);
                }
            }
        }
    }

    /// The mouse and keyboard of the view while editing. With a tool armed
    /// the left button belongs to it and the camera turns on the right one.
    pub(super) fn edit_input(&mut self, ui: &egui::Ui, response: &egui::Response, rect: Rect) {
        if self.editing.is_none() {
            return;
        }
        let at = |pos: Pos2| [pos.x - rect.left(), pos.y - rect.top()];
        let size = [rect.width().max(1.0), rect.height().max(1.0)];
        let shift = ui.input(|i| i.modifiers.shift);
        self.edit_keys(ui);
        match self.edit_tool {
            Tool::Navigate => {
                if response.double_clicked() {
                    if let Some(p) = response.interact_pointer_pos().and_then(|pos| self.viewer.pick(at(pos), size, 8.0)) {
                        self.viewer.camera.target = self.viewer.local(p.point);
                    }
                }
            }
            Tool::Lasso | Tool::LassoCurrent | Tool::Outline => {
                if response.dragged_by(egui::PointerButton::Primary) {
                    if let Some(pos) = response.interact_pointer_pos() {
                        let p = at(pos);
                        // Some platforms report many more pointer moves than others; a few pixels apart is plenty.
                        if self.lasso.last().is_none_or(|q| (q[0] - p[0]).hypot(q[1] - p[1]) > 3.0) {
                            self.lasso.push(p);
                        }
                    }
                } else if !self.lasso.is_empty() {
                    let polygon = std::mem::take(&mut self.lasso);
                    match self.edit_tool {
                        Tool::Outline => self.set_outline(&polygon, size),
                        tool => self.select_lasso(&polygon, size, shift, tool == Tool::LassoCurrent),
                    }
                } else if response.clicked() && !shift {
                    self.clear_selection();
                }
            }
            Tool::Cluster => {
                if response.clicked() {
                    if let Some(pos) = response.interact_pointer_pos() {
                        self.cluster_click(at(pos), size, shift);
                    }
                }
            }
        }
    }

    /// Drawn over the scene while editing: the box of the tree under review, and what the tool in hand does.
    pub(super) fn edit_overlays(&self, painter: &egui::Painter, rect: Rect) {
        let Some(review) = self.review() else { return };
        let size = [rect.width().max(1.0), rect.height().max(1.0)];
        if let Some((lo, hi)) = review.boxes.get(&review.current) {
            let corner = |k: usize| [if k & 1 == 0 { lo[0] } else { hi[0] }, if k & 2 == 0 { lo[1] } else { hi[1] }, if k & 4 == 0 { lo[2] } else { hi[2] }];
            let screen = |p: [f64; 3]| self.viewer.camera.to_screen(self.viewer.local(p), size).map(|(px, _)| Pos2::new(rect.left() + px[0], rect.top() + px[1]));
            let stroke = Stroke::new(1.0, tree_colour(review.current).gamma_multiply(0.8));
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
        // The number of each loaded tree above it, in its colour.
        let font = egui::FontId::proportional(13.0);
        for tree in std::iter::once(review.current).chain(review.neighbours.iter().map(|n| n.0)).filter(|t| *t > 0 && !review.hidden.contains(t)) {
            let Some((lo, hi)) = review.boxes.get(&tree) else { continue };
            let top = [0.5 * (lo[0] + hi[0]), 0.5 * (lo[1] + hi[1]), hi[2]];
            let Some((px, _)) = self.viewer.camera.to_screen(self.viewer.local(top), size) else { continue };
            let pos = Pos2::new(rect.left() + px[0], rect.top() + px[1] - 4.0);
            let label = if tree == review.current { format!("tree {tree}") } else { tree.to_string() };
            for o in [egui::vec2(1.0, 1.0), egui::vec2(-1.0, 1.0), egui::vec2(1.0, -1.0), egui::vec2(-1.0, -1.0)] {
                painter.text(pos + o, egui::Align2::CENTER_BOTTOM, &label, font.clone(), Color32::from_black_alpha(200));
            }
            painter.text(pos, egui::Align2::CENTER_BOTTOM, label, font.clone(), tree_colour(tree));
        }
        let hint = match self.edit_tool {
            Tool::Navigate => "",
            Tool::Lasso => "Lasso: drag round points to select them (Shift adds). Right button turns the view. Esc to navigate",
            Tool::LassoCurrent => "Lasso within the current tree: only its points are taken (Shift adds). Esc to navigate",
            Tool::Cluster => "Cluster: click a point to take its connected patch; click again to grow it (Shift adds). Esc to navigate",
            Tool::Outline => "Section outline: drag round the region to keep on display",
        };
        if !hint.is_empty() {
            let font = egui::FontId::proportional(13.0);
            let pos = Pos2::new(rect.center().x, rect.top() + 10.0);
            let galley = painter.layout_no_wrap(hint.to_string(), font, Color32::from_rgb(255, 235, 120));
            let frame = Rect::from_center_size(pos + egui::vec2(0.0, galley.size().y * 0.5), galley.size() + egui::vec2(16.0, 8.0));
            painter.rect_filled(frame, 4.0, Color32::from_black_alpha(170));
            painter.galley(frame.min + egui::vec2(8.0, 4.0), galley, Color32::WHITE);
        }
    }

    /// The panel shown in place of the tools while the segmentation is edited.
    pub(super) fn edit_panel(&mut self, ui: &mut egui::Ui) {
        let Some(id) = self.editing else { return };
        let Some(layer) = self.viewer.layer(id) else {
            self.editing = None;
            return;
        };
        let Some(review) = layer.review.as_deref() else {
            self.editing = None;
            return;
        };
        // What the panel shows, copied out so that the buttons can change the review.
        let (name, selected, can_undo, can_redo, changes) = (layer.name.clone(), layer.selection.len(), layer.history.can_undo(), layer.history.can_redo(), layer.history.len());
        let (current, total, done_count) = (review.current, review.members.len(), review.done.len());
        let current_points = review.members.get(&current).map_or(0, Vec::len);
        let current_done = review.done.contains(&current);
        let neighbours = review.neighbours.clone();
        let loaded: Vec<(i32, usize, bool, bool, bool)> = std::iter::once(current)
            .filter(|c| *c > 0)
            .chain(neighbours.iter().map(|n| n.0))
            .map(|t| (t, review.members.get(&t).map_or(0, Vec::len), review.done.contains(&t), review.hidden.contains(&t), review.faded.contains(&t)))
            .collect();
        let all: Vec<(i32, usize, bool)> = review.members.iter().map(|(&t, m)| (t, m.len(), review.done.contains(&t))).collect();
        let (mut reach, mut show_rest, mut whole_plot, mut slab, mut slab_on, mut outline_on) = (review.reach, review.show_rest, review.whole_plot, review.slab, review.slab_on, review.outline_on);
        let (has_outline, gap_step, spacing, extent) = (review.outline.is_some(), review.gap_step, review.spacing, review.extent());
        let others_hidden = !neighbours.is_empty() && neighbours.iter().all(|n| review.hidden.contains(&n.0));
        let others_faded = !neighbours.is_empty() && neighbours.iter().all(|n| review.faded.contains(&n.0));

        ui.heading("Edit segmentation");
        ui.weak(format!("{name}: {changes} changes"));
        let fraction = if total > 0 { done_count as f32 / total as f32 } else { 0.0 };
        ui.add(egui::ProgressBar::new(fraction).text(format!("{done_count}/{total} trees ({:.0} %) done", 100.0 * fraction)));
        ui.horizontal(|ui| {
            if ui.add_enabled(can_undo, egui::Button::new("Undo")).on_hover_text("Ctrl+Z").clicked() {
                self.undo_edit();
            }
            if ui.add_enabled(can_redo, egui::Button::new("Redo")).on_hover_text("Ctrl+Shift+Z").clicked() {
                self.redo_edit();
            }
            if ui.button("Finish editing").on_hover_text("Brings the tree table up to date and clears the results computed from the old labels").clicked() {
                self.finish_editing();
            }
        });
        if self.editing.is_none() {
            return;
        }
        ui.separator();

        ui.label("Tool");
        ui.horizontal_wrapped(|ui| {
            for (tool, label, tip) in [
                (Tool::Navigate, "Navigate  Esc", "Left button turns the view, right slides it, the wheel zooms; double-click a point to turn about it"),
                (Tool::Lasso, "Lasso  Q", "Drag a loop round points to select them; Shift adds to the selection"),
                (Tool::LassoCurrent, "In tree  W", "A lasso that takes only points of the tree under review: a clean patch out of an overlapping crown"),
                (Tool::Cluster, "Cluster  E", "Click a point to take the patch of its tree that is physically joined to it; click the same spot again to loosen the gap and grow it"),
            ] {
                if ui.selectable_label(self.edit_tool == tool, label).on_hover_text(tip).clicked() && self.edit_tool != tool {
                    self.set_tool(tool);
                }
            }
        });
        if self.edit_tool == Tool::Cluster {
            ui.horizontal(|ui| {
                ui.label(format!("Gap {} x spacing ({:.3} m)", GAP_STEPS[gap_step], GAP_STEPS[gap_step] * spacing)).on_hover_text("How wide a hole still counts as joined, in multiples of the typical distance between points");
                if ui.small_button("tighter  R").clicked() {
                    self.set_gap(gap_step as isize - 1);
                }
                if ui.small_button("looser  T").clicked() {
                    self.set_gap(gap_step as isize + 1);
                }
            });
        }
        ui.separator();

        ui.horizontal(|ui| {
            if current > 0 {
                let (r, _) = ui.allocate_exact_size(egui::vec2(12.0, 12.0), egui::Sense::hover());
                ui.painter().rect_filled(r, 2.0, tree_colour(current));
                ui.strong(format!("Tree {current}"));
                ui.weak(format!("{current_points} points{}", if current_done { ", done" } else { "" }));
            } else {
                ui.strong("No tree");
                ui.weak("select points and split them off (S) to make one");
            }
        });
        ui.horizontal(|ui| {
            if ui.add_enabled(total > 1, egui::Button::new("Previous  Z")).clicked() {
                self.step_tree(-1);
            }
            if ui.add_enabled(total > 1, egui::Button::new("Next  V")).clicked() {
                self.step_tree(1);
            }
            if ui.add_enabled(current > 0, egui::Button::new("Done  Space")).on_hover_text("Mark this tree done and move to the nearest one that is not").clicked() {
                self.mark_done();
            }
        });
        ui.add_space(2.0);
        ui.horizontal(|ui| {
            ui.label(format!("{selected} points selected"));
            if ui.small_button("Invert  B").on_hover_text("Within what is on display; with nothing selected, everything shown").clicked() {
                self.invert_selection();
            }
            if ui.add_enabled(selected > 0, egui::Button::new("Clear").small()).clicked() {
                self.clear_selection();
            }
        });
        ui.horizontal_wrapped(|ui| {
            if ui.add_enabled(selected > 0 && current > 0, egui::Button::new("Add  A")).on_hover_text("Add the selection to this tree: a missing branch, a fragment split from it, unassigned canopy").clicked() {
                self.add_selection();
            }
            if ui.add_enabled(selected > 0, egui::Button::new("Split  S")).on_hover_text("Split the selection off as a new tree, which joins the queue not done").clicked() {
                self.split_selection();
            }
            let whole = if selected == 0 { " (the whole tree)" } else { "" };
            if ui.add_enabled(selected > 0 || current > 0, egui::Button::new("Unassign  D")).on_hover_text(format!("Return the selection{whole} to the unassigned points")).clicked() {
                self.unassign_selection();
            }
            if ui.add_enabled(selected > 0 || current > 0, egui::Button::new("Noise  X")).on_hover_text(format!("Mark the selection{whole} as noise: not a tree, and not offered again as one")).clicked() {
                self.noise_selection();
            }
        });
        ui.add_space(4.0);
        ui.label("Move selection into a tree");
        if neighbours.is_empty() {
            ui.weak("No tree comes within reach of this one.");
        }
        ui.horizontal_wrapped(|ui| {
            for (k, (tree, distance)) in neighbours.iter().enumerate() {
                let label = if k < KEYED { format!("{}  tree {tree}", k + 1) } else { format!("tree {tree}") };
                let button = egui::Button::new(egui::RichText::new(label).color(Color32::BLACK)).fill(tree_colour(*tree));
                if ui.add_enabled(selected > 0, button).on_hover_text(format!("Comes within {distance:.2} m of this tree")).clicked() {
                    self.move_selection(k);
                }
            }
        });
        ui.horizontal(|ui| {
            ui.label("Listed above: trees within");
            if ui.add(egui::DragValue::new(&mut reach).range(0.05..=20.0).speed(0.05).suffix(" m")).changed() {
                self.with_review(|r, xyz, labels| {
                    r.reach = reach;
                    r.neighbours = r.neighbours_of(xyz, r.current);
                    r.show(xyz, labels);
                });
                self.drop_hidden_selection();
            }
        });
        ui.separator();

        ui.label("View");
        if ui.checkbox(&mut show_rest, "Unassigned and noise points  F").changed() {
            self.with_review(|r, _, _| r.show_rest = show_rest);
            self.reshow();
        }
        ui.horizontal(|ui| {
            if ui.selectable_label(others_hidden, "Hide others  G").on_hover_text("Hide every loaded tree but this one; hidden points cannot be selected").clicked() {
                self.toggle_others(false);
            }
            if ui.selectable_label(others_faded, "Fade others  Shift+G").on_hover_text("Draw every loaded tree but this one faintly; faded points can still be selected").clicked() {
                self.toggle_others(true);
            }
        });
        if ui.checkbox(&mut whole_plot, "Every tree of the plot").on_hover_text("Rather than this tree with its neighbours").changed() {
            self.with_review(|r, _, _| r.whole_plot = whole_plot);
            self.reshow();
        }
        ui.horizontal(|ui| {
            let mut changed = ui.checkbox(&mut slab_on, "Cross section  C").changed();
            let toggled = changed;
            for (k, axis) in ["X", "Y", "Z"].into_iter().enumerate() {
                if ui.selectable_label(slab.axis == k, axis).clicked() && slab.axis != k {
                    slab.axis = k;
                    if let Some((lo, hi)) = extent {
                        (slab.lo, slab.hi) = (lo[k], hi[k]);
                    }
                    changed = true;
                }
            }
            if toggled {
                self.toggle_slab();
            } else if changed {
                self.with_review(|r, _, _| r.slab = slab);
                self.reshow();
            }
        });
        if slab_on {
            if let Some((lo, hi)) = extent {
                let k = slab.axis;
                let (mut a, mut b) = (slab.lo, slab.hi);
                let mut changed = false;
                ui.horizontal(|ui| {
                    ui.label("from");
                    changed |= ui.add(egui::DragValue::new(&mut a).range(lo[k] - 1.0..=hi[k] + 1.0).speed(0.05).fixed_decimals(2)).changed();
                    ui.label("to");
                    changed |= ui.add(egui::DragValue::new(&mut b).range(lo[k] - 1.0..=hi[k] + 1.0).speed(0.05).fixed_decimals(2)).changed();
                    ui.label("m");
                });
                if changed {
                    self.with_review(|r, _, _| (r.slab.lo, r.slab.hi) = (a.min(b), a.max(b)));
                    self.reshow();
                }
            }
        }
        ui.horizontal(|ui| {
            if ui.add_enabled(has_outline, egui::Checkbox::new(&mut outline_on, "Outline section  Shift+C")).changed() {
                self.with_review(|r, _, _| r.outline_on = outline_on);
                self.reshow();
            }
            if ui.selectable_label(self.edit_tool == Tool::Outline, "Draw  Shift+Q").on_hover_text("Drag round the region to keep on display; it is fixed to the points, so the view can turn afterwards").clicked() {
                self.set_tool(Tool::Outline);
            }
        });
        ui.separator();

        ui.label("This tree and its neighbours");
        egui::Grid::new("loaded trees").num_columns(5).striped(true).show(ui, |ui| {
            ui.weak("done");
            ui.weak("tree");
            ui.weak("points");
            ui.weak("hide");
            ui.weak("fade");
            ui.end_row();
            for (tree, points, mut done, mut hidden, mut faded) in loaded {
                if ui.checkbox(&mut done, "").changed() {
                    self.with_review(|r, _, _| if done { r.done.insert(tree) } else { r.done.remove(&tree) });
                }
                let text = egui::RichText::new(format!("{tree}")).color(tree_colour(tree));
                if ui.selectable_label(tree == current, text).on_hover_text("Review this tree").clicked() && tree != current {
                    self.go_to_tree(tree);
                }
                ui.label(format!("{points}"));
                if ui.checkbox(&mut hidden, "").changed() {
                    self.with_review(|r, _, _| if hidden { r.hidden.insert(tree) } else { r.hidden.remove(&tree) });
                    self.reshow();
                }
                if ui.checkbox(&mut faded, "").changed() {
                    self.with_review(|r, _, _| if faded { r.faded.insert(tree) } else { r.faded.remove(&tree) });
                }
                ui.end_row();
            }
        });
        ui.separator();

        ui.label("All trees");
        let row_height = ui.text_style_height(&egui::TextStyle::Body) + 4.0;
        egui::ScrollArea::vertical().id_salt("all trees").max_height(220.0).auto_shrink([false, true]).show_rows(ui, row_height, all.len(), |ui, rows| {
            for (tree, points, done) in &all[rows] {
                let text = format!("{tree:>6}   {points:>9} points{}", if *done { "   done" } else { "" });
                let mut text = egui::RichText::new(text).monospace();
                if *done {
                    text = text.color(Color32::from_rgb(120, 200, 130));
                }
                if ui.selectable_label(*tree == current, text).clicked() && *tree != current {
                    self.go_to_tree(*tree);
                }
            }
        });
        if !self.edit_status.is_empty() {
            ui.separator();
            ui.weak(&self.edit_status);
        }
    }
}
