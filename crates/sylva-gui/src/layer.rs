// Sylva: LiDAR processing for forest ecology and remote sensing research.
// Copyright (C) 2026 Tim Devereux, The University of Queensland.
// Free software under the GNU General Public License v3.0 or later;
// see the LICENSE file. There is no warranty, to the extent permitted by law.
//! A layer: one point cloud, how it is coloured, and what has been measured on it.

use std::path::PathBuf;
use std::sync::Arc;

use rayon::prelude::*;
use sylva_rs::trees::Tree;
use sylva_rs::{Attr, PointCloud, Raster};

use crate::colour::{self, Ramp};
use crate::render::{GpuCloud, GpuLines};

/// What the colour of a point is taken from.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Source {
    /// One colour for the whole layer.
    Solid,
    /// The `red`, `green` and `blue` attributes.
    Rgb,
    /// The z coordinate.
    Elevation,
    /// A named attribute.
    Attr(String),
}

/// How a layer is coloured.
#[derive(Debug, Clone, PartialEq)]
pub struct Style {
    pub source: Source,
    pub ramp: Ramp,
    /// Values mapped to the two ends of the ramp.
    pub min: f64,
    pub max: f64,
    /// Take `min` and `max` from the 2nd and 98th percentiles of the values.
    pub auto_range: bool,
    /// Treat the values as labels, each with its own colour.
    pub labels: bool,
    pub solid: [u8; 3],
    /// Draw only the points whose value lies in this range, ends included;
    /// a point without a value is then not drawn. None draws them all.
    pub show: Option<(f64, f64)>,
}

/// How the values a layer is coloured by are spread: counts in equal bins
/// from the lowest value to the highest, over every point of the cloud.
#[derive(Debug, Clone, PartialEq)]
pub struct Histogram {
    pub lo: f64,
    pub hi: f64,
    pub counts: Vec<u64>,
    /// Points without a value (not a number).
    pub missing: u64,
}

impl Histogram {
    /// Bins of a histogram.
    pub const BINS: usize = 256;

    /// The histogram of `n` values; None when none of them is a number.
    pub fn of(n: usize, value: impl Fn(usize) -> f64 + Sync) -> Option<Histogram> {
        let (lo, hi, missing) = (0..n)
            .into_par_iter()
            .fold(|| (f64::INFINITY, f64::NEG_INFINITY, 0u64), |(lo, hi, missing), i| {
                let v = value(i);
                if v.is_finite() {
                    (lo.min(v), hi.max(v), missing)
                } else {
                    (lo, hi, missing + 1)
                }
            })
            .reduce(|| (f64::INFINITY, f64::NEG_INFINITY, 0), |a, b| (a.0.min(b.0), a.1.max(b.1), a.2 + b.2));
        if lo > hi {
            return None;
        }
        let scale = if hi > lo { Self::BINS as f64 / (hi - lo) } else { 0.0 };
        let counts = (0..n)
            .into_par_iter()
            .fold(|| vec![0u64; Self::BINS], |mut counts, i| {
                let v = value(i);
                if v.is_finite() {
                    counts[(((v - lo) * scale) as usize).min(Self::BINS - 1)] += 1;
                }
                counts
            })
            .reduce(|| vec![0u64; Self::BINS], |mut a, b| {
                a.iter_mut().zip(&b).for_each(|(x, y)| *x += y);
                a
            });
        Some(Histogram { lo, hi, counts, missing })
    }

    /// The values at the two ends of a bin.
    pub fn bin(&self, k: usize) -> (f64, f64) {
        let width = (self.hi - self.lo) / Self::BINS as f64;
        (self.lo + k as f64 * width, self.lo + (k + 1) as f64 * width)
    }
}

/// Attributes that hold labels rather than measurements.
pub fn is_label_name(name: &str) -> bool {
    let n = name.to_ascii_lowercase();
    n == "classification" || n == "wood" || n == "m3c2_significant" || n == "label" || n == "labels" || n == "cluster" || n == "segment" || n.ends_with("_id") || n == "id" || n.ends_with("_label")
}

/// Something a layer holds: its points, or a result made from them. A product
/// is listed under its layer, can be shown or hidden where it is drawn, and
/// can be removed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Product {
    Points,
    Terrain,
    Stems,
    Models,
    Leaves,
    Survey,
    /// Where the scanner stood.
    Scanners,
    Change,
    /// A chart, by its place among the layer's charts.
    Chart(usize),
    /// An image, by its place among the layer's images.
    Picture(usize),
}

impl Product {
    /// Drawn in the view, and so able to be hidden.
    pub fn drawn(self) -> bool {
        matches!(self, Product::Points | Product::Terrain | Product::Stems | Product::Models | Product::Leaves | Product::Survey | Product::Scanners)
    }
}

/// A tree taken out of a layer by hand, with what puts it back.
#[derive(Debug, Clone)]
pub struct TakenTree {
    tree: Tree,
    /// Its place in the list.
    at: usize,
    crown: Option<[f64; 4]>,
    reviewed: bool,
    /// The points that carried its label.
    points: Vec<u32>,
    model: TakenModel,
}

/// The entries of a tree in the structure models.
#[derive(Debug, Clone, Default)]
pub struct TakenModel {
    rows: Option<Vec<sylva_rs::qsm::ops::Row>>,
    buttress: Option<sylva_rs::qsm::buttress::Buttress>,
    skipped: Option<String>,
    points: Option<usize>,
    height: Option<f64>,
}

/// A product removed from a layer, held so that it can be put back.
#[derive(Debug, Clone)]
pub enum Taken {
    Terrain(Raster),
    Stems { trees: Vec<Tree>, crowns: std::collections::BTreeMap<i64, [f64; 4]>, selected: Option<i64> },
    Models(Box<crate::analysis::QsmSet>),
    Leaves(Arc<sylva_rs::leaves::LeafMesh>),
    Survey(Box<crate::survey::Survey>),
    Scanners(Vec<crate::scanners::Scanner>),
    Change(Box<crate::epochs::EpochChange>),
    /// A chart or an image, with its place among the others.
    Chart(usize, crate::analysis::Chart),
    Picture(usize, crate::pulses::Picture),
}

impl Taken {
    /// The product this was, a chart or an image at the place it will return to.
    fn product(&self) -> Product {
        match self {
            Taken::Terrain(_) => Product::Terrain,
            Taken::Stems { .. } => Product::Stems,
            Taken::Models(_) => Product::Models,
            Taken::Leaves(_) => Product::Leaves,
            Taken::Survey(_) => Product::Survey,
            Taken::Scanners(_) => Product::Scanners,
            Taken::Change(_) => Product::Change,
            Taken::Chart(k, _) => Product::Chart(*k),
            Taken::Picture(k, _) => Product::Picture(*k),
        }
    }
}

/// A stem added or deleted by hand, or a product removed, as the undo and redo lists hold it.
#[derive(Debug, Clone)]
pub enum StemEdit {
    Added(Tree),
    Deleted(Box<TakenTree>),
    /// In the redo list: the tree to delete again.
    Redelete(i64),
    /// The structure model of one tree, deleted while the tree stays.
    ModelDeleted(i64, Box<TakenModel>),
    /// In the redo list: the tree whose model to delete again.
    RedeleteModel(i64),
    /// A whole product removed from the layer.
    Removed(Box<Taken>),
    /// In the redo list: the product to remove again.
    Reremove(Product),
}

/// Why the steps that work tree by tree do not run on outdated labels.
pub const OUTDATED_LABELS: &str = "the stems were detected again since the points were labelled, so that tree_id names other trees: segment the trees again first";

impl StemEdit {
    /// A stem added or deleted, rather than a product removed.
    fn is_stem(&self) -> bool {
        matches!(self, StemEdit::Added(_) | StemEdit::Deleted(_))
    }
}

pub struct Layer {
    pub id: u64,
    pub name: String,
    pub path: Option<PathBuf>,
    pub cloud: Arc<PointCloud>,
    pub visible: bool,
    pub style: Style,
    /// Corners of the cloud, None if it has no finite point.
    pub bounds: Option<([f64; 3], [f64; 3])>,
    /// Indices of the points shown, in the order they are drawn: a random
    /// order, so that any leading part of it thins the cloud evenly.
    pub order: Vec<u32>,
    pub gpu: Option<GpuCloud>,
    pub colours_stale: bool,
    /// Stems found on this layer.
    pub trees: Vec<Tree>,
    pub selected_tree: Option<i64>,
    /// Terrain model the heights of this layer were taken from.
    pub dtm: Option<Raster>,
    pub overlay: Option<GpuLines>,
    pub overlay_stale: bool,
    /// Draw the points; off to look at the structure models alone.
    pub show_points: bool,
    /// The drawn products that are switched off. The terrain model starts among them.
    pub hidden: std::collections::BTreeSet<Product>,
    /// Stems added and deleted by hand, to undo, and those undone, to redo.
    stem_undo: Vec<StemEdit>,
    stem_redo: Vec<StemEdit>,
    /// Structure models of the layer's trees, and their meshes on the GPU.
    pub qsm: Option<Box<crate::analysis::QsmSet>>,
    pub qsm_gpu: Vec<GpuLines>,
    pub qsm_stale: bool,
    /// The tree whose model is drawn marked as selected.
    pub qsm_marked: Option<i64>,
    /// Crown area, base height, depth and diameter per tree.
    pub crowns: std::collections::BTreeMap<i64, [f64; 4]>,
    /// Charts computed from this layer, the latest of each kind.
    pub charts: Vec<crate::analysis::Chart>,
    /// The coregistration this layer is the merged cloud of.
    pub survey: Option<Box<crate::survey::Survey>>,
    /// The pulses this layer's points are the echoes of, in order.
    pub shots: Option<Arc<sylva_rs::Shots>>,
    /// The ray-traced grid this layer's points are the sampled voxels of.
    pub voxels: Option<Arc<sylva_rs::voxel::RayVoxels>>,
    /// Pictures computed from this layer, the latest of each kind.
    pub pictures: Vec<crate::pulses::Picture>,
    /// Leaves placed on the structure models, and their mesh on the GPU.
    pub leaves: Option<Arc<sylva_rs::leaves::LeafMesh>>,
    pub leaves_gpu: Vec<GpuLines>,
    pub leaves_stale: bool,
    /// Change from this layer to a later epoch of it.
    pub epochs: Option<Box<crate::epochs::EpochChange>>,
    /// Points chosen for a segmentation edit, as indices into the cloud.
    pub selection: Vec<u32>,
    /// The review of the segmentation while it is edited by hand: the tree
    /// looked at, what is on display with it, and the trees done.
    pub review: Option<Box<crate::segedit::Review>>,
    /// The trees marked done in earlier rounds of editing.
    pub reviewed: std::collections::BTreeSet<i32>,
    /// The segmentation edits made, for undoing them.
    pub history: crate::segedit::History,
    /// The labels were edited since the tree records were last brought up to date.
    pub labels_edited: bool,
    /// The points hold work that is in no file: attributes computed or labels edited since they were read or saved.
    pub unsaved: bool,
    /// The products made or changed since they were last written to a file,
    /// each with a number that tells one making of it from the next.
    marks: std::collections::BTreeMap<Product, u64>,
    next_mark: u64,
    /// The marks as they stood when the project being saved was gathered.
    saving: std::collections::BTreeMap<Product, u64>,
    /// Where the scanner stood, as the pulses or a file say. A coregistration keeps its own.
    pub scanners: Vec<crate::scanners::Scanner>,
    /// The tree labels were corrected by hand, in the segmentation editor.
    pub labels_by_hand: bool,
    /// Stems were added or deleted by hand, in edits that can no longer be undone singly.
    pub stems_by_hand: bool,
    /// The stems were detected again after the points were labelled: `tree_id`
    /// names the trees before, and says nothing of the trees in the list.
    pub labels_outdated: bool,
    /// The spread of the values the layer is coloured by, with what it was
    /// taken from; dropped when the values change.
    histogram: Option<(Source, Option<Histogram>)>,
}

/// `budget` of the indices `0..n` in random order (all of them if `n <= budget`).
pub fn display_order(n: usize, budget: usize, seed: u64) -> Vec<u32> {
    let n = n.min(u32::MAX as usize);
    let keep = n.min(budget);
    let mut idx: Vec<u32> = (0..n as u32).collect();
    let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    for i in 0..keep.min(n.saturating_sub(1)) {
        // xorshift64*
        state ^= state >> 12;
        state ^= state << 25;
        state ^= state >> 27;
        let r = state.wrapping_mul(0x2545_F491_4F6C_DD1D);
        let j = i + (r % (n - i) as u64) as usize;
        idx.swap(i, j);
    }
    idx.truncate(keep);
    idx.shrink_to_fit();
    idx
}

impl Layer {
    pub fn new(id: u64, name: String, path: Option<PathBuf>, cloud: Arc<PointCloud>, budget: usize) -> Layer {
        let order = display_order(cloud.len(), budget, id);
        let bounds = finite_bounds(&cloud);
        let mut layer = Layer {
            id,
            name,
            path,
            cloud,
            visible: true,
            style: Style { source: Source::Elevation, ramp: Ramp::Viridis, min: 0.0, max: 1.0, auto_range: true, labels: false, solid: [200, 200, 200], show: None },
            bounds,
            order,
            gpu: None,
            colours_stale: true,
            trees: Vec::new(),
            selected_tree: None,
            dtm: None,
            overlay: None,
            overlay_stale: true,
            show_points: true,
            hidden: [Product::Terrain].into(),
            stem_undo: Vec::new(),
            stem_redo: Vec::new(),
            qsm: None,
            qsm_gpu: Vec::new(),
            qsm_stale: false,
            qsm_marked: None,
            crowns: Default::default(),
            charts: Vec::new(),
            survey: None,
            shots: None,
            voxels: None,
            pictures: Vec::new(),
            leaves: None,
            leaves_gpu: Vec::new(),
            leaves_stale: false,
            epochs: None,
            selection: Vec::new(),
            review: None,
            reviewed: Default::default(),
            history: Default::default(),
            labels_edited: false,
            unsaved: false,
            marks: Default::default(),
            next_mark: 0,
            saving: Default::default(),
            scanners: Vec::new(),
            labels_by_hand: false,
            stems_by_hand: false,
            labels_outdated: false,
            histogram: None,
        };
        layer.style.source = layer.default_source();
        layer
    }

    fn default_source(&self) -> Source {
        if self.has_rgb() {
            Source::Rgb
        } else if self.cloud.attr("height").is_some() {
            Source::Attr("height".into())
        } else {
            Source::Elevation
        }
    }

    pub fn has_rgb(&self) -> bool {
        ["red", "green", "blue"].iter().all(|n| self.cloud.attr(n).is_some())
    }

    /// Colour by `source`, with the range and label setting that suit it.
    pub fn set_source(&mut self, source: Source) {
        self.style.labels = matches!(&source, Source::Attr(n) if is_label_name(n));
        self.style.ramp = match &source {
            Source::Attr(n) if n == "intensity" || n == "reflectance" => Ramp::Greys,
            _ => Ramp::Viridis,
        };
        self.style.auto_range = true;
        // A range of one attribute means nothing for another.
        self.style.show = None;
        self.style.source = source;
        self.colours_stale = true;
    }

    /// The value the layer is coloured by at a point; None when it is
    /// coloured by no single value (one colour, or red, green and blue).
    pub fn value(&self, i: usize) -> Option<f64> {
        match &self.style.source {
            Source::Elevation => Some(self.cloud.xyz[i][2]),
            Source::Attr(name) => self.cloud.attr(name).map(|a| a.get_f64(i)),
            Source::Solid | Source::Rgb => None,
        }
    }

    /// Whether the range of values on show leaves a point out.
    pub fn hidden_by_range(&self, i: usize) -> bool {
        match (self.style.show, self.value(i)) {
            (Some((lo, hi)), Some(v)) => !(v >= lo && v <= hi),
            _ => false,
        }
    }

    /// The spread of the values the layer is coloured by, over all its
    /// points; None when it is coloured by no single value or none of the
    /// values is a number. It is counted once and kept until the values or
    /// what the layer is coloured by change.
    pub fn histogram(&mut self) -> Option<&Histogram> {
        if self.histogram.as_ref().is_none_or(|(source, _)| *source != self.style.source) {
            let cloud = &self.cloud;
            let made = match &self.style.source {
                Source::Elevation => Histogram::of(cloud.len(), |i| cloud.xyz[i][2]),
                Source::Attr(name) => cloud.attr(name).and_then(|a| Histogram::of(a.len(), |i| a.get_f64(i))),
                Source::Solid | Source::Rgb => None,
            };
            self.histogram = Some((self.style.source.clone(), made));
        }
        self.histogram.as_ref().and_then(|(_, h)| h.as_ref())
    }

    /// The values of the points changed: their spread is counted again when next asked for.
    pub fn values_changed(&mut self) {
        self.histogram = None;
    }

    /// The source still exists after the cloud changed; fall back if not.
    pub fn check_source(&mut self) {
        let ok = match &self.style.source {
            Source::Solid | Source::Elevation => true,
            Source::Rgb => self.has_rgb(),
            Source::Attr(n) => self.cloud.attr(n).is_some(),
        };
        if !ok {
            self.set_source(self.default_source());
        }
    }

    /// Positions of the shown points relative to `origin`, in display order.
    pub fn positions(&self, origin: [f64; 3]) -> Vec<[f32; 3]> {
        let xyz = &self.cloud.xyz;
        self.order
            .par_iter()
            .map(|&i| {
                let p = xyz[i as usize];
                [(p[0] - origin[0]) as f32, (p[1] - origin[1]) as f32, (p[2] - origin[2]) as f32]
            })
            .collect()
    }

    /// The colour of every displayed point, in display order: the style's,
    /// or while the segmentation is edited the editor's (see
    /// [`review_colours`](Self::review_colours)), with the selected points
    /// marked. With `auto_range` the range of the style is updated to the
    /// one used.
    pub fn colours(&mut self) -> Vec<[u8; 4]> {
        let mut out = match self.review_colours() {
            Some(colours) => colours,
            None => self.style_colours(),
        };
        if !self.selection.is_empty() {
            let mut chosen = vec![false; self.cloud.len()];
            for &i in &self.selection {
                chosen[i as usize] = true;
            }
            out.par_iter_mut().zip(self.order.par_iter()).for_each(|(c, &i)| {
                if chosen[i as usize] && c[3] != 0 {
                    *c = [255, 255, 255, 255];
                }
            });
        }
        out
    }

    /// Colours while the segmentation is edited: each tree its own colour,
    /// unassigned points grey and noise darker, faded trees dimmed, and the
    /// points not on display transparent, which hides them.
    fn review_colours(&self) -> Option<Vec<[u8; 4]>> {
        use crate::segedit::NOISE;
        const UNASSIGNED_COLOUR: [u8; 3] = [112, 115, 120];
        const NOISE_COLOUR: [u8; 3] = [66, 66, 72];
        const DIM: [f32; 3] = [38.0, 38.0, 42.0];
        let review = self.review.as_deref()?;
        let labels = self.labels()?;
        if review.shown.len() != labels.len() {
            return None;
        }
        Some(
            self.order
                .par_iter()
                .map(|&i| {
                    let l = labels[i as usize];
                    if !review.shown[i as usize] {
                        return [0, 0, 0, 0];
                    }
                    let c = if l > 0 {
                        crate::colour::label(l as i64)
                    } else if l == NOISE {
                        NOISE_COLOUR
                    } else {
                        UNASSIGNED_COLOUR
                    };
                    if l > 0 && review.faded.contains(&l) {
                        let mix = |k: usize| (0.3 * c[k] as f32 + 0.7 * DIM[k]) as u8;
                        return [mix(0), mix(1), mix(2), 255];
                    }
                    [c[0], c[1], c[2], 255]
                })
                .collect(),
        )
    }

    /// The tree label of every point as the editor holds it: the `tree_id`
    /// attribute as 32-bit integers, made so (or made, all zero) if it is
    /// not. 0 is no tree and -1 noise; other negative values count as no tree.
    pub fn labels_mut(&mut self) -> &mut Vec<i32> {
        self.histogram = None;
        let cloud = Arc::make_mut(&mut self.cloud);
        if !matches!(cloud.attrs.get("tree_id"), Some(Attr::I32(_))) {
            let labels: Vec<i32> = match cloud.attrs.get("tree_id") {
                Some(a) => (0..a.len()).map(|i| a.get_f64(i)).map(|v| if v == crate::segedit::NOISE as f64 { crate::segedit::NOISE } else { v.max(0.0) as i32 }).collect(),
                None => vec![0; cloud.xyz.len()],
            };
            cloud.attrs.insert("tree_id".into(), Attr::I32(labels));
        }
        match cloud.attrs.get_mut("tree_id") {
            Some(Attr::I32(v)) => v,
            _ => unreachable!("tree_id was just made 32-bit"),
        }
    }

    /// The tree labels, if the layer has them as the editor keeps them.
    pub fn labels(&self) -> Option<&[i32]> {
        match self.cloud.attr("tree_id") {
            Some(Attr::I32(v)) => Some(v),
            _ => None,
        }
    }

    fn style_colours(&mut self) -> Vec<[u8; 4]> {
        let cloud = &self.cloud;
        let order = &self.order;
        let rgba = |c: [u8; 3]| [c[0], c[1], c[2], 255];
        match &self.style.source {
            Source::Solid => vec![rgba(self.style.solid); order.len()],
            Source::Rgb => {
                let (Some(r), Some(g), Some(b)) = (cloud.attr("red"), cloud.attr("green"), cloud.attr("blue")) else {
                    return vec![rgba(self.style.solid); order.len()];
                };
                // Colour is stored in 16 bits by LAS and in 8 by most else; take whichever the values show.
                let step = (order.len() / 20_000).max(1);
                let peak = order.iter().step_by(step).map(|&i| r.get_f64(i as usize).max(g.get_f64(i as usize)).max(b.get_f64(i as usize))).fold(0.0, f64::max);
                let k = if peak > 255.0 { 255.0 / 65535.0 } else if peak <= 1.0 && peak > 0.0 && !matches!(r, Attr::U8(_) | Attr::U16(_)) { 255.0 } else { 1.0 };
                let byte = |v: f64| (v * k).round().clamp(0.0, 255.0) as u8;
                order.par_iter().map(|&i| [byte(r.get_f64(i as usize)), byte(g.get_f64(i as usize)), byte(b.get_f64(i as usize)), 255]).collect()
            }
            source => {
                let value: Box<dyn Fn(usize) -> f64 + Sync> = match source {
                    Source::Attr(name) => match cloud.attr(name) {
                        Some(a) => Box::new(move |i| a.get_f64(i)),
                        None => return vec![rgba(colour::NO_VALUE); order.len()],
                    },
                    _ => Box::new(|i| cloud.xyz[i][2]),
                };
                // A point outside the range on show is given a transparent colour, which hides it.
                let show = self.style.show;
                let seen = move |v: f64, c: [u8; 3]| match show {
                    Some((lo, hi)) if !(v >= lo && v <= hi) => [0, 0, 0, 0],
                    _ => [c[0], c[1], c[2], 255],
                };
                if self.style.labels {
                    return order.par_iter().map(|&i| {
                        let v = value(i as usize);
                        seen(v, if v.is_finite() { colour::label(v as i64) } else { colour::NO_VALUE })
                    }).collect();
                }
                if self.style.auto_range {
                    let step = (order.len() / 200_000).max(1);
                    let mut sample: Vec<f64> = order.iter().step_by(step).map(|&i| value(i as usize)).filter(|v| v.is_finite()).collect();
                    if !sample.is_empty() {
                        sample.sort_unstable_by(f64::total_cmp);
                        let at = |q: f64| sample[((sample.len() - 1) as f64 * q).round() as usize];
                        (self.style.min, self.style.max) = (at(0.02), at(0.98));
                    }
                }
                let (lo, hi, ramp) = (self.style.min, self.style.max, self.style.ramp);
                let span = if hi > lo { hi - lo } else { 1.0 };
                order.par_iter().map(|&i| {
                    let v = value(i as usize);
                    seen(v, if v.is_finite() { ramp.sample((v - lo) / span) } else { colour::NO_VALUE })
                }).collect()
            }
        }
    }

    /// Keep `chart`, in place of an earlier one of the same title.
    pub fn set_chart(&mut self, chart: crate::analysis::Chart) {
        self.charts.retain(|c| c.title != chart.title);
        self.charts.push(chart);
        self.mark(Product::Chart(0));
    }
}

/// Corners of the finite points of a cloud.
pub fn finite_bounds(cloud: &PointCloud) -> Option<([f64; 3], [f64; 3])> {
    let mut lo = [f64::INFINITY; 3];
    let mut hi = [f64::NEG_INFINITY; 3];
    for p in cloud.xyz.iter().filter(|p| p.iter().all(|v| v.is_finite())) {
        for k in 0..3 {
            lo[k] = lo[k].min(p[k]);
            hi[k] = hi[k].max(p[k]);
        }
    }
    (lo[0] <= hi[0]).then_some((lo, hi))
}

impl Layer {
    /// A product was made or changed: until it is written to a file it is work that can be lost.
    pub fn mark(&mut self, product: Product) {
        self.next_mark += 1;
        self.marks.insert(product, self.next_mark);
    }

    /// The mark of a product that is in no file, to be given back to [`Self::written`] once it is.
    pub fn marked(&self, product: Product) -> Option<u64> {
        self.marks.get(&product).copied()
    }

    /// A product was written to a file as it stood under `mark`. One that has changed since keeps its mark.
    pub fn written(&mut self, product: Product, mark: Option<u64>) {
        if mark.is_some() && self.marked(product) == mark {
            self.marks.remove(&product);
        }
    }

    /// The layer is being gathered into a project.
    pub fn begin_save(&mut self) {
        // A product that was removed is not in the project, and may be put back.
        let held: std::collections::BTreeSet<Product> = self.products().into_iter().map(|(p, _)| p).collect();
        self.saving = self.marks.iter().filter(|(p, _)| held.contains(p)).map(|(p, m)| (*p, *m)).collect();
    }

    /// The project that was gathered is in its file.
    pub fn end_save(&mut self) {
        for (product, mark) in std::mem::take(&mut self.saving) {
            self.written(product, Some(mark));
        }
    }

    /// What the layer holds that is in no file, each with what writes it. A
    /// project holds all of it. The charts share one mark, as do the images.
    pub fn unsaved_work(&self) -> Vec<&'static str> {
        let mut out = Vec::new();
        if self.unsaved {
            out.push("attributes of the points (Save layer as)");
        }
        for (product, held, what) in [
            (Product::Terrain, self.dtm.is_some(), "the terrain model (Export terrain model)"),
            (Product::Stems, !self.trees.is_empty(), "the tree table (Export CSV)"),
            (Product::Models, self.qsm.is_some(), "structure models (Export cylinders)"),
            (Product::Leaves, self.leaves.is_some(), "leaves (Export leaves)"),
            (Product::Change, self.epochs.is_some(), "the tree change (Export)"),
            (Product::Survey, self.survey.is_some(), "the coregistration (Save transforms)"),
            (Product::Chart(0), !self.charts.is_empty(), "charts"),
            (Product::Picture(0), !self.pictures.is_empty(), "images"),
        ] {
            if held && self.marks.contains_key(&product) {
                out.push(what);
            }
        }
        out
    }

    /// Whether removing the layer would lose work.
    pub fn holds_unsaved(&self) -> bool {
        !self.unsaved_work().is_empty()
    }

    /// The trees were found, labelled or numbered anew: what was computed
    /// for them as they were goes. The names of what went, for the log.
    pub fn clear_tree_results(&mut self) -> Vec<&'static str> {
        let mut cleared = Vec::new();
        if self.qsm.take().is_some() {
            self.qsm_gpu.clear();
            cleared.push("structure models");
        }
        if self.leaves.take().is_some() {
            self.leaves_gpu.clear();
            cleared.push("leaves");
        }
        if !self.crowns.is_empty() {
            self.crowns.clear();
            cleared.push("crown metrics");
        }
        if self.epochs.take().is_some() {
            cleared.push("tree change");
        }
        cleared
    }

    /// Whether stems were added or deleted by hand since they were last detected.
    pub fn stems_made_by_hand(&self) -> bool {
        self.stems_by_hand || self.stem_undo.iter().any(StemEdit::is_stem)
    }

    /// What would be lost, and is not quickly made again, if the stems
    /// (`stems`) or the tree labels (`labels`) were made anew, or, with
    /// neither, the trees renumbered.
    pub fn lost_with_trees(&self, stems: bool, labels: bool) -> Vec<String> {
        let mut lost = Vec::new();
        if stems && self.stems_made_by_hand() {
            lost.push("the stems added and deleted by hand".to_string());
        }
        if labels && self.labels_by_hand {
            lost.push("the tree labels corrected by hand".to_string());
        }
        if !self.reviewed.is_empty() {
            lost.push(format!("the marks of {} trees reviewed", self.reviewed.len()));
        }
        if let Some(set) = &self.qsm {
            lost.push(format!("{} structure models", set.models.models.len()));
        }
        if self.leaves.is_some() {
            lost.push("the leaves placed on the models".to_string());
        }
        if self.epochs.is_some() {
            lost.push("the tree change".to_string());
        }
        if !lost.is_empty() && !self.crowns.is_empty() {
            lost.push("the crown metrics".to_string());
        }
        lost
    }

    /// The products the layer holds, each with the name it is listed under.
    pub fn products(&self) -> Vec<(Product, String)> {
        let mut out = vec![(Product::Points, "Points".to_string())];
        if self.dtm.is_some() {
            out.push((Product::Terrain, "Terrain model".to_string()));
        }
        if !self.trees.is_empty() {
            out.push((Product::Stems, format!("Trees ({})", self.trees.len())));
        }
        if let Some(set) = &self.qsm {
            out.push((Product::Models, format!("Structure models ({})", set.models.models.len())));
        }
        if let Some(mesh) = &self.leaves {
            out.push((Product::Leaves, format!("Leaves ({})", mesh.n_leaves())));
        }
        if self.survey.is_some() {
            out.push((Product::Survey, "Coregistration".to_string()));
        }
        if !self.scanners.is_empty() {
            out.push((Product::Scanners, format!("Scanner positions ({})", self.scanners.len())));
        }
        if self.epochs.is_some() {
            out.push((Product::Change, "Tree change".to_string()));
        }
        out.extend(self.charts.iter().enumerate().map(|(k, c)| (Product::Chart(k), c.title.clone())));
        out.extend(self.pictures.iter().enumerate().map(|(k, p)| (Product::Picture(k), p.title.clone())));
        out
    }

    /// Every scanner position the layer knows of: those of its
    /// coregistration, and those from its pulses or a file.
    pub fn scanner_positions(&self) -> Vec<crate::scanners::Scanner> {
        let placed = self.survey.iter().flat_map(|s| s.scans.iter().zip(&s.scanners)).filter_map(|(scan, at)| at.map(|at| crate::scanners::Scanner { name: scan.name.clone(), at }));
        placed.chain(self.scanners.iter().cloned()).collect()
    }

    /// Whether a drawn product is switched on.
    pub fn shown(&self, product: Product) -> bool {
        match product {
            Product::Points => self.show_points,
            other => !self.hidden.contains(&other),
        }
    }

    pub fn set_shown(&mut self, product: Product, on: bool) {
        match product {
            Product::Points => self.show_points = on,
            other => {
                if on {
                    self.hidden.remove(&other);
                } else {
                    self.hidden.insert(other);
                }
                // The lines over the scene are built from what is shown.
                self.overlay_stale = true;
            }
        }
    }

    /// The stem a point lies on, for a point that carries no tree label (the
    /// trees are not segmented yet, or the point was left unassigned): the
    /// stem whose circle the point is nearest, if it is within the circle or
    /// a hand's breadth outside it. A stem's circle is known at breast height
    /// only, so a point high in a crown that stands over a stem is taken too.
    pub fn stem_at_point(&self, point: [f64; 3]) -> Option<i64> {
        const MARGIN: f64 = 0.1;
        self.trees
            .iter()
            .filter_map(|t| {
                let from_axis = (point[0] - t.x).hypot(point[1] - t.y);
                let radius = if t.dbh.is_finite() { 0.5 * t.dbh } else { 0.0 };
                (from_axis <= radius + MARGIN).then_some((from_axis - radius, t.tree_id))
            })
            .min_by(|a, b| a.0.total_cmp(&b.0))
            .map(|(_, id)| id)
    }

    /// Add a stem made by hand; it is the selected tree afterwards.
    pub fn add_tree(&mut self, tree: Tree) {
        self.stem_undo.push(StemEdit::Added(tree.clone()));
        self.stem_redo.clear();
        self.insert_tree(tree);
    }

    fn insert_tree(&mut self, tree: Tree) {
        self.mark(Product::Stems);
        self.selected_tree = Some(tree.tree_id);
        self.trees.push(tree);
        self.overlay_stale = true;
    }

    /// The number a new tree takes: one past the largest in the list or among the labels.
    pub fn next_tree_id(&self) -> i64 {
        let listed = self.trees.iter().map(|t| t.tree_id).max().unwrap_or(0);
        let labelled = self.cloud.attr("tree_id").map_or(0, |a| (0..a.len()).map(|i| a.get_f64(i)).filter(|v| v.is_finite()).fold(0.0, f64::max) as i64);
        listed.max(labelled).max(0) + 1
    }

    /// Delete a tree: its record, its crown and its structure model go, and
    /// the points labelled with it belong to no tree. The number of points
    /// let go, or None where the layer has no such tree.
    pub fn delete_tree(&mut self, tree_id: i64) -> Option<usize> {
        let taken = self.take_tree(tree_id)?;
        let freed = taken.points.len();
        self.stem_undo.push(StemEdit::Deleted(Box::new(taken)));
        self.stem_redo.clear();
        Some(freed)
    }

    /// Take a tree out of the layer, with all that is needed to put it back.
    fn take_tree(&mut self, tree_id: i64) -> Option<TakenTree> {
        let at = self.trees.iter().position(|t| t.tree_id == tree_id)?;
        let tree = self.trees.remove(at);
        self.mark(Product::Stems);
        let crown = self.crowns.remove(&tree_id);
        let reviewed = self.reviewed.remove(&(tree_id as i32));
        if self.selected_tree == Some(tree_id) {
            self.selected_tree = None;
        }
        let mut points = Vec::new();
        // Outdated labels of this number belong to another tree.
        if !self.labels_outdated && self.cloud.attr("tree_id").is_some() {
            for (i, label) in self.labels_mut().iter_mut().enumerate().filter(|(_, l)| **l as i64 == tree_id) {
                *label = crate::segedit::UNASSIGNED;
                points.push(i as u32);
            }
        }
        if !points.is_empty() {
            self.unsaved = true;
            self.colours_stale = true;
        }
        let model = self.take_model(tree_id);
        self.overlay_stale = true;
        Some(TakenTree { tree, at, crown, reviewed, points, model })
    }

    /// Take the entries of a tree out of the structure models.
    fn take_model(&mut self, tree_id: i64) -> TakenModel {
        let mut model = TakenModel::default();
        if let Some(set) = self.qsm.take() {
            let mut models = set.models;
            model.rows = models.models.iter().position(|(t, _)| *t == tree_id).map(|k| models.models.remove(k).1);
            model.buttress = models.buttresses.iter().position(|(t, _)| *t == tree_id).map(|k| models.buttresses.remove(k).1);
            model.skipped = models.skipped.iter().position(|(t, _)| *t == tree_id).map(|k| models.skipped.remove(k).1);
            model.points = models.points.iter().position(|(t, _)| *t == tree_id).map(|k| models.points.remove(k).1);
            model.height = models.heights.iter().position(|(t, _)| *t == tree_id).map(|k| models.heights.remove(k).1);
            self.qsm = Some(Box::new(crate::analysis::QsmSet::new(models)));
            self.qsm_stale = true;
            self.mark(Product::Models);
        }
        model
    }

    /// Put the entries of a tree back among the structure models, in the order of the tree numbers.
    fn put_model(&mut self, id: i64, model: TakenModel) {
        let Some(set) = self.qsm.take() else { return };
        let mut models = set.models;
        if let Some(rows) = model.rows {
            models.models.push((id, rows));
            models.models.sort_by_key(|(t, _)| *t);
        }
        if let Some(b) = model.buttress {
            models.buttresses.push((id, b));
            models.buttresses.sort_by_key(|(t, _)| *t);
        }
        if let Some(why) = model.skipped {
            models.skipped.push((id, why));
            models.skipped.sort_by_key(|(t, _)| *t);
        }
        if let Some(n) = model.points {
            models.points.push((id, n));
            models.points.sort_by_key(|(t, _)| *t);
        }
        if let Some(h) = model.height {
            models.heights.push((id, h));
            models.heights.sort_by_key(|(t, _)| *t);
        }
        self.qsm = Some(Box::new(crate::analysis::QsmSet::new(models)));
        self.qsm_stale = true;
        self.mark(Product::Models);
    }

    /// Delete the structure model of one tree; the tree and its points stay.
    /// False where the tree has no model.
    pub fn delete_model(&mut self, tree_id: i64) -> bool {
        if !self.qsm.as_ref().is_some_and(|set| set.models.models.iter().any(|(t, _)| *t == tree_id)) {
            return false;
        }
        let model = self.take_model(tree_id);
        self.stem_undo.push(StemEdit::ModelDeleted(tree_id, Box::new(model)));
        self.stem_redo.clear();
        true
    }

    /// Put back a tree that was taken out.
    fn restore_tree(&mut self, taken: TakenTree) {
        let TakenTree { tree, at, crown, reviewed, points, model } = taken;
        let id = tree.tree_id;
        if !points.is_empty() {
            let labels = self.labels_mut();
            for &i in &points {
                if let Some(label) = labels.get_mut(i as usize) {
                    *label = id as i32;
                }
            }
            self.unsaved = true;
            self.colours_stale = true;
        }
        if let Some(crown) = crown {
            self.crowns.insert(id, crown);
        }
        if reviewed {
            self.reviewed.insert(id as i32);
        }
        self.put_model(id, model);
        self.selected_tree = Some(id);
        self.trees.insert(at.min(self.trees.len()), tree);
        self.mark(Product::Stems);
        self.overlay_stale = true;
    }

    /// Whether a stem edit can be undone, and redone.
    pub fn stem_edits(&self) -> (bool, bool) {
        (!self.stem_undo.is_empty(), !self.stem_redo.is_empty())
    }

    /// Undo the last stem added or deleted by hand; what was undone, for the log.
    pub fn undo_stem(&mut self) -> Option<String> {
        match self.stem_undo.pop()? {
            StemEdit::Added(tree) => {
                let id = tree.tree_id;
                // Taken out as it stands now, so that the redo puts the same tree back.
                let now = self.take_tree(id).map_or(tree, |t| t.tree);
                self.stem_redo.push(StemEdit::Added(now));
                Some(format!("Undone: tree {id} was added"))
            }
            StemEdit::Deleted(taken) => {
                let id = taken.tree.tree_id;
                self.restore_tree(*taken);
                self.stem_redo.push(StemEdit::Redelete(id));
                Some(format!("Undone: tree {id} is back, with its points"))
            }
            StemEdit::ModelDeleted(id, model) => {
                self.put_model(id, *model);
                self.stem_redo.push(StemEdit::RedeleteModel(id));
                Some(format!("Undone: the structure model of tree {id} is back"))
            }
            StemEdit::Removed(taken) => {
                let product = taken.product();
                let what = self.put_product(*taken);
                self.stem_redo.push(StemEdit::Reremove(product));
                Some(format!("Undone: {what} back on the layer"))
            }
            StemEdit::Redelete(_) | StemEdit::RedeleteModel(_) | StemEdit::Reremove(_) => None,
        }
    }

    /// Do again the stem edit that was last undone.
    pub fn redo_stem(&mut self) -> Option<String> {
        match self.stem_redo.pop()? {
            StemEdit::Added(tree) => {
                let id = tree.tree_id;
                self.stem_undo.push(StemEdit::Added(tree.clone()));
                self.insert_tree(tree);
                Some(format!("Redone: tree {id} added"))
            }
            StemEdit::Redelete(id) => {
                let taken = self.take_tree(id)?;
                self.stem_undo.push(StemEdit::Deleted(Box::new(taken)));
                Some(format!("Redone: tree {id} deleted"))
            }
            StemEdit::RedeleteModel(id) => {
                let model = self.take_model(id);
                self.stem_undo.push(StemEdit::ModelDeleted(id, Box::new(model)));
                Some(format!("Redone: the structure model of tree {id} deleted"))
            }
            StemEdit::Reremove(product) => {
                let (taken, what) = self.take_product(product)?;
                self.stem_undo.push(StemEdit::Removed(Box::new(taken)));
                Some(format!("Redone: {what} removed"))
            }
            StemEdit::Deleted(_) | StemEdit::ModelDeleted(..) | StemEdit::Removed(_) => None,
        }
    }

    /// Forget the edits of the trees: they or their labels were made anew,
    /// and what was recorded no longer fits them. Products removed that do
    /// not rest on the trees can still be put back.
    pub fn forget_stem_edits(&mut self) {
        self.stems_by_hand = self.stems_made_by_hand();
        let rests_on_trees = |e: &StemEdit| !matches!(e, StemEdit::Removed(t) if !matches!(t.product(), Product::Stems | Product::Models | Product::Leaves | Product::Change));
        self.stem_undo.retain(|e| !rests_on_trees(e));
        self.stem_redo.clear();
    }

    /// Remove a product; what was removed, for the log, or None where the
    /// layer does not hold it. The points are the layer itself and stay, as
    /// do the attributes a step wrote to them (`height`, `tree_id`). The
    /// removal can be undone.
    pub fn remove_product(&mut self, product: Product) -> Option<String> {
        let (taken, what) = self.take_product(product)?;
        self.stem_undo.push(StemEdit::Removed(Box::new(taken)));
        self.stem_redo.clear();
        Some(what)
    }

    /// Take a product out of the layer, with what it was called for the log.
    fn take_product(&mut self, product: Product) -> Option<(Taken, String)> {
        let taken = match product {
            Product::Points => return None,
            Product::Terrain => self.dtm.take().map(|dtm| (Taken::Terrain(dtm), "the terrain model".to_string())),
            Product::Stems if !self.trees.is_empty() => {
                let n = self.trees.len();
                let taken = Taken::Stems { trees: std::mem::take(&mut self.trees), crowns: std::mem::take(&mut self.crowns), selected: self.selected_tree.take() };
                Some((taken, format!("{n} trees")))
            }
            Product::Stems => None,
            Product::Models => self.qsm.take().map(|set| {
                self.qsm_gpu.clear();
                let what = format!("{} structure models", set.models.models.len());
                (Taken::Models(set), what)
            }),
            Product::Leaves => self.leaves.take().map(|mesh| {
                self.leaves_gpu.clear();
                let what = format!("{} leaves", mesh.n_leaves());
                (Taken::Leaves(mesh), what)
            }),
            Product::Survey => self.survey.take().map(|survey| (Taken::Survey(survey), "the coregistration".to_string())),
            Product::Scanners => (!self.scanners.is_empty()).then(|| {
                let what = format!("{} scanner positions", self.scanners.len());
                (Taken::Scanners(std::mem::take(&mut self.scanners)), what)
            }),
            Product::Change => self.epochs.take().map(|change| (Taken::Change(change), "the tree change".to_string())),
            Product::Chart(k) => (k < self.charts.len()).then(|| {
                let chart = self.charts.remove(k);
                let what = format!("the chart '{}'", chart.title);
                (Taken::Chart(k, chart), what)
            }),
            Product::Picture(k) => (k < self.pictures.len()).then(|| {
                let picture = self.pictures.remove(k);
                let what = format!("the image '{}'", picture.title);
                (Taken::Picture(k, picture), what)
            }),
        };
        if taken.is_some() {
            self.overlay_stale = true;
        }
        taken
    }

    /// Put back a product that was taken out; what it is called, for the log.
    fn put_product(&mut self, taken: Taken) -> String {
        self.overlay_stale = true;
        match taken {
            Taken::Terrain(dtm) => {
                self.dtm = Some(dtm);
                "the terrain model".into()
            }
            Taken::Stems { trees, crowns, selected } => {
                let n = trees.len();
                (self.trees, self.crowns, self.selected_tree) = (trees, crowns, selected);
                format!("{n} trees")
            }
            Taken::Models(set) => {
                let n = set.models.models.len();
                self.qsm = Some(set);
                self.qsm_stale = true;
                format!("{n} structure models")
            }
            Taken::Leaves(mesh) => {
                let n = mesh.n_leaves();
                self.leaves = Some(mesh);
                self.leaves_stale = true;
                format!("{n} leaves")
            }
            Taken::Survey(survey) => {
                self.survey = Some(survey);
                "the coregistration".into()
            }
            Taken::Scanners(scanners) => {
                let what = format!("{} scanner positions", scanners.len());
                self.scanners = scanners;
                what
            }
            Taken::Change(change) => {
                self.epochs = Some(change);
                "the tree change".into()
            }
            Taken::Chart(k, chart) => {
                let what = format!("the chart '{}'", chart.title);
                self.charts.insert(k.min(self.charts.len()), chart);
                what
            }
            Taken::Picture(k, picture) => {
                let what = format!("the image '{}'", picture.title);
                self.pictures.insert(k.min(self.pictures.len()), picture);
                what
            }
        }
    }

    /// A tool made a product anew: one of its kind that was removed before
    /// is not put back over it, so its removal can no longer be undone.
    pub fn forget_removed(&mut self, product: Product) {
        let same = |p: Product| std::mem::discriminant(&p) == std::mem::discriminant(&product);
        self.stem_undo.retain(|e| !matches!(e, StemEdit::Removed(t) if same(t.product())));
        self.stem_redo.retain(|e| !matches!(e, StemEdit::Reremove(p) if same(*p)));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn display_order_is_a_permutation_or_a_distinct_subset() {
        let mut all = display_order(1000, 5000, 3);
        assert_eq!(all.len(), 1000);
        assert_ne!(all, (0..1000).collect::<Vec<u32>>());
        all.sort_unstable();
        assert_eq!(all, (0..1000).collect::<Vec<u32>>());

        let mut some = display_order(1000, 100, 3);
        assert_eq!(some.len(), 100);
        some.sort_unstable();
        some.dedup();
        assert_eq!(some.len(), 100);
        assert!(display_order(0, 10, 1).is_empty());
        assert_eq!(display_order(1, 10, 1), vec![0]);
    }

    fn layer(cloud: PointCloud) -> Layer {
        Layer::new(1, "t".into(), None, Arc::new(cloud), 1_000_000)
    }

    #[test]
    fn the_spread_of_the_values_is_counted_and_a_range_hides_the_rest() {
        // Heights 0, 1, ... 9 m, each a hundred times, and an attribute with a few values missing.
        let xyz: Vec<[f64; 3]> = (0..1000).map(|i| [i as f64 * 0.01, 0.0, (i % 10) as f64]).collect();
        let mut cloud = PointCloud::new(xyz);
        cloud.set_attr("reflectance", Attr::F32((0..1000).map(|i| if i % 250 == 0 { f32::NAN } else { -20.0 + 0.02 * i as f32 }).collect())).unwrap();
        let mut l = layer(cloud);
        l.set_source(Source::Elevation);
        let h = l.histogram().cloned().expect("heights have a spread");
        assert_eq!((h.lo, h.hi, h.missing, h.counts.len()), (0.0, 9.0, 0, Histogram::BINS));
        assert_eq!(h.counts.iter().sum::<u64>(), 1000);
        // Ten values a hundred times each: ten bins hold everything, the lowest value in the first and the highest in the last.
        assert_eq!((h.counts[0], h.counts[Histogram::BINS - 1], h.counts.iter().filter(|&&n| n > 0).count()), (100, 100, 10));
        assert_eq!(h.bin(0).0, 0.0);
        assert!((h.bin(Histogram::BINS - 1).1 - 9.0).abs() < 1e-12);

        // A range on show: the points outside it are drawn transparent, which hides them, and are not to be picked.
        l.style.show = Some((2.0, 4.0));
        let colours = l.colours();
        for (c, &i) in colours.iter().zip(&l.order) {
            let z = l.cloud.xyz[i as usize][2];
            assert_eq!(c[3] == 255, (2.0..=4.0).contains(&z), "z = {z}");
            assert_eq!(l.hidden_by_range(i as usize), !(2.0..=4.0).contains(&z));
        }
        assert_eq!(colours.iter().filter(|c| c[3] == 255).count(), 300);

        // Another attribute: counted afresh, without the range of the last; what has no value is counted apart and hidden by any range.
        l.set_source(Source::Attr("reflectance".into()));
        assert!(l.style.show.is_none());
        let h = l.histogram().cloned().unwrap();
        assert_eq!((h.missing, h.counts.iter().sum::<u64>()), (4, 996));
        assert!((h.lo + 19.98).abs() < 1e-5 && (h.hi + 0.02).abs() < 1e-5, "{} to {}", h.lo, h.hi);
        l.style.show = Some((h.lo, h.hi));
        assert!(l.hidden_by_range(0) && !l.hidden_by_range(1));
        assert_eq!(l.colours().iter().filter(|c| c[3] == 0).count(), 4);
        // New values are counted again.
        l.values_changed();
        assert!(l.histogram().is_some());
        // One colour for the layer, or its own colours: there is no value to spread.
        l.set_source(Source::Solid);
        assert!(l.histogram().is_none() && l.value(0).is_none() && !l.hidden_by_range(0));
        assert!(Histogram::of(3, |_| f64::NAN).is_none());
        // Every value the same: one bin holds them all.
        let flat = Histogram::of(5, |_| 2.5).unwrap();
        assert_eq!((flat.lo, flat.hi, flat.counts[0]), (2.5, 2.5, 5));
    }

    #[test]
    fn elevation_spans_the_ramp() {
        let mut l = layer(PointCloud::new((0..101).map(|i| [0.0, 0.0, i as f64]).collect()));
        assert_eq!(l.style.source, Source::Elevation);
        let c = l.colours();
        assert_eq!(c.len(), 101);
        assert_eq!((l.style.min, l.style.max), (2.0, 98.0));
        let lowest = l.order.iter().position(|&i| i == 0).unwrap();
        let highest = l.order.iter().position(|&i| i == 100).unwrap();
        assert_eq!(&c[lowest][..3], &Ramp::Viridis.sample(0.0));
        assert_eq!(&c[highest][..3], &Ramp::Viridis.sample(1.0));
    }

    #[test]
    fn sixteen_bit_colour_is_scaled_and_labels_get_label_colours() {
        let mut cloud = PointCloud::new(vec![[0.0; 3], [1.0; 3]]);
        cloud.set_attr("red", Attr::U16(vec![65535, 0])).unwrap();
        cloud.set_attr("green", Attr::U16(vec![0, 32768])).unwrap();
        cloud.set_attr("blue", Attr::U16(vec![0, 0])).unwrap();
        cloud.set_attr("tree_id", Attr::I64(vec![0, 7])).unwrap();
        let mut l = layer(cloud);
        assert_eq!(l.style.source, Source::Rgb);
        let c = l.colours();
        let order = l.order.clone();
        let at = |c: &[[u8; 4]], i: u32| c[order.iter().position(|&j| j == i).unwrap()];
        assert_eq!(at(&c, 0), [255, 0, 0, 255]);
        assert_eq!(at(&c, 1), [0, 128, 0, 255]);
        l.set_source(Source::Attr("tree_id".into()));
        assert!(l.style.labels);
        let c = l.colours();
        assert_eq!(&at(&c, 0)[..3], &colour::NO_VALUE);
        assert_eq!(&at(&c, 1)[..3], &colour::label(7));
    }
}
