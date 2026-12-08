// Sylva: LiDAR processing for forest ecology and remote sensing research.
// Copyright (C) 2026 Tim Devereux, The University of Queensland.
// Free software under the GNU General Public License v3.0 or later;
// see the LICENSE file. There is no warranty, to the extent permitted by law.
//! Every setting of the library's tools, for the "All settings" sections of
//! the panels. A setting carries the name it has in the library and, as its
//! explanation, what the library says of it, so that it reads the same here,
//! in the Python interface and in the guides. Each structure is taken apart
//! field by field: a setting added to the library does not compile here
//! until it has a row.

use std::path::PathBuf;

use eframe::egui;
use sylva_rs::change::points::Orientation;
use sylva_rs::io::rxp_mta::{MtaDecision, MtaMode};
use sylva_rs::voxel::{Attenuation, BeamSpec, Lad, WeightMethod};

/// A value that can be edited in a row.
pub trait Field {
    fn edit(&mut self, ui: &mut egui::Ui);
}

/// What a value starts from when it is switched on or added to a list.
pub trait Blank {
    fn blank() -> Self;
}

fn number<N: egui::emath::Numeric>(ui: &mut egui::Ui, value: &mut N) {
    let size = value.to_f64().abs();
    let (speed, decimals) = if N::INTEGRAL { ((size * 0.02).max(0.1), 0) } else { ((size * 0.01).max(1e-4), 9) };
    ui.add(egui::DragValue::new(value).speed(speed).max_decimals(decimals));
}

macro_rules! numbers {
    ($($t:ty),*) => {$(
        impl Field for $t {
            fn edit(&mut self, ui: &mut egui::Ui) {
                number(ui, self);
            }
        }
        impl Blank for $t {
            fn blank() -> Self {
                0 as $t
            }
        }
    )*};
}
numbers!(usize, i64, u64, u32, u8, f32);

impl Field for f64 {
    fn edit(&mut self, ui: &mut egui::Ui) {
        if self.is_finite() {
            number(ui, self);
        } else {
            // The library's way of saying that a value is not given, or that there is no limit.
            ui.horizontal(|ui| {
                ui.weak(if self.is_nan() { "not set" } else { "no limit" });
                if ui.small_button("set").clicked() {
                    *self = 0.0;
                }
            });
        }
    }
}

impl Blank for f64 {
    fn blank() -> Self {
        0.0
    }
}

impl Field for bool {
    fn edit(&mut self, ui: &mut egui::Ui) {
        ui.checkbox(self, "");
    }
}

impl Field for String {
    fn edit(&mut self, ui: &mut egui::Ui) {
        ui.add(egui::TextEdit::singleline(self).desired_width(140.0));
    }
}

impl Field for PathBuf {
    fn edit(&mut self, ui: &mut egui::Ui) {
        let mut text = self.to_string_lossy().into_owned();
        if ui.add(egui::TextEdit::singleline(&mut text).desired_width(200.0)).changed() {
            *self = PathBuf::from(text);
        }
    }
}

impl Blank for PathBuf {
    fn blank() -> Self {
        PathBuf::new()
    }
}

impl Field for [f64; 3] {
    fn edit(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            for v in self.iter_mut() {
                v.edit(ui);
            }
        });
    }
}

impl Blank for [f64; 3] {
    fn blank() -> Self {
        [0.0; 3]
    }
}

impl Field for (f64, f64) {
    fn edit(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            self.0.edit(ui);
            ui.weak("to");
            self.1.edit(ui);
        });
    }
}

impl Blank for (f64, f64) {
    fn blank() -> Self {
        (0.0, 0.0)
    }
}

impl Field for ([f64; 3], [f64; 3]) {
    fn edit(&mut self, ui: &mut egui::Ui) {
        ui.vertical(|ui| {
            self.0.edit(ui);
            self.1.edit(ui);
        });
    }
}

impl Blank for ([f64; 3], [f64; 3]) {
    fn blank() -> Self {
        ([0.0; 3], [1.0; 3])
    }
}

impl Field for BeamSpec {
    fn edit(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            ui.weak("diameter (m)");
            self.diameter.edit(ui);
            ui.weak("divergence (rad)");
            self.divergence.edit(ui);
        });
    }
}

impl Blank for BeamSpec {
    fn blank() -> Self {
        BeamSpec { diameter: 0.007, divergence: 0.00035 }
    }
}

/// Given or not: the box switches it on, from its blank value.
impl<T: Field + Blank> Field for Option<T> {
    fn edit(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            let mut given = self.is_some();
            if ui.checkbox(&mut given, "").changed() {
                *self = given.then(T::blank);
            }
            match self {
                Some(value) => value.edit(ui),
                None => {
                    ui.weak("not set");
                }
            }
        });
    }
}

impl<T: Field + Blank> Field for Vec<T> {
    fn edit(&mut self, ui: &mut egui::Ui) {
        ui.horizontal_wrapped(|ui| {
            for value in self.iter_mut() {
                value.edit(ui);
            }
            if ui.add_enabled(!self.is_empty(), egui::Button::new("−").small()).on_hover_text("Remove the last value").clicked() {
                self.pop();
            }
            if ui.small_button("+").on_hover_text("Add a value").clicked() {
                self.push(T::blank());
            }
        });
    }
}

impl<T: Field + Blank> Blank for Vec<T> {
    fn blank() -> Self {
        Vec::new()
    }
}

/// One of a few named values.
fn pick<T: PartialEq + Copy>(ui: &mut egui::Ui, value: &mut T, options: &[(T, &str, &str)]) {
    ui.horizontal_wrapped(|ui| {
        for (option, name, tip) in options {
            ui.selectable_value(value, *option, *name).on_hover_text(*tip);
        }
    });
}

impl Field for WeightMethod {
    fn edit(&mut self, ui: &mut egui::Ui) {
        pick(
            ui,
            self,
            &[
                (WeightMethod::Equal, "equal", "1 / n per echo of a pulse"),
                (WeightMethod::Full, "full", "The last echo carries the whole pulse"),
                (WeightMethod::First, "first", "The first echo carries the whole pulse"),
                (WeightMethod::Relative, "relative", "Proportional to echo intensity (equal when all are zero)"),
                (WeightMethod::Strongest, "strongest", "The most intense echo carries the whole pulse"),
            ],
        );
    }
}

impl Field for Lad {
    fn edit(&mut self, ui: &mut egui::Ui) {
        ui.vertical(|ui| {
            ui.horizontal_wrapped(|ui| {
                for (option, name, tip) in [
                    (Lad::Spherical, "spherical", "Leaf normals spread evenly over the sphere; G = 0.5 at every zenith"),
                    (Lad::Uniform, "uniform", "Every inclination equally likely"),
                    (Lad::Planophile, "planophile", "Mostly horizontal leaves (de Wit 1965)"),
                    (Lad::Erectophile, "erectophile", "Mostly vertical leaves"),
                    (Lad::Plagiophile, "plagiophile", "Mostly oblique leaves, around 45 degrees"),
                    (Lad::Extremophile, "extremophile", "Horizontal and vertical leaves, few oblique"),
                ] {
                    ui.selectable_value(self, option, name).on_hover_text(tip);
                }
                if ui.selectable_label(matches!(self, Lad::Ellipsoidal(_)), "ellipsoidal").on_hover_text("Campbell's (1990) ellipsoidal distribution with axis ratio chi").clicked() && !matches!(self, Lad::Ellipsoidal(_)) {
                    *self = Lad::Ellipsoidal(1.0);
                }
                if ui.selectable_label(matches!(self, Lad::TwoParamBeta(..)), "beta").on_hover_text("Two-parameter beta distribution of Goel and Strebel (1984); mu above nu leans towards horizontal leaves").clicked() && !matches!(self, Lad::TwoParamBeta(..)) {
                    *self = Lad::TwoParamBeta(1.101, 1.930);
                }
            });
            match self {
                Lad::Ellipsoidal(chi) => {
                    ui.horizontal(|ui| {
                        ui.weak("chi");
                        chi.edit(ui);
                    });
                }
                Lad::TwoParamBeta(mu, nu) => {
                    ui.horizontal(|ui| {
                        ui.weak("mu");
                        mu.edit(ui);
                        ui.weak("nu");
                        nu.edit(ui);
                    });
                }
                _ => {}
            }
        });
    }
}

impl Field for Vec<Attenuation> {
    fn edit(&mut self, ui: &mut egui::Ui) {
        ui.horizontal_wrapped(|ui| {
            for (option, name, tip) in [
                (Attenuation::Fpl, "free path", "Free path length: the maximum-likelihood estimate of Pimont et al. (2018) over the path travelled, with their bias correction"),
                (Attenuation::Ppl, "potential path", "Potential path length: the maximum-likelihood solve over the full voxel chords"),
                (Attenuation::Transmittance, "transmittance", "Beer-Lambert attenuation from the voxel's transmittance over the mean path across it"),
                (Attenuation::Bailey, "Bailey", "Bailey and Mahaffee (2017) per class; needs leaf and wood echoes and the inclination distributions"),
            ] {
                let mut on = self.contains(&option);
                if ui.checkbox(&mut on, name).on_hover_text(tip).changed() {
                    if on {
                        self.push(option);
                    } else {
                        self.retain(|a| *a != option);
                    }
                }
            }
        });
    }
}

impl Field for Orientation {
    fn edit(&mut self, ui: &mut egui::Ui) {
        ui.vertical(|ui| {
            let point = match self {
                Orientation::Direction(p) | Orientation::Towards(p) => *p,
            };
            ui.horizontal(|ui| {
                if ui.selectable_label(matches!(self, Orientation::Direction(_)), "direction").on_hover_text("Positive along this direction, for instance 0, 0, 1 for up").clicked() {
                    *self = Orientation::Direction(point);
                }
                if ui.selectable_label(matches!(self, Orientation::Towards(_)), "towards").on_hover_text("Pointing from each point towards this location, for instance the scanner").clicked() {
                    *self = Orientation::Towards(point);
                }
            });
            match self {
                Orientation::Direction(p) | Orientation::Towards(p) => p.edit(ui),
            }
        });
    }
}

impl Field for MtaMode {
    fn edit(&mut self, ui: &mut egui::Ui) {
        pick(
            ui,
            self,
            &[
                (MtaMode::Auto, "auto", "Use the shim when it can be found, otherwise plain reading (zone 1, no resolution)"),
                (MtaMode::Off, "off", "Plain reading"),
                (MtaMode::On, "on", "Require the shim; fail if it is missing"),
            ],
        );
    }
}

impl Field for MtaDecision {
    fn edit(&mut self, ui: &mut egui::Ui) {
        ui.vertical(|ui| {
            ui.horizontal(|ui| {
                if ui.selectable_label(matches!(self, MtaDecision::Default), "model").on_hover_text("The built-in learned model").clicked() {
                    *self = MtaDecision::Default;
                }
                if ui.selectable_label(matches!(self, MtaDecision::Rule), "rule").on_hover_text("The hand-written three-pass thresholds only").clicked() {
                    *self = MtaDecision::Rule;
                }
                if ui.selectable_label(matches!(self, MtaDecision::Model(_)), "file").on_hover_text("A model file in JSON").clicked() && !matches!(self, MtaDecision::Model(_)) {
                    *self = MtaDecision::Model(PathBuf::new());
                }
            });
            if let MtaDecision::Model(path) = self {
                path.edit(ui);
            }
        });
    }
}

/// The bounds a scan is read within: range, deviation, reflectance and amplitude.
impl Field for [(Option<f64>, Option<f64>); 4] {
    fn edit(&mut self, ui: &mut egui::Ui) {
        ui.vertical(|ui| {
            for (name, (low, high)) in ["range (m)", "deviation", "reflectance", "amplitude"].iter().zip(self.iter_mut()) {
                ui.horizontal(|ui| {
                    ui.weak(*name);
                    low.edit(ui);
                    ui.weak("to");
                    high.edit(ui);
                });
            }
        });
    }
}

fn name_label(ui: &mut egui::Ui, name: &str, tip: &str) {
    ui.label(egui::RichText::new(name).monospace()).on_hover_text(tip);
}

pub fn row<T: Field + ?Sized>(ui: &mut egui::Ui, name: &str, tip: &str, value: &mut T) {
    name_label(ui, name, tip);
    ui.scope(|ui| value.edit(ui)).response.on_hover_text(tip);
    ui.end_row();
}

/// A setting that is one of a few words.
pub fn choice(ui: &mut egui::Ui, name: &str, tip: &str, value: &mut String, options: &[&str]) {
    name_label(ui, name, tip);
    ui.horizontal(|ui| {
        for option in options {
            if ui.selectable_label(value == option, *option).clicked() {
                *value = (*option).to_string();
            }
        }
    });
    ui.end_row();
}

/// The settings of a structure held within another.
pub fn nested(ui: &mut egui::Ui, name: &str, tip: &str, body: impl FnOnce(&mut egui::Ui)) {
    egui::CollapsingHeader::new(egui::RichText::new(name).monospace()).id_salt(("all settings", name)).show(ui, body).header_response.on_hover_text(tip);
}

/// A section, closed at first, with every setting of a tool. True when its
/// button was pressed, on which the caller puts the settings back to what
/// the application starts with.
pub fn section(ui: &mut egui::Ui, salt: &str, body: impl FnOnce(&mut egui::Ui)) -> bool {
    let mut reset = false;
    egui::CollapsingHeader::new("All settings").id_salt(("all settings of", salt)).show(ui, |ui| {
        ui.horizontal(|ui| {
            ui.weak("Under the library's own names; hover for what each does.");
            reset = ui.small_button("Reset").on_hover_text("Put every setting of this tool back to what the application starts with").clicked();
        });
        body(ui);
    });
    reset
}

/// The leaf of [`sylva_rs::leaves::model::AddLeaves`]: its size; the outline is the library's blade.
fn leaf_shape(ui: &mut egui::Ui, p: &mut sylva_rs::leaves::model::LeafShape) {
    egui::Grid::new("all leaf_shape").num_columns(2).show(ui, |ui| {
        row(ui, "length", "Leaf length (m).", &mut p.length);
        row(ui, "width", "Leaf width (m).", &mut p.width);
    });
}

// ------------------------------------------------ settings of the tools here
//
// What a tool takes beside a structure of the library: the arguments of the
// functions it calls, under the names those have, and the tool's own choices.

use crate::analysis::{AngleSettings, CanopySettings, LeafSettings, QualitySettings, WoodSettings};

pub fn wood_settings(ui: &mut egui::Ui, p: &mut WoodSettings) {
    let WoodSettings { voxel_size, min_points, by_height, gbs } = p;
    egui::Grid::new("all wood").num_columns(2).show(ui, |ui| {
        row(ui, "voxel_size", "Each tree is thinned to this spacing before leaves and wood are separated (m), and each point takes the label of its nearest thinned neighbour; 0 uses every point.", voxel_size);
        row(ui, "min_points", "Trees with fewer points than this are left unseparated.", min_points);
        row(ui, "by_height", "Take the shell sizes (intervals) and the direction limit (max_angle) from the height of each tree, as the authors of the method do: 0.5 to 3 m shells and 27 degrees for trees 15 m or taller, 0.1 to 1 m and 45 degrees below that. Off: the two values of gbs below are used for every tree.", by_height);
    });
    nested(ui, "gbs", "The settings of the graph-based separation (Tian and Li 2022).", |ui| gbs_params(ui, gbs));
}

pub fn angle_settings(ui: &mut egui::Ui, p: &mut AngleSettings) {
    let AngleSettings { k, n_bins, min_height } = p;
    egui::Grid::new("all angles").num_columns(2).show(ui, |ui| {
        row(ui, "k", "Neighbours the local surface at each leaf point is fitted to. More smooths the angles; fewer follows small leaves and is noisier.", k);
        row(ui, "n_bins", "Bins of the distribution over 0 to 90 degrees.", n_bins);
        row(ui, "min_height", "Where the layer has heights, only points above this take part (m).", min_height);
    });
}

pub fn leaf_settings(ui: &mut egui::Ui, p: &mut LeafSettings) {
    let LeafSettings { add, voxel_size, res, area_k, measured_angles, angle_k, n_bins, de_wit } = p;
    egui::Grid::new("all leaves").num_columns(2).show(ui, |ui| {
        row(ui, "voxel_size", "Voxel size (m) of the grid the leaf area density is held on.", voxel_size);
        row(ui, "res", "Spacing (m) the leaf points are thinned to for the leaf area; 0 takes it from their own spacing.", res);
        row(ui, "k", "Neighbours of the local surface the leaf area of a point is taken from.", area_k);
        row(ui, "measured_angles", "Turn the leaves to the angle distribution measured on the leaf points. Off: the de Wit distribution below.", measured_angles);
        row(ui, "angle k", "Neighbours of the local surface the measured angles are taken from.", angle_k);
        row(ui, "n_bins", "Bins of the leaf angle distribution over 0 to 90 degrees.", n_bins);
        choice(ui, "de_wit", "The de Wit (1965) distribution used when the angles are not measured.", de_wit, &sylva_rs::leaves::model::DE_WIT_TYPES);
    });
    nested(ui, "add_leaves", "The settings of the placement of the leaves on the models.", |ui| add_leaves(ui, add));
}

pub fn canopy_settings(ui: &mut egui::Ui, p: &mut CanopySettings) {
    let CanopySettings { pad, crown_base_fraction } = p;
    let crate::analysis::PadSettings { voxel_size, max_height, clumping, min_height } = pad;
    egui::Grid::new("all canopy").num_columns(2).show(ui, |ui| {
        row(ui, "voxel_size", "Plant area profile: edge of the voxels the density is estimated in, and thickness of the layers of the profile (m).", voxel_size);
        row(ui, "max_height", "Plant area profile: top of the profile (m); the highest point when not set.", max_height);
        row(ui, "clumping", "Plant area profile: clumping index the density is corrected by; 1 for none.", clumping);
        row(ui, "min_height", "Plant area profile: only points higher than this take part (m above ground), since the ground and what lies on it are returns too and read as plant area in the bottom layer. One voxel when not set.", min_height);
        row(ui, "crown_base_fraction", "Crown metrics: a crown begins at the lowest half-metre layer, above the lowest quarter of the tree, that holds this share of the points of the tree's fullest layer.", crown_base_fraction);
    });
}

pub fn quality_settings(ui: &mut egui::Ui, p: &mut QualitySettings) {
    let QualitySettings { noise, iterations } = p;
    egui::Grid::new("all quality").num_columns(2).show(ui, |ui| {
        row(ui, "iterations", "With several scans, the times their offsets are refined: each scan is moved back by its estimate and the circles refitted, which removes the pull of a misregistered scan on the shared circle.", iterations);
    });
    noise_params(ui, noise);
}

/// What the tree steps take beside the library's structures.
pub fn height_percentile(ui: &mut egui::Ui, value: &mut f64) {
    egui::Grid::new("all tree heights").num_columns(2).show(ui, |ui| {
        row(ui, "percentile", "The height of a tree is this percentile (0 to 100) of the heights of its points: 100 is its highest point, a little less sets a few stray points aside.", value);
    });
}

use crate::pulses::{GapSettings, HemiSettings, ScanSettings, VoxelSettings};

pub fn scan_settings(ui: &mut egui::Ui, p: &mut ScanSettings) {
    let ScanSettings { resolution_deg, max_zenith_deg, max_echoes, echo_separation } = p;
    egui::Grid::new("all scan").num_columns(2).show(ui, |ui| {
        row(ui, "resolution_deg", "Angle between neighbouring pulses, in zenith and in azimuth (degrees). Smaller is denser and slower.", resolution_deg);
        row(ui, "max_zenith_deg", "The scan runs from straight up to this zenith (degrees).", max_zenith_deg);
        row(ui, "max_echoes", "Most echoes a pulse gives: the nearest point in its angular cell is the first.", max_echoes);
        row(ui, "echo_separation", "A further point in the cell is a further echo when it lies at least this far beyond the last (m).", echo_separation);
    });
}

pub fn gap_settings(ui: &mut egui::Ui, p: &mut GapSettings) {
    let GapSettings { min_height, height_bin, ring_width, n_azimuth, top_fraction, saturation_gap, lai_method } = p;
    egui::Grid::new("all gap").num_columns(2).show(ui, |ui| {
        row(ui, "min_height", "Echoes below this height above ground (m) are not counted as canopy, though they still count towards the echoes of their pulse.", min_height);
        row(ui, "height_bin", "Thickness of the height layers of the profile (m).", height_bin);
        row(ui, "ring width", "Width of the zenith rings (degrees), from 0 to 90.", ring_width);
        row(ui, "n_azimuth", "Azimuth sectors each ring is divided into; the clumping is read from the differences between them.", n_azimuth);
        row(ui, "top_fraction", "The canopy height is where the hinge plant area reaches this share of its total.", top_fraction);
        row(ui, "saturation_gap", "The hinge ring counts as saturated, and the plant area as a lower bound, when less than this share of its pulses got through.", saturation_gap);
        choice(ui, "method", "The plant area index given beside the three of the profile: miller integrates the gap over the rings, hinge reads it at 57.5 degrees.", lai_method, &["miller", "hinge"]);
    });
}

pub fn hemi_settings(ui: &mut egui::Ui, p: &mut HemiSettings) {
    use sylva_rs::canopy::hemi::Lens;
    let HemiSettings { size, lens, max_zenith_deg, north_deg, mirror, min_height, max_range } = p;
    egui::Grid::new("all hemi").num_columns(2).show(ui, |ui| {
        row(ui, "size", "Width and height of the image (pixels), at least 2.", size);
        name_label(ui, "lens", "The projection of the lens.");
        pick(
            ui,
            lens,
            &[
                (Lens::Equidistant, "equidistant", "Radius in proportion to the zenith angle: most hemispherical lenses, and what most analysis software assumes"),
                (Lens::EquisolidAngle, "equisolid", "Equal area (Sigma 8 mm, Nikon FC-E8)"),
                (Lens::Orthographic, "orthographic", "Radius in proportion to the sine of the zenith; sees at most 90 degrees"),
                (Lens::Stereographic, "stereographic", "Radius in proportion to twice the tangent of half the zenith"),
            ],
        );
        ui.end_row();
        row(ui, "max_zenith_deg", "Zenith at the edge of the image circle (degrees), in 0 to 180; at most 90 for an orthographic lens.", max_zenith_deg);
        row(ui, "north_deg", "Azimuth at the top of the image (degrees from north).", north_deg);
        row(ui, "mirror", "Lay the image out as a camera on the ground sees the sky, with east on the left.", mirror);
        row(ui, "min_height", "Where the layer has heights, echoes below this height above ground (m) are not canopy.", min_height);
        row(ui, "max_range", "Echoes farther than this from the scanner (m) are not canopy; no limit when not set.", max_range);
    });
}

pub fn voxel_settings(ui: &mut egui::Ui, p: &mut VoxelSettings) {
    let VoxelSettings { params, max_range, profile_min_beams } = p;
    egui::Grid::new("all voxels").num_columns(2).show(ui, |ui| {
        row(ui, "max range", "The grid is fitted to the echoes within this range of the scanner (m) where bounds below is not set; 0 takes every echo, which on a real scan stretches the grid to stray echoes far away.", max_range);
        row(ui, "min_beams", "The profile is the mean, layer by layer, over the voxels entered by at least this many pulses.", profile_min_beams);
    });
    voxel_params(ui, params);
}

pub fn epoch_settings(ui: &mut egui::Ui, p: &mut crate::epochs::Settings) {
    let crate::epochs::Settings { matching, increments, summary, models, registration_sigma, range_sigma } = p;
    egui::Grid::new("all epochs").num_columns(2).show(ui, |ui| {
        row(ui, "registration_sigma", "Registration error between the two epochs (1 sigma, m). It adds to the uncertainty of every increment, so a larger value calls fewer changes significant.", registration_sigma);
        row(ui, "sigma", "Range noise of the scans (m): a floor on the residual of the circles the diameters are measured on, and so on their uncertainty.", range_sigma);
    });
    nested(ui, "match_trees", "How the trees of the two epochs are paired.", |ui| tree_match_params(ui, matching));
    nested(ui, "increments", "How the diameter and height of each tree are remeasured in both epochs, and their increments tested.", |ui| increment_params(ui, increments));
    nested(ui, "plot_summary", "The plot summary: its area, the years between the epochs and the uncertainty of its totals.", |ui| summary_params(ui, summary));
    nested(ui, "compare models", "How the structure models of a tree are compared, where both layers have them.", |ui| compare_params(ui, models));
}

pub fn clean_settings(ui: &mut egui::Ui, p: &mut crate::ops::CleanSettings) {
    let crate::ops::CleanSettings { centroid, seed, zmin, zmax } = p;
    egui::Grid::new("all clean").num_columns(2).show(ui, |ui| {
        row(ui, "centroid", "Voxel downsample: give the centre of mass of the points of each voxel, which drops the attributes, rather than the first point of the voxel with its attributes.", centroid);
        row(ui, "seed", "Random subsample: seed of the draw; the same seed keeps the same points.", seed);
        row(ui, "zmin", "Crop to circle: lowest z kept (m); no limit when not set.", zmin);
        row(ui, "zmax", "Crop to circle: highest z kept (m); no limit when not set.", zmax);
    });
}

pub fn understorey_settings(ui: &mut egui::Ui, p: &mut crate::analysis::UnderstoreySettings) {
    let crate::analysis::UnderstoreySettings { params, las_classes } = p;
    egui::Grid::new("all understorey").num_columns(2).show(ui, |ui| {
        row(ui, "las classes", "Write the classes of the LAS format to the classification attribute as well: 3 (low vegetation) for the understorey and 5 (high vegetation) for the points of the trees; ground stays 2 and the rest 1.", las_classes);
    });
    understorey_params(ui, params);
}

/// Every setting of [`sylva_rs::ground::CsfParams`].
pub fn csf_params(ui: &mut egui::Ui, p: &mut sylva_rs::ground::CsfParams) {
    let sylva_rs::ground::CsfParams { cloth_resolution, rigidness, class_threshold, iterations, time_step } = p;
    egui::Grid::new("all csf_params").num_columns(2).show(ui, |ui| {
        row(ui, "cloth_resolution", "Cloth grid spacing (m). ~0.5 m suits most TLS plots.", cloth_resolution);
        row(ui, "rigidness", "1 (steep terrain) .. 3 (flat): strength of the internal spring constraint.", rigidness);
        row(ui, "class_threshold", "Height above the settled cloth below which a point is ground (m).", class_threshold);
        row(ui, "iterations", "Maximum number of simulation steps; the run also stops once no cell moves more than 0.1 mm.", iterations);
        row(ui, "time_step", "Simulation time step (dimensionless); a free cell falls 0.2 * time_step^2 m a step. The default rarely needs changing.", time_step);
    });
}

/// Every setting of [`sylva_rs::ground::PmfParams`].
pub fn pmf_params(ui: &mut egui::Ui, p: &mut sylva_rs::ground::PmfParams) {
    let sylva_rs::ground::PmfParams { cell_size, max_window, slope, initial_distance, max_distance } = p;
    egui::Grid::new("all pmf_params").num_columns(2).show(ui, |ui| {
        row(ui, "cell_size", "Cell size of the minimum-height grid the filter opens (m).", cell_size);
        row(ui, "max_window", "Largest opening window (m), its full width: the filter opens with square windows of (2 w + 1) * cell_size for w = 1, 2, 4, ... cells while that width is at most max_window. It should exceed the footprint of the largest non-ground object (a crown, a building); below 3 * cell_size nothing is opened.", max_window);
        row(ui, "slope", "Terrain slope (rise over run, dimensionless) that grows the height threshold with window size.", slope);
        row(ui, "initial_distance", "Height threshold for the smallest window (m).", initial_distance);
        row(ui, "max_distance", "Upper limit on the height threshold (m).", max_distance);
    });
}

/// Every setting of [`sylva_rs::trees::stems::StemParams`].
pub fn stem_params(ui: &mut egui::Ui, p: &mut sylva_rs::trees::stems::StemParams) {
    let sylva_rs::trees::stems::StemParams { slice_min, slice_max, slice_thickness, slice_step, reference_height, min_radius, max_radius, cluster_cell, min_cluster_points, max_cluster_extent, ransac_iterations, ransac_tolerance, max_circles_per_cluster, min_circle_inliers, min_coverage, min_arc_deg, max_circle_rmse, link_radius, link_radius_ratio, min_slices, max_lean_deg, link_radius_abs, prefilter, prefilter_k, prefilter_max_nz, prefilter_max_variation, seed, ransac_block, ransac_presample, recluster_wide, cluster_grid_at_slice_min, band_top_inclusive, shared_rng, taper_weight_power, min_total_points, cluster_seeds } = p;
    egui::Grid::new("all stem_params").num_columns(2).show(ui, |ui| {
        row(ui, "slice_min", "Bottom of the stem search band (m above ground).", slice_min);
        row(ui, "slice_max", "Top of the band.", slice_max);
        row(ui, "slice_thickness", "Height of each layer.", slice_thickness);
        row(ui, "slice_step", "Vertical spacing between layer centres.", slice_step);
        row(ui, "reference_height", "Height at which positions and DBH are reported.", reference_height);
        row(ui, "min_radius", "Smallest circle radius accepted (m), for a layer's circle and for half the DBH.", min_radius);
        row(ui, "max_radius", "Largest circle radius accepted (m), for a layer's circle and for half the DBH.", max_radius);
        row(ui, "cluster_cell", "2-D grid cell for connected-component clustering (about half the smallest stem radius).", cluster_cell);
        row(ui, "min_cluster_points", "Clusters with fewer points than this are dropped (count).", min_cluster_points);
        row(ui, "max_cluster_extent", "Clusters wider than this cannot be a single stem.", max_cluster_extent);
        row(ui, "ransac_iterations", "Three-point circle hypotheses drawn per RANSAC fit (count).", ransac_iterations);
        row(ui, "ransac_tolerance", "Inlier band around a hypothesised circle (m).", ransac_tolerance);
        row(ui, "max_circles_per_cluster", "Split merged clusters (stem + neighbour) into up to this many circles.", max_circles_per_cluster);
        row(ui, "min_circle_inliers", "Fewest inliers a circle may have (count); a cluster with fewer points left is not fitted.", min_circle_inliers);
        row(ui, "min_coverage", "Fraction of the circumference that must be observed (a single scan sees ~0.5).", min_coverage);
        row(ui, "min_arc_deg", "Longest contiguous arc (degrees) the inliers must cover; 0 disables. The arc runs from point to point while neighbours are within 15 degrees of each other, or within the wider gap a sparsely sampled circle's point count explains (at most 35 degrees). A high value rejects short arcs on merged multi-scan plots, and with them the stems seen from one side only.", min_arc_deg);
        row(ui, "max_circle_rmse", "Largest RMS radial residual of its inliers a circle may have (m).", max_circle_rmse);
        row(ui, "link_radius", "Max lateral offset between consecutive layers.", link_radius);
        row(ui, "link_radius_ratio", "Max relative radius change between layers.", link_radius_ratio);
        row(ui, "min_slices", "Fewest layers a chain of linked circles must span to count as a stem (count).", min_slices);
        row(ui, "max_lean_deg", "Largest lean of the fitted stem axis from vertical (degrees).", max_lean_deg);
        row(ui, "link_radius_abs", "Absolute radius tolerance for linking (so 5 cm saplings can still link).", link_radius_abs);
        row(ui, "prefilter", "Keep only stem-like band points before slicing: locally planar surface patches with a near-horizontal normal (bark), which removes foliage and horizontal branches that bridge neighbouring stems into one cluster.", prefilter);
        row(ui, "prefilter_k", "Neighbours per point for the prefilter's local PCA (count).", prefilter_k);
        row(ui, "prefilter_max_nz", "Max |normal_z| for a point to count as stem surface.", prefilter_max_nz);
        row(ui, "prefilter_max_variation", "Max surface variation l1 / (l1 + l2 + l3) (0 = perfect plane).", prefilter_max_variation);
        row(ui, "seed", "Seed of the RANSAC random stream: one stream from it with shared_rng, otherwise seed + layer per layer.", seed);
        row(ui, "ransac_block", "RANSAC adaptive stop granularity: the stop is checked before every block of this many hypotheses (coregistration mode scores 32 at a time); 0 checks before every hypothesis.", ransac_block);
        row(ui, "ransac_presample", "Draw all ransac_iterations triples up front, keep only the distinct, non-collinear ones whose circle radius is in range, and count only those as tried (coregistration mode). Otherwise triples are drawn one at a time and every distinct triple counts as tried.", ransac_presample);
        row(ui, "recluster_wide", "Re-cluster clusters wider than max_cluster_extent with half the cell and keep the stem-sized pieces; false skips them (coregistration mode).", recluster_wide);
        row(ui, "cluster_grid_at_slice_min", "Grid each layer from its own xy minimum and order clusters (and the points in them) as scipy.ndimage.label does: by first cell in row-major (y, x) order, points by index (coregistration mode). Otherwise an absolute floor(p / cell) grid in (x, y) order.", cluster_grid_at_slice_min);
        row(ui, "band_top_inclusive", "Include points at exactly slice_max + thickness / 2 in the band (coregistration mode).", band_top_inclusive);
        row(ui, "shared_rng", "One random stream shared by all layers in order (coregistration mode, sequential); otherwise each layer gets seed + layer and layers run in parallel.", shared_rng);
        row(ui, "taper_weight_power", "The DBH taper is a least-squares line whose squared residuals are weighted by n_inliers^power. 1.0 (the default) weights each slice by its inlier count, as np.polyfit(w=sqrt(n)) does (polyfit weights the unsquared residuals).", taper_weight_power);
        row(ui, "min_total_points", "Clouds with fewer points find no stems (coregistration mode: 100).", min_total_points);
        row(ui, "cluster_seeds", "Give every cluster its own random stream, seeded from seed, the layer height and the cluster's first grid cell, instead of one stream running through all the clusters of a layer. A stem's circles then depend only on the points around it, so that a cloud processed in tiles finds the same stems as the whole cloud.", cluster_seeds);
    });
}

/// Every setting of [`sylva_rs::trees::SegmentParams`].
pub fn segment_params(ui: &mut egui::Ui, p: &mut sylva_rs::trees::SegmentParams) {
    let sylva_rs::trees::SegmentParams { k, max_edge, voxel_size, seed_height, seed_radius, power, bend_cost, bend_power, bend_floor, path_weight, gravity, ground_clearance, height_prior, height_prior_radius, seed_ring, height_prior_power, low_height, low_radius, understorey_height, understorey_band, voxel_origin, bridge, max_reach } = p;
    egui::Grid::new("all segment_params").num_columns(2).show(ui, |ui| {
        row(ui, "k", "Neighbours per node in the directed kNN graph (count).", k);
        row(ui, "max_edge", "Neighbours farther than this are not linked.", max_edge);
        row(ui, "voxel_size", "Build the graph on a voxel downsample of this size (0 = full cloud).", voxel_size);
        row(ui, "seed_height", "Seeds are the graph nodes below this height above ground (m) plus 0.5 m that lie in a stem's seed ring.", seed_height);
        row(ui, "seed_radius", "Half-width of the seed ring about the stem surface (m), or the disc radius about its axis without seed_ring.", seed_radius);
        row(ui, "power", "Edge cost exponent on distance.", power);
        row(ui, "bend_cost", "Penalise edges by the angle they make with the vertical and with the path that arrives at them (see Bend); without it an edge costs its length term alone.", bend_cost);
        row(ui, "bend_power", "Exponent on the cosine of that angle: an edge costs its length term over max(bend_floor, cos)^bend_power.", bend_power);
        row(ui, "bend_floor", "Smallest cosine counted, which caps the factor at 1 / bend_floor^bend_power (39 at the defaults) for sideways and downward edges.", bend_floor);
        row(ui, "path_weight", "Share of the arriving path's direction in the direction the angle is measured from; the rest is the vertical.", path_weight);
        row(ui, "gravity", "raycloudtools gravity factor: cost x (1 + g * lateral^2 from the seed); 0 disables.", gravity);
        row(ui, "ground_clearance", "Points below this height are left unassigned (-1) and kept out of the graph: the terrain model's own noise band, 0.1 m, so that the ground surface is not in the graph while a stem is labelled to within a hand of the ground. With the ground given as a mask instead (segment_trees_masked) it can be 0.", ground_clearance);
        row(ui, "height_prior", "Scale each tree's path costs by 1 / max(height_estimate, 2), the height estimate being the 95th-percentile point height within height_prior_radius of the stem (raycloudtools' per-root scaling), so tall trees win contested crown points over understorey stems. The estimate is the height of the vegetation over the stem, not of the tree: under a closed canopy every stem competes at canopy height.", height_prior);
        row(ui, "height_prior_radius", "Horizontal radius about the stem (m) within which graph nodes supply the tree's height estimate.", height_prior_radius);
        row(ui, "seed_ring", "Seed a ring around the stem surface rather than a disc around its axis, so a trunk wider than seed_radius still gets seeds.", seed_ring);
        row(ui, "height_prior_power", "How hard the height prior leans: cost is divided by h^this. 1 gives a tall tree its full advantage, which in a dense stand hands it its suppressed neighbour's crown as well; 0 is no prior at all.", height_prior_power);
        row(ui, "low_height", "Points below this height stay labelled only within low_radius (or 1.5 DBH) of their tree's base: the ground remnants, litter and understorey the graph reaches along the surface are left unassigned instead of being modelled as part of the tree.", low_height);
        row(ui, "low_radius", "Horizontal radius from the tree's base (m) within which points below low_height keep their label; 1.5 DBH if that is larger.", low_radius);
        row(ui, "understorey_height", "Understorey competes for points (after raycloudtools, where every point's path runs to the ground and small plants keep their own). Graph nodes up to understorey_band above ground_clearance, and further than max(low_radius, 1.5 DBH) from every stem, become extra sources whose path costs are scaled as for a tree this tall (with height_prior); what they claim is left unassigned. 0, the default, disables. On the four CHERLET reference plots a value of 10 keeps another 7 to 17 % of the off-tree points below 2 m out of the trees and loses about two small trees in a hundred on two of the plots, whose crowns the sources reach through foliage from below.", understorey_height);
        row(ui, "understorey_band", "Height band above ground_clearance (m) in which graph nodes clear of every stem become understorey sources.", understorey_band);
        row(ui, "voxel_origin", "Corner of the voxel grid of the graph; None anchors it at the cloud's minimum corner rounded down to whole metres, so that nothing about the cut or the thinning moves it. A fixed corner puts every part of a plot on one grid, so tiles of the plot get the graph nodes the whole plot has (tiles_trees).", voxel_origin);
        row(ui, "bridge", "Join the graph's components wherever two come within max_edge of each other, so that a crown reaches its trunk through sparsely sampled branches whatever points the thinning kept (directed_knn_graph_bridged).", bridge);
        row(ui, "max_reach", "Farthest a tree reaches from its stem (m, horizontal): its paths do not enter nodes beyond it, so what lies farther from every stem stays unassigned. Without it a tree claims all the vegetation connected to it, however far: on open plots shrubs with no stem of their own and, on a plot cut from a larger scan, the vegetation past the outermost stems, which then make crowns of tens of metres. Set it to the widest crown radius the stand can have; 0 (the default) is no limit.", max_reach);
    });
}

/// Every setting of [`sylva_rs::trees::prune::PruneParams`].
pub fn prune_params(ui: &mut egui::Ui, p: &mut sylva_rs::trees::prune::PruneParams) {
    let sylva_rs::trees::prune::PruneParams { min_height, merge_radius, max_dbh, min_quality_short, short_slices, min_slenderness, slender_min_dbh } = p;
    egui::Grid::new("all prune_params").num_columns(2).show(ui, |ui| {
        row(ui, "min_height", "Trees lower than this (m) are dropped; NaN height counts as low.", min_height);
        row(ui, "merge_radius", "Stems closer than this (m) are merged into the one with more points.", merge_radius);
        row(ui, "max_dbh", "Stems wider than this (m) are dropped.", max_dbh);
        row(ui, "min_quality_short", "Minimum quality of candidates with fewer than short_slices layers.", min_quality_short);
        row(ui, "short_slices", "Layer count below which a candidate is short and must reach min_quality_short (count).", short_slices);
        row(ui, "min_slenderness", "Stems wider than slender_min_dbh with height / DBH below this are dropped (shrubs and stumps fitted as stems); 0 disables.", min_slenderness);
        row(ui, "slender_min_dbh", "DBH (m) above which the slenderness test applies; thinner stems are exempt.", slender_min_dbh);
    });
}

/// Every setting of [`sylva_rs::qsm::plot::PlotParams`].
pub fn plot_params(ui: &mut egui::Ui, p: &mut sylva_rs::qsm::plot::PlotParams) {
    let sylva_rs::qsm::plot::PlotParams { voxel_size, wood, buttress, min_points, max_radius_dbh, qsm } = p;
    egui::Grid::new("all plot_params").num_columns(2).show(ui, |ui| {
        row(ui, "voxel_size", "Thin each tree to this spacing first (m); 0 keeps every point.", voxel_size);
        row(ui, "wood", "Run the wood filter on each tree first.", wood);
        row(ui, "buttress", "Look for a buttress on each tree and mesh it (needs heights).", buttress);
        row(ui, "min_points", "Trees with fewer points are skipped.", min_points);
        row(ui, "max_radius_dbh", "No cylinder of a tree with a measured DBH is wider in radius than this times that DBH: qsm.max_radius is lowered to it for that tree. Circles fitted around foliage, or around the low vegetation a false stem was given, otherwise grow to qsm.max_radius. A tree whose DBH was measured too small is thinned with it. 0 disables.", max_radius_dbh);
    });
    nested(ui, "qsm", "Passed to build_qsm.", |ui| qsm_params(ui, qsm));
}

/// Every setting of [`sylva_rs::qsm::model::QsmParams`].
pub fn qsm_params(ui: &mut egui::Ui, p: &mut sylva_rs::qsm::model::QsmParams) {
    let sylva_rs::qsm::model::QsmParams { k, max_edge, bin_length, min_points, ransac_threshold, max_radius, taper_limit, max_rmse, centre_passes, twig_radius, min_arc_deg, min_inlier_fraction, prune_points, fit_min_points, crop_length, relative_tolerance, base_radius, outlier_sigma, stem_radius_cap, pipe_slack, spacing_scale, radius_power, power_above_spacing, sensor_noise, butt_swell, min_weight, min_mean_weight, min_snr, noise_ratio, place_axes, width_slack, pipe_excess, ring_sections, outline_sections } = p;
    egui::Grid::new("all qsm_params").num_columns(2).show(ui, |ui| {
        row(ui, "k", "Neighbours per point in the kNN graph the skeleton is built on.", k);
        row(ui, "max_edge", "Longest graph edge (m); raise it where occlusion leaves gaps along branches.", max_edge);
        row(ui, "bin_length", "Geodesic shell width (m); sets the cylinder length.", bin_length);
        row(ui, "min_points", "Fewest circle inliers (or inlier weight) for a section fit to count as a measurement.", min_points);
        row(ui, "ransac_threshold", "Circle RANSAC inlier distance (m); the refit band is at least this wide.", ransac_threshold);
        row(ui, "max_radius", "No cylinder may be wider than this (set from the measured DBH).", max_radius);
        row(ui, "taper_limit", "A node wider than this times the node it hangs from takes that node's radius.", taper_limit);
        row(ui, "max_rmse", "Circle fits with RMSE above this are rejected (node left unmeasured).", max_rmse);
        row(ui, "centre_passes", "Smoothing passes over the skeleton's node positions: each moves a node half way to the mean of its neighbours.", centre_passes);
        row(ui, "twig_radius", "Radius of a twig: what a tip is given, and the least any cylinder has (m).", twig_radius);
        row(ui, "min_arc_deg", "A floor on the contiguous arc (degrees) a section's points must cover, on top of the test of the arc against the noise (arc_factor). 0 leaves the arc to that test.", min_arc_deg);
        row(ui, "min_inlier_fraction", "Fraction of a segment's points that must be circle inliers.", min_inlier_fraction);
        row(ui, "prune_points", "Unmeasured leaf segments with fewer points than this are pruned as foliage.", prune_points);
        row(ui, "fit_min_points", "Segments with fewer points are not fitted directly; their radius comes from the taper model. The count holds at every point spacing: the shells widen with the spacing, so a ring wide enough to be resolved still holds as many.", fit_min_points);
        row(ui, "crop_length", "Leafy branch tips shorter than this (subtree length, m) are not reconstructed (raycloudtools crop_length).", crop_length);
        row(ui, "relative_tolerance", "Refit band around the RANSAC circle as a fraction of its radius.", relative_tolerance);
        row(ui, "base_radius", "A measured radius at breast height (DBH / 2). The stem's taper is tied to it when the stem has too few sections of its own, or always with stem_radius_cap; 0 for none.", base_radius);
        row(ui, "outlier_sigma", "A section is set aside when its radius lies further than this many robust standard deviations from the taper of its own axis.", outlier_sigma);
        row(ui, "stem_radius_cap", "With a base_radius (a measured DBH), tie the stem's taper to it and set aside every main-stem circle wider than this many times it, however well fitted: foliage sheathing a bole (epicormic regrowth) fits wide, well-supported circles, while a stem is nowhere above breast height much wider than at it. 0 disables.", stem_radius_cap);
        row(ui, "pipe_slack", "Children's summed cross-section area may exceed the parent's by this factor at a fork (Leonardo's rule); the excess is taken from the unmeasured children. 0 disables.", pipe_slack);
        row(ui, "spacing_scale", "Scale the circle band and the shell length to the cloud's own point spacing. 0 leaves the given values alone.", spacing_scale);
        row(ui, "radius_power", "Radius from a power mean of the distances to the axis, after raycloudtools (Devereux et al. 2026): r = (mean d^q)^(1/q). A low power is dominated by the near points, so foliage pulls the radius down rather than up, and nothing has to lie within a band for it to work. 0 uses the circle fit.", radius_power);
        row(ui, "power_above_spacing", "Spacing (m) at or above which the power mean takes over from the circle fit, when radius_power is 0 and scaling is on. Circle fits are the better of the two while the points are fine enough to fit circles to, and the worse once they are not. 0 never switches.", power_above_spacing);
        row(ui, "sensor_noise", "Not used: a power-mean radius is now judged by min_snr and noise_ratio, like a circle. Kept so that existing calls still work.", sensor_noise);
        row(ui, "butt_swell", "Unmeasured nodes below the lowest accepted stem fit may exceed it by at most this factor (butt swell).", butt_swell);
        row(ui, "min_weight", "Weighted fits only (build_qsm_weighted): points with a lower weight are dropped before the graph is built.", min_weight);
        row(ui, "min_mean_weight", "Weighted fits only: a circle whose inliers have a lower mean weight is not a measurement (the section is left to the priors).", min_mean_weight);
        row(ui, "min_snr", "A section is a measurement when its radius is at least this many times the scatter of its points about their circle: below that the ring is not resolved from the noise. The scatter is the larger of the root mean square distance of the points within the band and the spread of all the section's points (spread_about), and for an arc under half the circle the factor is multiplied by arc_factor. 0 disables.", min_snr);
        row(ui, "noise_ratio", "A branch section is a measurement when the scatter of its points is at most this many times the median scatter on the tree's own stem, which is the scan's noise as this tree shows it. Needs four stem sections. 0 disables.", noise_ratio);
        row(ui, "place_axes", "Find the centre of a section whose own circle was not accepted from its points with the radius held at the value the axis gives it, and run the stem straight below its lowest accepted section. false leaves those nodes at the mean of their points.", place_axes);
        row(ui, "width_slack", "An unmeasured radius is at most this many times the width of its section's points (section_width), where the section holds fit_min_points. At 1.5 a branch seen over 100 degrees or more is never cut. 0 disables.", width_slack);
        row(ui, "pipe_excess", "A section on an axis with fewer than four sections is set aside when its radius is more than this many times what the length of branch it carries gives it from the nearest section kept on the way to the root. 0 disables.", pipe_excess);
        row(ui, "ring_sections", "After a first fit, measure each unmeasured section that is wide enough to be resolved from the points of the cloud that lie on the ring it should be on, and fit again (ring_sections). A node of the skeleton holds one connected piece of a shell, and on a thin or patchy cloud the ring of a stem comes apart into several.", ring_sections);
        row(ui, "outline_sections", "Measure a section that is seen all round and is not a circle by the area inside its outline (section_outline): a fluted or lobed trunk has no circle, and one fitted to a flank of it is wider than the trunk. The equal-area radius of a polar outline follows Arbor's Fourier section fit and Wang et al. (2017); the outline here is read as sector medians.", outline_sections);
    });
}

/// Every setting of [`sylva_rs::qsm::wood::GbsParams`].
pub fn gbs_params(ui: &mut egui::Ui, p: &mut sylva_rs::qsm::wood::GbsParams) {
    let sylva_rs::qsm::wood::GbsParams { graph_k, max_edge, base_height, intervals, max_angle, linearity, circle_error, min_points } = p;
    egui::Grid::new("all gbs_params").num_columns(2).show(ui, |ui| {
        row(ui, "graph_k", "Neighbours per point in the kNN graph the paths run on.", graph_k);
        row(ui, "max_edge", "Longest graph edge (m).", max_edge);
        row(ui, "base_height", "Points within this height (m) of the lowest point of the main component seed the paths.", base_height);
        row(ui, "intervals", "Shell thicknesses in path length (m). Larger trees want larger ones (the authors use 0.5-3 m).", intervals);
        row(ui, "max_angle", "Largest angle (rad) between the growth directions of two joined points.", max_angle);
        row(ui, "linearity", "Share of variance along the growth direction for a linear piece.", linearity);
        row(ui, "circle_error", "Largest circle-fit RMSE relative to the radius for a cylindrical piece.", circle_error);
        row(ui, "min_points", "Smallest piece considered (also at least 1 / 20 000 of the cloud).", min_points);
    });
}

/// Every setting of [`sylva_rs::registration::IcpParams`].
pub fn icp_params(ui: &mut egui::Ui, p: &mut sylva_rs::registration::IcpParams) {
    let sylva_rs::registration::IcpParams { max_correspondence_distance, max_iterations, tolerance, method, trim, normal_k } = p;
    egui::Grid::new("all icp_params").num_columns(2).show(ui, |ui| {
        row(ui, "max_correspondence_distance", "Pairs further apart than this (m) are ignored; the start must be within about this of the solution.", max_correspondence_distance);
        row(ui, "max_iterations", "Iteration limit.", max_iterations);
        row(ui, "tolerance", "Stop when the RMSE changes by less than this (m) between iterations.", tolerance);
        choice(ui, "method", "\"point\" (point-to-point) or \"plane\" (point-to-plane); anything else is an error, not a silent point-to-point run.", method, &["point", "plane"]);
        row(ui, "trim", "Fraction of closest correspondences kept (trimmed ICP); 1.0 = all.", trim);
        row(ui, "normal_k", "Neighbours for the PCA normals of the plane method when the target has no nx, ny, nz columns.", normal_k);
    });
}

/// Every setting of [`sylva_rs::change::points::M3c2Params`].
pub fn m3c2_params(ui: &mut egui::Ui, p: &mut sylva_rs::change::points::M3c2Params) {
    let sylva_rs::change::points::M3c2Params { normal_scale, projection_scale, max_depth, registration_sigma, min_points, orientation } = p;
    egui::Grid::new("all m3c2_params").num_columns(2).show(ui, |ui| {
        row(ui, "normal_scale", "Diameter D of the neighbourhood the normal is fitted to (m).", normal_scale);
        row(ui, "projection_scale", "Diameter d of the projection cylinder (m).", projection_scale);
        row(ui, "max_depth", "Half-length of the cylinder: how far along the normal, either way, points are searched (m).", max_depth);
        row(ui, "registration_sigma", "Registration error (1 sigma, m), added to the level of detection.", registration_sigma);
        row(ui, "min_points", "Fewest points of each cloud in the cylinder for a level of detection.", min_points);
        row(ui, "orientation", "How the fitted normals are signed.", orientation);
    });
}

/// Every setting of [`sylva_rs::quality::NoiseParams`].
pub fn noise_params(ui: &mut egui::Ui, p: &mut sylva_rs::quality::NoiseParams) {
    let sylva_rs::quality::NoiseParams { height_min, height_max, step, thickness, min_radius, max_radius, min_arc, min_inlier_fraction, cut_min, cut_fraction, min_scan_points } = p;
    egui::Grid::new("all noise_params").num_columns(2).show(ui, |ui| {
        row(ui, "height_min", "Slice heights (m above ground): from, to, step, and slice thickness.", height_min);
        row(ui, "height_max", "Highest slice height (m above ground).", height_max);
        row(ui, "step", "Height between slices (m).", step);
        row(ui, "thickness", "Thickness of each slice (m).", thickness);
        row(ui, "min_radius", "Accepted slice radii (m).", min_radius);
        row(ui, "max_radius", "Largest accepted slice radius (m).", max_radius);
        row(ui, "min_arc", "A slice's circle must see at least this arc (deg) and explain this share of the points near it.", min_arc);
        row(ui, "min_inlier_fraction", "Smallest share (0–1) of the points near the circle that must lie on it.", min_inlier_fraction);
        row(ui, "cut_min", "Points further than max(cut_min, cut_fraction * r) from the circle are not stem.", cut_min);
        row(ui, "cut_fraction", "The radial cut as a fraction of the slice radius.", cut_fraction);
        row(ui, "min_scan_points", "Fewest points of one scan in a slice for its per-scan statistics.", min_scan_points);
    });
}

/// Every setting of [`sylva_rs::change::trees::MatchParams`].
pub fn tree_match_params(ui: &mut egui::Ui, p: &mut sylva_rs::change::trees::MatchParams) {
    let sylva_rs::change::trees::MatchParams { max_distance, dbh_tolerance, max_shrink, dbh_weight, height_weight, merge_factor } = p;
    egui::Grid::new("all tree_match_params").num_columns(2).show(ui, |ui| {
        row(ui, "max_distance", "Farthest two stems of one tree can be apart (m).", max_distance);
        row(ui, "dbh_tolerance", "Largest relative DBH increase (b - a) / max(a, b) of one tree.", dbh_tolerance);
        row(ui, "max_shrink", "Largest relative DBH decrease (a - b) / max(a, b) of one tree: stems do not shrink, so this only absorbs measurement error.", max_shrink);
        row(ui, "dbh_weight", "Weights of the squared relative DBH and height differences in the cost, next to the squared distance over max_distance.", dbh_weight);
        row(ui, "height_weight", "Weight of the squared relative height difference in the cost.", height_weight);
        row(ui, "merge_factor", "A stem explains neighbours that lost their match (a merge or a split) when the basal area it has beyond its own partner's is at least this fraction, squared, of theirs: dbh² - partner² >= merge_factor² * sum(neighbour dbh²), with partner = 0 for a stem that has no match (which must then stand for at least two neighbours). A stem no wider than its partner absorbed nothing, so a small tree that died beside a large survivor stays a death. Dimensionless; infinity switches merges and splits off.", merge_factor);
    });
}

/// Every setting of [`sylva_rs::change::trees::IncrementParams`].
pub fn increment_params(ui: &mut egui::Ui, p: &mut sylva_rs::change::trees::IncrementParams) {
    let sylva_rs::change::trees::IncrementParams { slice_heights, slice_thickness, search_radius, min_slices, confidence, max_dbh_increment, top_points, height_error, top_radius, top_gap, inlier_threshold, slice_correlation, dbh_accuracy } = p;
    egui::Grid::new("all increment_params").num_columns(2).show(ui, |ui| {
        row(ui, "slice_heights", "Heights (m above ground) of the stem slices.", slice_heights);
        row(ui, "slice_thickness", "Vertical extent (m) of each slice, centred on its height.", slice_thickness);
        row(ui, "search_radius", "Only points this close to the stem centre (m) enter a slice. It is a lower bound: for a wide stem the radius grows to slice_radius (1.5 times the median distance of the tree's points at the slice heights from the stem centre, plus 0.1 m), so that a stem wider than twice this value is still measured.", search_radius);
        row(ui, "min_slices", "Fewest slices measured in both epochs for a DBH increment.", min_slices);
        row(ui, "confidence", "Two-sided confidence of the minimum detectable increment.", confidence);
        row(ui, "max_dbh_increment", "DBH increments above this (m) are implausible; NaN for no limit.", max_dbh_increment);
        row(ui, "top_points", "Height points at the top of a tree used for its height uncertainty.", top_points);
        row(ui, "height_error", "Assumed one-sigma error of a measured top height, as a fraction of the height: the top of a tree can be missed (occluded or too thin to be hit) in a way no single epoch shows.", height_error);
        row(ui, "top_radius", "Unassigned points (label < 0) within this horizontal distance (m) of the stem that continue the tree upwards, with vertical gaps below top_gap, count towards its top: segmentation often leaves a thin leader unassigned.", top_radius);
        row(ui, "top_gap", "Largest vertical gap (m) between successive unassigned points continuing a tree's top.", top_gap);
        row(ui, "inlier_threshold", "Distance (m) from the RANSAC circle within which slice points are inliers; NaN for max(0.01, 3 sigma). Give both epochs the same value, so that their circles are fitted alike.", inlier_threshold);
        row(ui, "slice_correlation", "Correlation of the diameter errors of the slices of one stem in one epoch: the same scanners see every slice from the same directions, so edge effects and occlusion repeat up the stem and averaging over slices removes only part of the error.", slice_correlation);
        row(ui, "dbh_accuracy", "Absolute one-sigma accuracy (m) of a single-epoch DBH, beyond its precision: bark roughness and edge points widen every circle of a stem alike. It cancels in increments and is added only to dbh_se.", dbh_accuracy);
    });
}

/// Every setting of [`sylva_rs::change::summary::SummaryParams`].
pub fn summary_params(ui: &mut egui::Ui, p: &mut sylva_rs::change::summary::SummaryParams) {
    let sylva_rs::change::summary::SummaryParams { area, years, n_draws, confidence, form_factor, wood_density, seed } = p;
    egui::Grid::new("all summary_params").num_columns(2).show(ui, |ui| {
        row(ui, "area", "Plot area (m²).", area);
        row(ui, "years", "Years between the epochs.", years);
        row(ui, "n_draws", "Monte Carlo draws behind the intervals; 0 leaves the intervals NaN.", n_draws);
        row(ui, "confidence", "Central share (0–1) of the draws the interval covers, e.g. 0.95.", confidence);
        row(ui, "form_factor", "Stem volume = form_factor * basal area * height.", form_factor);
        row(ui, "wood_density", "Oven-dry wood density (t/m³) for biomass; NaN leaves biomass out.", wood_density);
        row(ui, "seed", "Seed of the Monte Carlo draws.", seed);
    });
}

/// Every setting of [`sylva_rs::voxel::VoxelParams`].
pub fn voxel_params(ui: &mut egui::Ui, p: &mut sylva_rs::voxel::VoxelParams) {
    let sylva_rs::voxel::VoxelParams { voxel_size, bounds, weighting, occlusion, flat_top, neighbour_prior_min_rays, beam, subvoxel_split, subvoxel_min_beams, average_leaf_area, lad, attenuation, inclination, n_iad_bins, knn_normal, triangle_lmax, unbounded_range } = p;
    egui::Grid::new("all voxel_params").num_columns(2).show(ui, |ui| {
        row(ui, "voxel_size", "Voxel edge (m).", voxel_size);
        row(ui, "bounds", "Grid corners; None fits the grid to the (non-ground and ground) echoes. The max corner is snapped up to a whole number of voxels.", bounds);
        row(ui, "weighting", "How a pulse's energy is shared between its echoes.", weighting);
        row(ui, "occlusion", "Also trace each pulse beyond its last echo to map occluded space.", occlusion);
        row(ui, "flat_top", "Shorten the path in a column's top voxel to start at the highest echo (for flat-topped canopies such as crops).", flat_top);
        row(ui, "neighbour_prior_min_rays", "Borrow statistics from the 26 neighbours for voxels crossed by fewer weighted beams than this (0 = off). Border voxels are left alone.", neighbour_prior_min_rays);
        row(ui, "beam", "Enables beam-section metrics (bs_*, transmittance).", beam);
        row(ui, "subvoxel_split", "N for an N³ sub-voxel exploration grid (0 = off, at most 4).", subvoxel_split);
        row(ui, "subvoxel_min_beams", "Beams through a sub-voxel cell for it to count as explored.", subvoxel_min_beams);
        row(ui, "average_leaf_area", "Mean single-leaf area (m²) for the effective free path; 0 disables it.", average_leaf_area);
        row(ui, "lad", "Analytic leaf angle distribution for pad_g_corrected and as the fallback G when no inclination distribution is available.", lad);
        row(ui, "attenuation", "Attenuation estimators to compute (at least one); the first is the one behind pad_g_corrected.", attenuation);
        row(ui, "inclination", "Estimate inclination angle distributions from echo normals.", inclination);
        row(ui, "n_iad_bins", "Bins of the inclination histograms over 0–90 degrees.", n_iad_bins);
        row(ui, "knn_normal", "Neighbours in the PCA that gives each echo its normal.", knn_normal);
        row(ui, "triangle_lmax", "Longest edge of a Bailey triangle facet (m).", triangle_lmax);
        row(ui, "unbounded_range", "Length traced for pulses without an echo; infinite = to the grid edge.", unbounded_range);
    });
}

/// Every setting of [`sylva_rs::leaves::model::AddLeaves`].
pub fn add_leaves(ui: &mut egui::Ui, p: &mut sylva_rs::leaves::model::AddLeaves) {
    let sylva_rs::leaves::model::AddLeaves { shape, max_branch_distance, jitter, seed } = p;
    egui::Grid::new("all add_leaves").num_columns(2).show(ui, |ui| {
        row(ui, "max_branch_distance", "Leaves within this distance (m) of a QSM axis point away from it; farther ones take a random in-plane direction.", max_branch_distance);
        row(ui, "jitter", "Random displacement of a leaf centre from its seed point (m).", jitter);
        row(ui, "seed", "Seed of the random draws.", seed);
    });
    nested(ui, "shape", "Blade and size of every leaf.", |ui| leaf_shape(ui, shape));
}

/// Every setting of [`sylva_rs::coreg::pipeline::CoregConfig`].
pub fn coreg_config(ui: &mut egui::Ui, p: &mut sylva_rs::coreg::pipeline::CoregConfig) {
    let sylva_rs::coreg::pipeline::CoregConfig { ground_cell_size, ground_min_coverage, stems, matching, icp, icp_voxel, icp_min_planarity, icp_max_height, use_reflectors, min_reflector_matches, reflector_tolerance, trusted_reflector_matches, trusted_reflector_rmse, min_match_inliers, max_match_ambiguity, ambiguity_margin, max_match_rmse, max_coarse_stem_rmse, height_from_ground, ground_radius, min_ground_cells, max_ground_disagreement, max_pair_distance, screen_pairs, max_pairs_per_scan, min_icp_fitness, max_icp_rmse, min_icp_fitness_above_ground, fitness_min_height, stem_agreement_tolerance, max_coarse_to_fine_shift, recover_unregistered, recovery_rounds, recovery_neighbours, refine_multiview, refinement_rounds, refinement_voxel_sizes, refinement_max_distances, refinement_points_per_scan, refinement_stem_weight, refinement_stem_radius, refinement_min_voxel_points, refinement_max_shift, optimise_globally, reference_scan, reject_outlier_edges, information_patch_points, information_min_sigma, max_prior_shift, max_prior_rotation, workers, memory_per_worker_gb, riscan_filter, reading, min_points_per_scan, max_points_per_scan } = p;
    egui::Grid::new("all coreg_config").num_columns(2).show(ui, |ui| {
        row(ui, "ground_cell_size", "Cell size (m) of each scan's raster terrain model.", ground_cell_size);
        row(ui, "ground_min_coverage", "Least fraction (0-1) of the elevations from -30 to +5 degrees an azimuth of the scan must sample for the terrain in that direction to be fitted from it (refit_visible_ground); None fits the terrain from every return. Tilted scans sample almost none along their tilt axis.", ground_min_coverage);
        row(ui, "icp_voxel", "Voxel size (m) the ICP subsample of each scan is thinned to.", icp_voxel);
        row(ui, "icp_min_planarity", "Planarity gate (0-1) on the ICP points of every scan; 0 keeps foliage, which costs accuracy and can trap ICP in a local minimum.", icp_min_planarity);
        row(ui, "icp_max_height", "Returns higher above ground than this (m) are left out of ICP: the upper canopy is the least repeatable part of the scene and the most moved by wind.", icp_max_height);
        row(ui, "use_reflectors", "Try reflective targets before stems where both scans saw at least min_reflector_matches; far more precise, but they usually cover only part of a survey.", use_reflectors);
        row(ui, "min_reflector_matches", "Targets both scans must hold, and a reflector match must bring into agreement, for it to be attempted and to succeed; never fewer than 3.", min_reflector_matches);
        row(ui, "reflector_tolerance", "Distance (m) within which a transformed target counts as matched; also how far ICP may move from a trusted reflector pose before the targets' own pose is kept instead.", reflector_tolerance);
        row(ui, "trusted_reflector_matches", "A reflector match with at least this many targets, agreeing within trusted_reflector_rmse, is accepted even when ICP then fails its tests; 0 always requires ICP to agree.", trusted_reflector_matches);
        row(ui, "trusted_reflector_rmse", "RMS target disagreement (m) a reflector match must stay under to be trusted.", trusted_reflector_rmse);
        row(ui, "min_match_inliers", "Stem correspondences a coarse match needs to reach ICP; permissive, since ICP fitness decides.", min_match_inliers);
        row(ui, "max_match_ambiguity", "A coarse match whose best distinctly different rival has more than this share (0-1) of its inliers is ambiguous: both are refined by ICP and the pair is accepted only if one fits the above-ground points clearly better.", max_match_ambiguity);
        row(ui, "ambiguity_margin", "Factor by which the winner's above-ground fitness must exceed its rival's for an ambiguous match to be accepted.", ambiguity_margin);
        row(ui, "max_match_rmse", "Largest RMS scatter (m) of a coarse match's own stem correspondences.", max_match_rmse);
        row(ui, "max_coarse_stem_rmse", "Cap (m) on the median horizontal disagreement of the matched stems under the coarse transform; infinite (the default) disables it.", max_coarse_stem_rmse);
        row(ui, "height_from_ground", "Take a stem match's vertical offset from the two terrain models where both saw ground rather than from the matched stems, whose heights rest on the terrain exactly where it is least certain.", height_from_ground);
        row(ui, "ground_radius", "Terrain cells further than this (m) from a scanner are left out of height comparisons: there ground returns are sparse and grazing and the model is mostly understorey.", ground_radius);
        row(ui, "min_ground_cells", "Shared observed terrain cells a height comparison needs.", min_ground_cells);
        row(ui, "max_ground_disagreement", "A pair whose terrain models still differ by more than this (m, median over the shared ground) after ICP is refused; None disables the test.", max_ground_disagreement);
        row(ui, "max_pair_distance", "Pairs whose approximate scanner positions are further apart (m) are not tried.", max_pair_distance);
        row(ui, "screen_pairs", "Match every pair's stems first and run ICP only on the survivors.", screen_pairs);
        row(ui, "max_pairs_per_scan", "0 keeps every pair (Python's None and 0 alike).", max_pairs_per_scan);
        row(ui, "min_icp_fitness", "Least ICP fitness (0-1, over all source points) of an accepted pair; it falls with the distance between scans as less of each is shared.", min_icp_fitness);
        row(ui, "max_icp_rmse", "Largest ICP inlier RMSE (m) of an accepted pair.", max_icp_rmse);
        row(ui, "min_icp_fitness_above_ground", "Least fitness (0-1) over source points higher than fitness_min_height: ground is planar and fits under any horizontal shift, so stems, branches and logs must agree too.", min_icp_fitness_above_ground);
        row(ui, "fitness_min_height", "Height above ground (m) from which points count in the above-ground fitness; <= 0 skips that test.", fitness_min_height);
        row(ui, "stem_agreement_tolerance", "If ICP leaves the matched stems this much (m) further apart than the coarse match did, the coarse transform is kept: ICP slid somewhere unrelated.", stem_agreement_tolerance);
        row(ui, "max_coarse_to_fine_shift", "ICP moving further than this (m) from the coarse solution has diverged, and the pair is refused.", max_coarse_to_fine_shift);
        row(ui, "recover_unregistered", "Retry each scan left unregistered against the combined registered survey: it can overlap several registered scans partly without overlapping any one of them enough.", recover_unregistered);
        row(ui, "recovery_rounds", "Passes of that recovery, each able to tie in scans the previous one registered; treated as at least 1.", recovery_rounds);
        row(ui, "recovery_neighbours", "Nearest registered scans whose points are merged into the target a recovery attempt is registered against.", recovery_neighbours);
        row(ui, "refine_multiview", "Refine every registered pose in one joint Gauss-Newton over the point-to-plane correspondences of every accepted pair plus the matched stems (refine_joint).", refine_multiview);
        row(ui, "refinement_rounds", "Associations per level of that refinement; treated as at least 1.", refinement_rounds);
        row(ui, "refinement_voxel_sizes", "Voxel sizes (m) of its levels, coarse to fine.", refinement_voxel_sizes);
        row(ui, "refinement_max_distances", "Correspondence cut-off (m) at each of those levels.", refinement_max_distances);
        row(ui, "refinement_points_per_scan", "Cap on the points of each scan at each level, a seeded random subset beyond it.", refinement_points_per_scan);
        row(ui, "refinement_stem_weight", "Share (0-1) of each pair's weight carried by its matched stems.", refinement_stem_weight);
        row(ui, "refinement_stem_radius", "Horizontal radius (m) within which mutually nearest stems of a pair are tied together.", refinement_stem_radius);
        row(ui, "refinement_min_voxel_points", "A voxel needs at least this many points for its centroid to take part.", refinement_min_voxel_points);
        row(ui, "refinement_max_shift", "A refinement moving any scan further than this (m) is discarded.", refinement_max_shift);
        row(ui, "optimise_globally", "Solve all poses together over the pose graph of accepted pairs; off, the poses stay as the spanning tree over the edges placed them.", optimise_globally);
        row(ui, "reference_scan", "Index of the scan whose levelled frame is the world frame, held fixed; clamped into range, and replaced if that scan was set aside or no accepted pair touches it.", reference_scan);
        row(ui, "reject_outlier_edges", "Drop accepted pairs whose measured transform the rest of the graph contradicts (solve-and-reject passes).", reject_outlier_edges);
        row(ui, "information_patch_points", "ICP correspondences counted as one independent observation when weighting pose-graph edges: neighbouring residuals share the error of the surface they sample.", information_patch_points);
        row(ui, "information_min_sigma", "Floor (m) on the point-to-plane residual that weights an edge.", information_min_sigma);
        row(ui, "max_prior_shift", "With priors: results putting a scanner further than this (m) from its prior position are refused.", max_prior_shift);
        row(ui, "max_prior_rotation", "With priors: if set, results rotated more than this (degrees) from the prior are refused too; None by default, since recorded headings can be wrong by any amount.", max_prior_rotation);
        row(ui, "workers", "Scans prepared and pairs registered at once; 0 picks from the cores and free memory.", workers);
        row(ui, "memory_per_worker_gb", "0 leaves memory out of the choice of workers.", memory_per_worker_gb);
        row(ui, "riscan_filter", "RiSCAN PRO's RXP import filter applied when reading (riscan_like_mask): \"none\", \"current\" (drops echoes within 0.5 m of the scanner) or \"legacy\" (also the weak, isolated echoes the older conversion discarded).", riscan_filter);
        row(ui, "min_points_per_scan", "Scans with fewer points (after the reading filters) are set aside rather than processed.", min_points_per_scan);
        row(ui, "max_points_per_scan", "Most points a scan is prepared from, after the reading filters; a larger scan is thinned by an even stride through its recording order (stride_subsample), so the whole rotation stays covered. 0 reads every point (Python's None and 0 alike). Only preparation is capped: merge_clouds always merges every point.", max_points_per_scan);
    });
    nested(ui, "stems", "Stem detection, in the detector's coregistration mode.", |ui| stem_params(ui, stems));
    nested(ui, "matching", "Settings of the global stem-map match that gives a pair its coarse transform.", |ui| coreg_match_params(ui, matching));
    nested(ui, "icp", "Settings of the ICP that refines each pair.", |ui| icp_config(ui, icp));
    nested(ui, "reading", "Bounds and RiVLib options applied while reading each scan file.", |ui| reading_options(ui, reading));
}

/// Every setting of [`sylva_rs::coreg::matching::MatchParams`].
pub fn coreg_match_params(ui: &mut egui::Ui, p: &mut sylva_rs::coreg::matching::MatchParams) {
    let sylva_rs::coreg::matching::MatchParams { min_pair_distance, max_pair_distance, pair_distance_tolerance, inlier_tolerance, diameter_rel_tolerance, diameter_abs_tolerance, use_diameters, max_stems, max_hypotheses, min_inliers, early_exit_inliers, distinct_translation, distinct_yaw_deg, refine_iterations } = p;
    egui::Grid::new("all coreg_match_params").num_columns(2).show(ui, |ui| {
        row(ui, "min_pair_distance", "Stem pairs closer than this are ambiguous and ignored (m).", min_pair_distance);
        row(ui, "max_pair_distance", "Stem pairs further apart are rarely seen from both scans (m).", max_pair_distance);
        row(ui, "pair_distance_tolerance", "Tolerance on pair separation (m).", pair_distance_tolerance);
        row(ui, "inlier_tolerance", "Horizontal stem-to-stem distance that counts as a match (m).", inlier_tolerance);
        row(ui, "diameter_rel_tolerance", "Two stems' diameters may differ by this fraction of the larger ...", diameter_rel_tolerance);
        row(ui, "diameter_abs_tolerance", "... or by this much (m), whichever is larger, and still match.", diameter_abs_tolerance);
        row(ui, "use_diameters", "Whether diameters take part at all; off, stems match on position alone.", use_diameters);
        row(ui, "max_stems", "Only the best stems of each scan take part (cost is quadratic).", max_stems);
        row(ui, "max_hypotheses", "Budget of two-stem correspondences tried (each is one yaw + translation hypothesis).", max_hypotheses);
        row(ui, "min_inliers", "Fewest matched stems for success; below it the result is empty.", min_inliers);
        row(ui, "early_exit_inliers", "Stop once a hypothesis has this many inliers.", early_exit_inliers);
        row(ui, "distinct_translation", "A rival hypothesis must differ by this much translation (m) ...", distinct_translation);
        row(ui, "distinct_yaw_deg", "... or this much yaw (degrees) to count as a different solution.", distinct_yaw_deg);
        row(ui, "refine_iterations", "Rounds of re-estimating the transform from the current inliers and re-matching after the search; stops early when a round is no better.", refine_iterations);
    });
}

/// Every setting of [`sylva_rs::coreg::icp::IcpConfig`].
pub fn icp_config(ui: &mut egui::Ui, p: &mut sylva_rs::coreg::icp::IcpConfig) {
    let sylva_rs::coreg::icp::IcpConfig { voxel_sizes, max_distances, max_iterations, method, robust, robust_scale, trim_fraction, trim_ramp, min_planarity, normal_neighbours, translation_tolerance, rotation_tolerance, fitness_threshold, damping, max_points, plateau_tolerance, plateau_patience, seed } = p;
    egui::Grid::new("all icp_config").num_columns(2).show(ui, |ui| {
        row(ui, "voxel_sizes", "Voxel size (m) of each pyramid level, coarse to fine; source and target are thinned to voxel centroids at each.", voxel_sizes);
        row(ui, "max_distances", "Correspondence cut-off per level; None means 5 x voxel.", max_distances);
        row(ui, "max_iterations", "Iteration cap per level.", max_iterations);
        choice(ui, "method", "\"point_to_plane\" or \"point_to_point\".", method, &["point_to_plane", "point_to_point"]);
        choice(ui, "robust", "\"huber\", \"tukey\" or \"none\".", robust, &["huber", "tukey", "none"]);
        row(ui, "robust_scale", "Lower bound (m) of the adaptive robust scale, which is otherwise the median absolute residual of the iteration.", robust_scale);
        row(ui, "trim_fraction", "Fraction (0-1) of the closest correspondences kept once trimming is fully in; 1 disables trimming.", trim_fraction);
        row(ui, "trim_ramp", "Iterations per level over which trimming is phased in from none to trim_fraction; 0 applies it from the first iteration.", trim_ramp);
        row(ui, "min_planarity", "Planarity (0-1) a target point needs for point-to-plane; 0 disables the gate.", min_planarity);
        row(ui, "normal_neighbours", "Neighbours (the point included) in the PCA that gives each target point its normal and planarity; a level with fewer points has no normals and falls back to point-to-point.", normal_neighbours);
        row(ui, "translation_tolerance", "A step moving less than this (m) and turning less than rotation_tolerance ends the level as converged.", translation_tolerance);
        row(ui, "rotation_tolerance", "Rotation part (radians) of the convergence test; see translation_tolerance.", rotation_tolerance);
        row(ui, "fitness_threshold", "Distance (m) within which a source point counts as fitted in the final fitness / inlier_rmse evaluation.", fitness_threshold);
        row(ui, "damping", "Damping added to the diagonal of the point-to-plane normal equations, as a fraction of their mean diagonal (dimensionless).", damping);
        row(ui, "max_points", "Cap on the points per level after voxel thinning, source and target alike; beyond it a seeded random subset is used.", max_points);
        row(ui, "plateau_tolerance", "A step (translation in m plus 10 x rotation in radians) smaller than this fraction of the previous iteration's RMSE counts as stalled; 0 disables the plateau stop. The first iteration of a level, which has no previous RMSE, never counts.", plateau_tolerance);
        row(ui, "plateau_patience", "Consecutive stalled iterations that end a level.", plateau_patience);
        row(ui, "seed", "Seed of the random subsets drawn above max_points.", seed);
    });
}

/// Every setting of [`sylva_rs::coreg::pipeline::ReadingOptions`].
pub fn reading_options(ui: &mut egui::Ui, p: &mut sylva_rs::coreg::pipeline::ReadingOptions) {
    let sylva_rs::coreg::pipeline::ReadingOptions { library, drop_pseudo_echoes, echoes, stride, shot_stride, bounds, any, mta, merged_mta } = p;
    egui::Grid::new("all reading_options").num_columns(2).show(ui, |ui| {
        row(ui, "library", "RiVLib directory or library file to load for .rxp; None finds it the usual way.", library);
        row(ui, "drop_pseudo_echoes", "Drop RiVLib's pseudo echoes (flag bit 4) when reading .rxp.", drop_pseudo_echoes);
        choice(ui, "echoes", "Echo selection for .rxp: \"all\", \"first\", \"last\" or \"single\".", echoes, &["all", "first", "last", "single"]);
        row(ui, "stride", "Keep every stride-th point (1 = all); splits multi-echo pulses.", stride);
        row(ui, "shot_stride", "Keep every shot_stride-th laser pulse with all its echoes (1 = all).", shot_stride);
        row(ui, "bounds", "(min, max) of range (m, from the scanner), deviation, reflectance and amplitude, in that order; None leaves a side open.", bounds);
        row(ui, "any", "Whether any option was given (a reason then says \"after filtering\").", any);
        row(ui, "mta", "Multiple-time-around resolution of .rxp while the scans are registered. Off by default: late echoes are then placed too near the scanner, as a shell of noise, but the reading is fast and the registration uses stems and terrain, which that noise does not reach.", mta);
        row(ui, "merged_mta", "The same for the scans read into the merged cloud. Resolved by default where the RiVLib shim is found, so that the cloud that is kept carries no multiple-time-around noise.", merged_mta);
    });
}

/// Every setting of [`sylva_rs::io::riegl::RxpOptions`].
pub fn rxp_options(ui: &mut egui::Ui, p: &mut sylva_rs::io::riegl::RxpOptions) {
    let sylva_rs::io::riegl::RxpOptions { library, drop_pseudo_echoes, min_range, max_range, stride, shot_stride, max_points, echoes, mta, fill_missing, zenith_range } = p;
    egui::Grid::new("all rxp_options").num_columns(2).show(ui, |ui| {
        row(ui, "library", "Explicit RiVLib directory or library file.", library);
        row(ui, "drop_pseudo_echoes", "Drop pseudo echoes (flag bit 4).", drop_pseudo_echoes);
        row(ui, "min_range", "Minimum range (m); RiSCAN's default export drops < 0.5.", min_range);
        row(ui, "max_range", "Maximum range (m); points farther than this are dropped. Infinite by default.", max_range);
        row(ui, "stride", "Keep every stride-th point (1 = all). Splits multi-echo pulses; prefer shot_stride for pulse data.", stride);
        row(ui, "shot_stride", "Keep every shot_stride-th pulse with all its echoes (1 = all).", shot_stride);
        row(ui, "max_points", "Read at most this many points.", max_points);
        choice(ui, "echoes", "Echo selection: all, first, last, single.", echoes, &["all", "first", "last", "single"]);
        row(ui, "fill_missing", "Recover the pulses that returned nothing from the timing and geometry of those that did (reconstruct); shot_stride then counts fired pulses, recorded or not. Only read_rxp_shots carries them, with MTA resolution first where the shim is built.", fill_missing);
        row(ui, "zenith_range", "First and last zenith of the mirror sweep (degrees) for fill_missing, from the scan pattern; None takes the extremes recorded.", zenith_range);
    });
    nested(ui, "mta", "Multiple-time-around resolution (RiSCAN-like conversion); see rxp_mta. The default tries the shim and falls back to plain libscanifc reading when it is not built.", |ui| mta_options(ui, mta));
}

/// Every setting of [`sylva_rs::io::rxp_mta::MtaOptions`].
pub fn mta_options(ui: &mut egui::Ui, p: &mut sylva_rs::io::rxp_mta::MtaOptions) {
    let sylva_rs::io::rxp_mta::MtaOptions { mode, decision, shim, max_zone, keep_uncertain, weak_amplitude, weak_range, notch, max_lines, params } = p;
    egui::Grid::new("all mta_options").num_columns(2).show(ui, |ui| {
        row(ui, "mode", "Whether MTA resolution through the shim is attempted, required or skipped.", mode);
        row(ui, "decision", "How the zone and keep/drop are decided from the evidence.", decision);
        row(ui, "shim", "Explicit libsylva_rivlib file or directory.", shim);
        row(ui, "max_zone", "Zone hypotheses asked from RiVLib (1..=8).", max_zone);
        row(ui, "keep_uncertain", "Keep MTA-uncertain echoes (flagged mta_uncertain_point) instead of dropping them.", keep_uncertain);
        row(ui, "weak_amplitude", "Dynamic-trigger rule: drop echoes below this amplitude (dB) ...", weak_amplitude);
        row(ui, "weak_range", "... when their zone-1 range is below this (m).", weak_range);
        row(ui, "notch", "Apply the RXP's notch window to resolved zone-1 echoes.", notch);
        row(ui, "max_lines", "Stop after this many scan lines (tests, quick looks).", max_lines);
    });
    nested(ui, "params", "Thresholds and window sizes of the three decision passes.", |ui| mta_params(ui, params));
}

/// Every setting of [`sylva_rs::io::mta::MtaParams`].
pub fn mta_params(ui: &mut egui::Ui, p: &mut sylva_rs::io::mta::MtaParams) {
    let sylva_rs::io::mta::MtaParams { tol, window, line_nb, line_window, min_votes, max_ratio, weak_db, window2, line_nb2, min_votes2, window3, line_nb3, bucket, min_density3, ratio3, max_range, zone_scale } = p;
    egui::Grid::new("all mta_params").num_columns(2).show(ui, |ui| {
        row(ui, "tol", "Range tolerance (m) for two echoes to count as the same surface.", tol);
        row(ui, "window", "Half window in shots along the line, pass 1.", window);
        row(ui, "line_nb", "Neighbouring lines each side, pass 1.", line_nb);
        row(ui, "line_window", "Half window in shots within a neighbouring line (passes 1 and 2).", line_window);
        row(ui, "min_votes", "Minimum votes for the winner, pass 1.", min_votes);
        row(ui, "max_ratio", "Largest rival/winner vote ratio still accepted, pass 1.", max_ratio);
        row(ui, "weak_db", "Echoes below this reflectance (dB) cast no votes (noise).", weak_db);
        row(ui, "window2", "Half window in shots, pass 2.", window2);
        row(ui, "line_nb2", "Neighbouring lines each side, pass 2.", line_nb2);
        row(ui, "min_votes2", "Minimum anchor votes for the winner, pass 2 (it must also beat the rival).", min_votes2);
        row(ui, "window3", "Half window in shots, pass 3 (all lines used).", window3);
        row(ui, "line_nb3", "Neighbouring lines each side, pass 3.", line_nb3);
        row(ui, "bucket", "Range bucket (m) of the pass-3 heat map.", bucket);
        row(ui, "min_density3", "Minimum bucket density for the winner, pass 3.", min_density3);
        row(ui, "ratio3", "Winner/rival density ratio required, pass 3.", ratio3);
        row(ui, "max_range", "Range extent (m) of the heat map.", max_range);
        row(ui, "zone_scale", "Acceptance thresholds of zone k >= 3 are multiplied by zone_scale^(k-2): wrong far hypotheses coincide more easily, and far zones are rare, so they must show more evidence.", zone_scale);
    });
}

/// Every setting of [`sylva_rs::change::qsm::CompareParams`].
pub fn compare_params(ui: &mut egui::Ui, p: &mut sylva_rs::change::qsm::CompareParams) {
    let sylva_rs::change::qsm::CompareParams { height_step, max_base_distance, max_angle, parent_penalty, direction_reach, min_measured, min_fits, radius_sigma, clip, min_observed, max_filled, top_band, crown_branch_length, crown_slice } = p;
    egui::Grid::new("all compare_params").num_columns(2).show(ui, |ui| {
        row(ui, "height_step", "Height bins of the stem profile (m).", height_step);
        row(ui, "max_base_distance", "Farthest two branch bases may be apart to match (m).", max_base_distance);
        row(ui, "max_angle", "Largest angle between two branch directions to match (deg).", max_angle);
        row(ui, "parent_penalty", "Added to a pair's matching cost when their parents are not matched to each other (the cost is base distance over max_base_distance plus angle over max_angle).", parent_penalty);
        row(ui, "direction_reach", "Length of branch past its first cylinder over which its direction is taken (m).", direction_reach);
        row(ui, "min_measured", "Share of a stem bin's length, or of a branch's length, that must be measured in a model for that part to be trusted.", min_measured);
        row(ui, "min_fits", "Measured stem cylinders a bin needs in each model to be trusted.", min_fits);
        row(ui, "radius_sigma", "Radius uncertainty of one fit added in quadrature (m).", radius_sigma);
        row(ui, "clip", "Bins further than this many of their own uncertainties from the mean increment are left out of it.", clip);
        row(ui, "min_observed", "Share of a branch's samples a grid must have observed; below it the branch is unobserved.", min_observed);
        row(ui, "max_filled", "Share of the observed samples holding returns above which the branch is present rather than lost (or new).", max_filled);
        row(ui, "top_band", "A model's height is trusted when a measured cylinder reaches within this distance of its top (m).", top_band);
        row(ui, "crown_branch_length", "As in tree_metrics.", crown_branch_length);
        row(ui, "crown_slice", "Slice height (m) of the crown volume, as in tree_metrics.", crown_slice);
    });
}

/// Every setting of [`sylva_rs::voxel::WriteOptions`].
pub fn write_options(ui: &mut egui::Ui, p: &mut sylva_rs::voxel::WriteOptions) {
    let sylva_rs::voxel::WriteOptions { include_unobserved, filled_only } = p;
    egui::Grid::new("all write_options").num_columns(2).show(ui, |ui| {
        row(ui, "include_unobserved", "Also write voxels no ray reached.", include_unobserved);
        row(ui, "filled_only", "Only voxels holding an echo (overrides include_unobserved).", filled_only);
    });
}

/// Every setting of [`sylva_rs::trees::understorey::UnderstoreyParams`].
pub fn understorey_params(ui: &mut egui::Ui, p: &mut sylva_rs::trees::understorey::UnderstoreyParams) {
    let sylva_rs::trees::understorey::UnderstoreyParams { max_height, min_height, min_tree_height, stem_margin } = p;
    egui::Grid::new("all understorey_params").num_columns(2).show(ui, |ui| {
        row(ui, "max_height", "Vegetation up to this height above ground (m) is understorey unless it is part of a tree. What belongs to no tree above it (crown points the segmentation let go) is left unclassified.", max_height);
        row(ui, "min_height", "Points lower than this (m) are not understorey: litter, and the remnants of the ground the ground filter left.", min_height);
        row(ui, "min_tree_height", "A tree lower than this (m) is understorey itself, with all its points: a shrub or a sapling that was found as a stem. 0 keeps every tree a tree.", min_tree_height);
        row(ui, "stem_margin", "Before the trees are segmented, the points within this distance (m) of the surface of a detected stem are that stem and not understorey. It is not used once the points carry tree labels.", stem_margin);
    });
}
#[cfg(test)]
mod tests {
    use super::*;

    /// Every editor draws, and leaves the settings it was given as they were.
    #[test]
    fn every_editor_draws_its_defaults() {
        let mut params = sylva_rs::trees::stems::StemParams::default();
        let mut coreg = sylva_rs::coreg::pipeline::CoregConfig::default();
        let mut rxp = sylva_rs::io::riegl::RxpOptions::default();
        let mut voxels = VoxelSettings::default();
        let mut epochs = crate::epochs::Settings::default();
        let before = (format!("{params:?}"), format!("{coreg:?}"), format!("{rxp:?}"), format!("{voxels:?}"), format!("{epochs:?}"));
        for _ in 0..2 {
            egui::__run_test_ui(|ui| {
                csf_params(ui, &mut Default::default());
                pmf_params(ui, &mut Default::default());
                stem_params(ui, &mut params);
                height_percentile(ui, &mut 100.0);
                segment_params(ui, &mut Default::default());
                prune_params(ui, &mut Default::default());
                plot_params(ui, &mut Default::default());
                wood_settings(ui, &mut Default::default());
                angle_settings(ui, &mut Default::default());
                leaf_settings(ui, &mut Default::default());
                canopy_settings(ui, &mut Default::default());
                icp_params(ui, &mut Default::default());
                m3c2_params(ui, &mut crate::analysis::m3c2_start());
                quality_settings(ui, &mut Default::default());
                epoch_settings(ui, &mut epochs);
                coreg_config(ui, &mut coreg);
                rxp_options(ui, &mut rxp);
                scan_settings(ui, &mut Default::default());
                gap_settings(ui, &mut Default::default());
                hemi_settings(ui, &mut Default::default());
                voxel_settings(ui, &mut voxels);
                write_options(ui, &mut Default::default());
                clean_settings(ui, &mut Default::default());
                understorey_settings(ui, &mut Default::default());
                assert!(!section(ui, "test", |ui| noise_params(ui, &mut Default::default())));
            });
        }
        assert_eq!(before, (format!("{params:?}"), format!("{coreg:?}"), format!("{rxp:?}"), format!("{voxels:?}"), format!("{epochs:?}")));
    }

    /// A value the library leaves unset is shown as such, and can be given.
    #[test]
    fn unset_values_are_shown_not_edited() {
        let mut limit: Option<f64> = None;
        let mut list = vec![0.1, 0.2];
        let (mut nan, mut inf) = (f64::NAN, f64::INFINITY);
        egui::__run_test_ui(|ui| {
            limit.edit(ui);
            list.edit(ui);
            nan.edit(ui);
            inf.edit(ui);
        });
        assert!(limit.is_none() && list == [0.1, 0.2] && nan.is_nan() && inf.is_infinite());
        assert_eq!(<Option<f64>>::Some(f64::blank()), Some(0.0));
    }
}
