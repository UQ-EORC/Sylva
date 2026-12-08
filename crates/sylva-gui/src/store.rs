// Sylva: LiDAR processing for forest ecology and remote sensing research.
// Copyright (C) 2026 Tim Devereux, The University of Queensland.
// Free software under the GNU General Public License v3.0 or later;
// see the LICENSE file. There is no warranty, to the extent permitted by law.
//! The settings of the tools as JSON, so that they are remembered from one
//! run to the next. Each setting is stored under its name and taken up again
//! by name: one that is missing from what was stored, or holds something
//! that cannot be read, keeps the value it has, so that settings written by
//! an older version are taken up as far as they still apply.

use std::path::PathBuf;

use serde_json::{json, Value};
use sylva_rs::canopy::hemi::Lens;
use sylva_rs::change::points::Orientation;
use sylva_rs::io::rxp_mta::{MtaDecision, MtaMode};
use sylva_rs::voxel::{Attenuation, BeamSpec, Lad, WeightMethod};

use crate::settings::Blank;

/// A setting that can be stored and taken up again.
pub trait Store {
    fn store(&self) -> Value;
    /// Take the stored value, if it can be read as one of this kind.
    fn recall(&mut self, stored: &Value);
}

/// `Store` for a structure, field by field. Every field is named, either to
/// be stored or after `skip`: one added to the structure does not compile
/// here until it is.
#[macro_export]
macro_rules! store_fields {
    ($t:ty { $($f:ident),* $(,)? } $(skip { $($s:ident),* $(,)? })?) => {
        impl $crate::store::Store for $t {
            fn store(&self) -> serde_json::Value {
                let Self { $($f: _,)* $($($s: _,)*)? } = self;
                let mut map = serde_json::Map::new();
                $(map.insert(stringify!($f).to_string(), $crate::store::Store::store(&self.$f));)*
                serde_json::Value::Object(map)
            }

            fn recall(&mut self, stored: &serde_json::Value) {
                $(if let Some(value) = stored.get(stringify!($f)) {
                    $crate::store::Store::recall(&mut self.$f, value);
                })*
            }
        }
    };
}

macro_rules! integers {
    ($($t:ty),*) => {$(
        impl Store for $t {
            fn store(&self) -> Value {
                json!(*self)
            }

            fn recall(&mut self, stored: &Value) {
                if let Some(v) = stored.as_i64().and_then(|v| <$t>::try_from(v).ok()).or_else(|| stored.as_u64().and_then(|v| <$t>::try_from(v).ok())) {
                    *self = v;
                }
            }
        }
    )*};
}
integers!(usize, i64, u64, u32, u8);

/// JSON has no number that is not finite: those are stored by name.
fn float(v: f64) -> Value {
    if v.is_finite() {
        json!(v)
    } else if v.is_nan() {
        json!("nan")
    } else if v > 0.0 {
        json!("inf")
    } else {
        json!("-inf")
    }
}

fn float_of(stored: &Value) -> Option<f64> {
    match stored {
        Value::Number(n) => n.as_f64(),
        Value::String(s) => match s.as_str() {
            "nan" => Some(f64::NAN),
            "inf" => Some(f64::INFINITY),
            "-inf" => Some(f64::NEG_INFINITY),
            _ => None,
        },
        _ => None,
    }
}

impl Store for f64 {
    fn store(&self) -> Value {
        float(*self)
    }

    fn recall(&mut self, stored: &Value) {
        if let Some(v) = float_of(stored) {
            *self = v;
        }
    }
}

impl Store for f32 {
    fn store(&self) -> Value {
        float(*self as f64)
    }

    fn recall(&mut self, stored: &Value) {
        if let Some(v) = float_of(stored) {
            *self = v as f32;
        }
    }
}

impl Store for bool {
    fn store(&self) -> Value {
        json!(*self)
    }

    fn recall(&mut self, stored: &Value) {
        if let Some(v) = stored.as_bool() {
            *self = v;
        }
    }
}

impl Store for String {
    fn store(&self) -> Value {
        json!(self)
    }

    fn recall(&mut self, stored: &Value) {
        if let Some(v) = stored.as_str() {
            *self = v.to_string();
        }
    }
}

impl Store for PathBuf {
    fn store(&self) -> Value {
        json!(self.to_string_lossy())
    }

    fn recall(&mut self, stored: &Value) {
        if let Some(v) = stored.as_str() {
            *self = PathBuf::from(v);
        }
    }
}

impl<T: Store, const N: usize> Store for [T; N] {
    fn store(&self) -> Value {
        Value::Array(self.iter().map(Store::store).collect())
    }

    fn recall(&mut self, stored: &Value) {
        if let Some(values) = stored.as_array().filter(|a| a.len() == N) {
            for (slot, value) in self.iter_mut().zip(values) {
                slot.recall(value);
            }
        }
    }
}

impl<A: Store, B: Store> Store for (A, B) {
    fn store(&self) -> Value {
        json!([self.0.store(), self.1.store()])
    }

    fn recall(&mut self, stored: &Value) {
        if let Some([a, b]) = stored.as_array().map(Vec::as_slice) {
            self.0.recall(a);
            self.1.recall(b);
        }
    }
}

/// Not given is stored as null.
impl<T: Store + Blank> Store for Option<T> {
    fn store(&self) -> Value {
        self.as_ref().map_or(Value::Null, Store::store)
    }

    fn recall(&mut self, stored: &Value) {
        if stored.is_null() {
            *self = None;
        } else {
            self.get_or_insert_with(T::blank).recall(stored);
        }
    }
}

impl<T: Store + Blank> Store for Vec<T> {
    fn store(&self) -> Value {
        Value::Array(self.iter().map(Store::store).collect())
    }

    fn recall(&mut self, stored: &Value) {
        if let Some(values) = stored.as_array() {
            *self = values
                .iter()
                .map(|value| {
                    let mut item = T::blank();
                    item.recall(value);
                    item
                })
                .collect();
        }
    }
}

/// `Store` for a choice among plain names.
macro_rules! named {
    ($t:ty { $($v:path => $n:literal),* $(,)? }) => {
        impl Store for $t {
            fn store(&self) -> Value {
                match self {
                    $($v => json!($n),)*
                }
            }

            fn recall(&mut self, stored: &Value) {
                match stored.as_str() {
                    $(Some($n) => *self = $v,)*
                    _ => {}
                }
            }
        }
    };
}
named!(WeightMethod { WeightMethod::Equal => "equal", WeightMethod::Full => "full", WeightMethod::First => "first", WeightMethod::Relative => "relative", WeightMethod::Strongest => "strongest" });
named!(MtaMode { MtaMode::Auto => "auto", MtaMode::Off => "off", MtaMode::On => "on" });
named!(Lens { Lens::Equidistant => "equidistant", Lens::EquisolidAngle => "equisolid", Lens::Orthographic => "orthographic", Lens::Stereographic => "stereographic" });
named!(Attenuation { Attenuation::Fpl => "fpl", Attenuation::Ppl => "ppl", Attenuation::Transmittance => "transmittance", Attenuation::Bailey => "bailey" });

impl Store for Vec<Attenuation> {
    fn store(&self) -> Value {
        Value::Array(self.iter().map(Store::store).collect())
    }

    fn recall(&mut self, stored: &Value) {
        if let Some(values) = stored.as_array() {
            let mut all = Vec::new();
            for value in values {
                for option in [Attenuation::Fpl, Attenuation::Ppl, Attenuation::Transmittance, Attenuation::Bailey] {
                    if option.store() == *value && !all.contains(&option) {
                        all.push(option);
                    }
                }
            }
            *self = all;
        }
    }
}

impl Store for Lad {
    fn store(&self) -> Value {
        match self {
            Lad::Spherical => json!("spherical"),
            Lad::Uniform => json!("uniform"),
            Lad::Planophile => json!("planophile"),
            Lad::Erectophile => json!("erectophile"),
            Lad::Plagiophile => json!("plagiophile"),
            Lad::Extremophile => json!("extremophile"),
            Lad::Ellipsoidal(chi) => json!({ "ellipsoidal": float(*chi) }),
            Lad::TwoParamBeta(mu, nu) => json!({ "beta": [float(*mu), float(*nu)] }),
        }
    }

    fn recall(&mut self, stored: &Value) {
        let read = match stored {
            Value::String(name) => match name.as_str() {
                "spherical" => Some(Lad::Spherical),
                "uniform" => Some(Lad::Uniform),
                "planophile" => Some(Lad::Planophile),
                "erectophile" => Some(Lad::Erectophile),
                "plagiophile" => Some(Lad::Plagiophile),
                "extremophile" => Some(Lad::Extremophile),
                _ => None,
            },
            other => match (other.get("ellipsoidal").and_then(float_of), other.get("beta").and_then(Value::as_array).map(Vec::as_slice)) {
                (Some(chi), _) => Some(Lad::Ellipsoidal(chi)),
                (None, Some([mu, nu])) => float_of(mu).zip(float_of(nu)).map(|(mu, nu)| Lad::TwoParamBeta(mu, nu)),
                _ => None,
            },
        };
        if let Some(lad) = read {
            *self = lad;
        }
    }
}

impl Store for Orientation {
    fn store(&self) -> Value {
        match self {
            Orientation::Direction(p) => json!({ "direction": p.store() }),
            Orientation::Towards(p) => json!({ "towards": p.store() }),
        }
    }

    fn recall(&mut self, stored: &Value) {
        let mut point = [0.0; 3];
        if let Some(p) = stored.get("direction").filter(|p| p.as_array().is_some_and(|a| a.len() == 3)) {
            point.recall(p);
            *self = Orientation::Direction(point);
        } else if let Some(p) = stored.get("towards").filter(|p| p.as_array().is_some_and(|a| a.len() == 3)) {
            point.recall(p);
            *self = Orientation::Towards(point);
        }
    }
}

impl Store for MtaDecision {
    fn store(&self) -> Value {
        match self {
            MtaDecision::Default => json!("model"),
            MtaDecision::Rule => json!("rule"),
            MtaDecision::Model(path) => json!({ "file": path.store() }),
        }
    }

    fn recall(&mut self, stored: &Value) {
        match (stored.as_str(), stored.get("file").and_then(Value::as_str)) {
            (Some("model"), _) => *self = MtaDecision::Default,
            (Some("rule"), _) => *self = MtaDecision::Rule,
            (_, Some(path)) => *self = MtaDecision::Model(PathBuf::from(path)),
            _ => {}
        }
    }
}

store_fields!(BeamSpec { diameter, divergence });
// The outline of the blade is the library's; its size is the setting.
store_fields!(sylva_rs::leaves::model::LeafShape { length, width } skip { vertices, faces });

// ------------------------------------------------ the tools' own settings

store_fields!(crate::ops::CleanSettings { centroid, seed, zmin, zmax });
store_fields!(crate::analysis::QsmSettings { plot, min_height });
store_fields!(crate::analysis::WoodSettings { voxel_size, min_points, by_height, gbs });
store_fields!(crate::analysis::AngleSettings { k, n_bins, min_height });
store_fields!(crate::analysis::LeafSettings { add, voxel_size, res, area_k, measured_angles, angle_k, n_bins, de_wit });
store_fields!(crate::analysis::PadSettings { voxel_size, max_height, clumping, min_height });
store_fields!(crate::analysis::CanopySettings { pad, crown_base_fraction });
store_fields!(crate::analysis::QualitySettings { noise, iterations });
store_fields!(crate::analysis::UnderstoreySettings { params, las_classes });
store_fields!(crate::epochs::Settings { matching, increments, summary, models, registration_sigma, range_sigma });
store_fields!(crate::survey::Settings { config, use_priors, merged_voxel });
// The matrix places one scan: it is not a setting to carry to the next.
store_fields!(crate::pulses::RxpSettings { options } skip { matrix });
store_fields!(crate::pulses::ScanSettings { resolution_deg, max_zenith_deg, max_echoes, echo_separation });
store_fields!(crate::pulses::GapSettings { min_height, height_bin, ring_width, n_azimuth, top_fraction, saturation_gap, lai_method });
store_fields!(crate::pulses::HemiSettings { size, lens, max_zenith_deg, north_deg, mirror, min_height, max_range });
store_fields!(crate::pulses::VoxelSettings { params, max_range, profile_min_beams });

// ---------------------------------------------- the library's structures

store_fields!(sylva_rs::ground::CsfParams { cloth_resolution, rigidness, class_threshold, iterations, time_step });
store_fields!(sylva_rs::ground::PmfParams { cell_size, max_window, slope, initial_distance, max_distance });
store_fields!(sylva_rs::trees::stems::StemParams { slice_min, slice_max, slice_thickness, slice_step, reference_height, min_radius, max_radius, cluster_cell, min_cluster_points, max_cluster_extent, ransac_iterations, ransac_tolerance, max_circles_per_cluster, min_circle_inliers, min_coverage, min_arc_deg, max_circle_rmse, link_radius, link_radius_ratio, min_slices, max_lean_deg, link_radius_abs, prefilter, prefilter_k, prefilter_max_nz, prefilter_max_variation, seed, ransac_block, ransac_presample, recluster_wide, cluster_grid_at_slice_min, band_top_inclusive, shared_rng, taper_weight_power, min_total_points, cluster_seeds });
store_fields!(sylva_rs::trees::SegmentParams { k, max_edge, voxel_size, seed_height, seed_radius, power, bend_cost, bend_power, bend_floor, path_weight, gravity, ground_clearance, height_prior, height_prior_radius, seed_ring, height_prior_power, low_height, low_radius, understorey_height, understorey_band, voxel_origin, bridge, max_reach });
store_fields!(sylva_rs::trees::prune::PruneParams { min_height, merge_radius, max_dbh, min_quality_short, short_slices, min_slenderness, slender_min_dbh });
store_fields!(sylva_rs::qsm::plot::PlotParams { voxel_size, wood, buttress, min_points, max_radius_dbh, qsm });
store_fields!(sylva_rs::qsm::model::QsmParams { k, max_edge, bin_length, min_points, ransac_threshold, max_radius, taper_limit, max_rmse, centre_passes, twig_radius, min_arc_deg, min_inlier_fraction, prune_points, fit_min_points, crop_length, relative_tolerance, base_radius, outlier_sigma, stem_radius_cap, pipe_slack, spacing_scale, radius_power, power_above_spacing, sensor_noise, butt_swell, min_weight, min_mean_weight, min_snr, noise_ratio, place_axes, width_slack, pipe_excess, ring_sections, outline_sections });
store_fields!(sylva_rs::qsm::wood::GbsParams { graph_k, max_edge, base_height, intervals, max_angle, linearity, circle_error, min_points });
store_fields!(sylva_rs::registration::IcpParams { max_correspondence_distance, max_iterations, tolerance, method, trim, normal_k });
store_fields!(sylva_rs::change::points::M3c2Params { normal_scale, projection_scale, max_depth, registration_sigma, min_points, orientation });
store_fields!(sylva_rs::quality::NoiseParams { height_min, height_max, step, thickness, min_radius, max_radius, min_arc, min_inlier_fraction, cut_min, cut_fraction, min_scan_points });
store_fields!(sylva_rs::change::trees::MatchParams { max_distance, dbh_tolerance, max_shrink, dbh_weight, height_weight, merge_factor });
store_fields!(sylva_rs::change::trees::IncrementParams { slice_heights, slice_thickness, search_radius, min_slices, confidence, max_dbh_increment, top_points, height_error, top_radius, top_gap, inlier_threshold, slice_correlation, dbh_accuracy });
store_fields!(sylva_rs::change::summary::SummaryParams { area, years, n_draws, confidence, form_factor, wood_density, seed });
store_fields!(sylva_rs::voxel::VoxelParams { voxel_size, bounds, weighting, occlusion, flat_top, neighbour_prior_min_rays, beam, subvoxel_split, subvoxel_min_beams, average_leaf_area, lad, attenuation, inclination, n_iad_bins, knn_normal, triangle_lmax, unbounded_range });
store_fields!(sylva_rs::leaves::model::AddLeaves { shape, max_branch_distance, jitter, seed });
store_fields!(sylva_rs::coreg::pipeline::CoregConfig { ground_cell_size, ground_min_coverage, stems, matching, icp, icp_voxel, icp_min_planarity, icp_max_height, use_reflectors, min_reflector_matches, reflector_tolerance, trusted_reflector_matches, trusted_reflector_rmse, min_match_inliers, max_match_ambiguity, ambiguity_margin, max_match_rmse, max_coarse_stem_rmse, height_from_ground, ground_radius, min_ground_cells, max_ground_disagreement, max_pair_distance, screen_pairs, max_pairs_per_scan, min_icp_fitness, max_icp_rmse, min_icp_fitness_above_ground, fitness_min_height, stem_agreement_tolerance, max_coarse_to_fine_shift, recover_unregistered, recovery_rounds, recovery_neighbours, refine_multiview, refinement_rounds, refinement_voxel_sizes, refinement_max_distances, refinement_points_per_scan, refinement_stem_weight, refinement_stem_radius, refinement_min_voxel_points, refinement_max_shift, optimise_globally, reference_scan, reject_outlier_edges, information_patch_points, information_min_sigma, max_prior_shift, max_prior_rotation, workers, memory_per_worker_gb, riscan_filter, reading, min_points_per_scan, max_points_per_scan });
store_fields!(sylva_rs::coreg::matching::MatchParams { min_pair_distance, max_pair_distance, pair_distance_tolerance, inlier_tolerance, diameter_rel_tolerance, diameter_abs_tolerance, use_diameters, max_stems, max_hypotheses, min_inliers, early_exit_inliers, distinct_translation, distinct_yaw_deg, refine_iterations });
store_fields!(sylva_rs::coreg::icp::IcpConfig { voxel_sizes, max_distances, max_iterations, method, robust, robust_scale, trim_fraction, trim_ramp, min_planarity, normal_neighbours, translation_tolerance, rotation_tolerance, fitness_threshold, damping, max_points, plateau_tolerance, plateau_patience, seed });
store_fields!(sylva_rs::coreg::pipeline::ReadingOptions { library, drop_pseudo_echoes, echoes, stride, shot_stride, bounds, any, mta, merged_mta });
store_fields!(sylva_rs::io::riegl::RxpOptions { library, drop_pseudo_echoes, min_range, max_range, stride, shot_stride, max_points, echoes, mta, fill_missing, zenith_range });
store_fields!(sylva_rs::io::rxp_mta::MtaOptions { mode, decision, shim, max_zone, keep_uncertain, weak_amplitude, weak_range, notch, max_lines, params });
store_fields!(sylva_rs::io::mta::MtaParams { tol, window, line_nb, line_window, min_votes, max_ratio, weak_db, window2, line_nb2, min_votes2, window3, line_nb3, bucket, min_density3, ratio3, max_range, zone_scale });
store_fields!(sylva_rs::change::qsm::CompareParams { height_step, max_base_distance, max_angle, parent_penalty, direction_reach, min_measured, min_fits, radius_sigma, clip, min_observed, max_filled, top_band, crown_branch_length, crown_slice });
store_fields!(sylva_rs::voxel::WriteOptions { include_unobserved, filled_only });
store_fields!(sylva_rs::trees::understorey::UnderstoreyParams { max_height, min_height, min_tree_height, stem_margin });

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn settings_survive_being_stored() {
        let mut stems = sylva_rs::trees::stems::StemParams { min_slices: 7, max_radius: 1.25, prefilter: false, ..Default::default() };
        let text = serde_json::to_string(&stems.store()).unwrap();
        stems = Default::default();
        stems.recall(&serde_json::from_str(&text).unwrap());
        assert_eq!((stems.min_slices, stems.max_radius, stems.prefilter), (7, 1.25, false));

        // Nested structures, lists, values that are not given and values that are not finite.
        let mut coreg = sylva_rs::coreg::pipeline::CoregConfig::default();
        coreg.stems.min_slices = 9;
        coreg.icp.voxel_sizes = vec![0.4, 0.1];
        coreg.icp.max_distances = None;
        coreg.max_prior_rotation = Some(12.0);
        coreg.reading.bounds[0] = (Some(0.5), None);
        let stored = coreg.store();
        let mut back = sylva_rs::coreg::pipeline::CoregConfig::default();
        back.recall(&serde_json::from_str(&serde_json::to_string(&stored).unwrap()).unwrap());
        assert_eq!(format!("{back:?}"), format!("{coreg:?}"));

        let mut increments = sylva_rs::change::trees::IncrementParams::default();
        assert!(increments.max_dbh_increment.is_nan());
        increments.max_dbh_increment = 0.5;
        increments.recall(&sylva_rs::change::trees::IncrementParams::default().store());
        assert!(increments.max_dbh_increment.is_nan(), "a value that is not set is stored as such");
        let mut rxp = sylva_rs::io::riegl::RxpOptions { max_range: 80.0, ..Default::default() };
        rxp.recall(&sylva_rs::io::riegl::RxpOptions::default().store());
        assert!(rxp.max_range.is_infinite());

        let mut voxels = crate::pulses::VoxelSettings::default();
        voxels.params.lad = Lad::TwoParamBeta(2.0, 3.0);
        voxels.params.weighting = WeightMethod::Strongest;
        voxels.params.attenuation = vec![Attenuation::Ppl, Attenuation::Transmittance];
        voxels.params.beam = Some(BeamSpec { diameter: 0.01, divergence: 0.001 });
        let mut back = crate::pulses::VoxelSettings::default();
        back.recall(&voxels.store());
        assert_eq!(back, voxels);
        let mut m3c2 = crate::analysis::m3c2_start();
        m3c2.recall(&json!({ "orientation": { "towards": [1.0, 2.0, 3.0] }, "min_points": 9 }));
        assert_eq!((m3c2.orientation, m3c2.min_points), (Orientation::Towards([1.0, 2.0, 3.0]), 9));
    }

    #[test]
    fn what_cannot_be_read_is_left_alone() {
        let start = sylva_rs::trees::stems::StemParams::default();
        let mut stems = start.clone();
        // A wrong kind, a negative count, a name that is not a setting, and nothing at all.
        for stored in [json!({ "min_slices": "many", "max_radius": [1, 2], "prefilter": 3, "seed": -4, "unknown": 1 }), json!(null), json!("text"), json!([1, 2, 3])] {
            stems.recall(&stored);
            assert_eq!(format!("{stems:?}"), format!("{start:?}"));
        }
        // One setting of several is taken up, the others kept.
        stems.recall(&json!({ "min_slices": 4 }));
        assert_eq!((stems.min_slices, stems.max_radius), (4, start.max_radius));
        let mut lens = Lens::Equidistant;
        lens.recall(&json!("fisheye"));
        assert_eq!(lens, Lens::Equidistant);
        let mut limit = Some(2.0);
        limit.recall(&json!(null));
        assert_eq!(limit, None);
    }
}
