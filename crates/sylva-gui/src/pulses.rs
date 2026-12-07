// Sylva: LiDAR processing for forest ecology and remote sensing research.
// Copyright (C) 2026 Tim Devereux, The University of Queensland.
// Free software under the GNU General Public License v3.0 or later;
// see the LICENSE file. There is no warranty, to the extent permitted by law.
//! Pulse data: laser pulses with their origins, directions and echoes, the
//! misses included, and what only they can give: gap probability, plant area
//! from it, hemispherical images and ray-traced voxels.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use sylva_rs::canopy::hemi::{self, HemiGeometry, Lens};
use sylva_rs::canopy::profile::{gap_report, GapArrays};
use sylva_rs::canopy::PgapHistogram;
use sylva_rs::voxel::{RayVoxels, VoxelInputs, VoxelParams};
use sylva_rs::{Attr, Point, PointCloud, Raster, Shots};

use crate::analysis::Chart;
use crate::ops::{file_name, OpResult, Outcome};

fn err(e: sylva_rs::Error) -> String {
    e.to_string()
}

/// A picture computed from a layer, shown below the view and saved as PNG.
#[derive(Debug, Clone, PartialEq)]
pub struct Picture {
    pub title: String,
    pub size: [usize; 2],
    /// Rows of RGBA pixels, top row first.
    pub rgba: Vec<u8>,
    pub summary: Vec<String>,
}

fn describe(shots: &Shots) -> String {
    let misses = shots.echo_count.iter().filter(|c| **c == 0).count();
    format!("{} pulses, {} echoes, {} pulses with no return", shots.n_shots(), shots.n_echoes(), misses)
}

/// Read pulse data: a shots file (`.parquet`), a RIEGL `.rxp` scan with the
/// default [`RxpSettings`], or a ray cloud in any point format.
pub fn load(path: &Path) -> OpResult {
    load_with(path, &RxpSettings::default())
}

/// Read pulse data as [`load`] does, an `.rxp` scan as `rxp` says.
pub fn load_with(path: &Path, rxp: &RxpSettings) -> OpResult {
    if has_extension(path, "rxp") {
        return load_rxp(path, rxp);
    }
    let shots = if has_extension(path, "parquet") {
        sylva_rs::io::shots::read_shots(path)
    } else {
        sylva_rs::io::read(path).and_then(|cloud| Shots::from_ray_cloud(&cloud))
    }
    .map_err(|e| format!("{}: {e}", path.display()))?;
    let note = format!("Read {} from {}", describe(&shots), path.display());
    Ok(Outcome::Pulses { name: file_name(path), shots: Box::new(shots), note })
}

fn has_extension(path: &Path, ext: &str) -> bool {
    path.extension().and_then(|e| e.to_str()).is_some_and(|e| e.eq_ignore_ascii_case(ext))
}

/// How a RIEGL `.rxp` scan is read as pulses.
#[derive(Debug, Clone, PartialEq)]
pub struct RxpSettings {
    /// Recover the pulses that returned nothing from the timing and geometry of those that did.
    pub misses: bool,
    /// Keep every n-th pulse fired, with all its echoes (1 = all).
    pub stride: usize,
    /// First and last zenith of the mirror sweep (degrees), from the scan
    /// pattern; `None` takes the extremes recorded, which loses the misses
    /// beyond the outermost return of each line.
    pub zenith: Option<(f64, f64)>,
    /// A 4x4 matrix file (the scan position's SOP, or the `.dat` of a
    /// coregistration) that places the scan; without it the pulses stay in
    /// the scanner's own frame.
    pub matrix: Option<PathBuf>,
}

impl Default for RxpSettings {
    fn default() -> Self {
        RxpSettings { misses: true, stride: 1, zenith: None, matrix: None }
    }
}

/// Read a RIEGL `.rxp` scan as pulses, through RiVLib. With
/// [`RxpSettings::misses`] the pulses that returned nothing are recovered
/// and follow the recorded ones as pulses without echoes.
pub fn load_rxp(path: &Path, settings: &RxpSettings) -> OpResult {
    use sylva_rs::io::riegl::{read_rxp_shots_with_report, RxpOptions};
    if let Some((first, last)) = settings.zenith {
        if !(0.0..=180.0).contains(&first) || !(0.0..=180.0).contains(&last) || (first - last).abs() < 1.0 {
            return Err(format!("the zenith limits of the sweep must lie in 0 to 180 degrees and differ; got {first} and {last}"));
        }
    }
    let opts = RxpOptions { fill_missing: settings.misses, shot_stride: settings.stride.max(1), zenith_range: settings.zenith.filter(|_| settings.misses), ..Default::default() };
    let (mut shots, report) = read_rxp_shots_with_report(path, &opts).map_err(|e| format!("{}: {e}", path.display()))?;
    if shots.n_shots() == 0 {
        return Err(format!("{}: no pulses were read", path.display()));
    }
    let mut note = format!("Read {} from {}", describe(&shots), path.display());
    if opts.shot_stride > 1 {
        note.push_str(&format!(", every {} pulse fired", ordinal(opts.shot_stride)));
    }
    match &report {
        Some(r) => note.push_str(&format!(
            "; {} mirror lines, zenith {:.1} to {:.1} degrees in steps of {:.3}; pulses without a return, of all those fired: {} within the lines, {} before the first return of a line, {} after the last",
            r.n_lines,
            r.zenith_range.0,
            r.zenith_range.1,
            r.zenith_step.abs(),
            r.n_gap,
            r.n_before,
            r.n_after
        )),
        None => note.push_str("; pulses without a return were not recovered, so gap probabilities from these are biased low"),
    }
    if settings.misses && settings.zenith.is_none() {
        note.push_str("; the sweep was taken to end at the outermost returns, so give its zenith limits if the scan saw open sky there");
    }
    match &settings.matrix {
        Some(file) => {
            let t = sylva_rs::Transform::read_matrix_file(file).map_err(|e| format!("{}: {e}", file.display()))?;
            shots = shots.transformed(&t);
            note.push_str(&format!("; placed by the matrix in {}", file.display()));
        }
        None => note.push_str("; in the scanner's own frame"),
    }
    Ok(Outcome::Pulses { name: file_name(path), shots: Box::new(shots), note })
}

fn ordinal(n: usize) -> String {
    let suffix = match (n % 10, n % 100) {
        (_, 11..=13) => "th",
        (1, _) => "st",
        (2, _) => "nd",
        (3, _) => "rd",
        _ => "th",
    };
    format!("{n}{suffix}")
}

pub fn save(shots: &Shots, path: &Path) -> OpResult {
    sylva_rs::io::shots::write_shots(shots, path, &Default::default()).map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(Outcome::Note(format!("Wrote {} to {}", describe(shots), path.display())))
}

/// The pulses of a single scan from its points: each point an echo of a
/// pulse from `origin`. Pulses that returned nothing are not known, so gap
/// probabilities from these are biased low.
pub fn from_scan(name: &str, cloud: &PointCloud, origin: Point) -> OpResult {
    let shots = Shots::from_pointcloud(cloud, origin);
    if shots.n_shots() == 0 {
        return Err("the layer has no finite point".into());
    }
    let note = format!("{name} as pulses from ({:.2}, {:.2}, {:.2}): {} (pulses without a return are not known from points)", origin[0], origin[1], origin[2], describe(&shots));
    Ok(Outcome::Pulses { name: format!("{name} (pulses)"), shots: Box::new(shots), note })
}

/// A simulated scan of a cloud from `origin`: one pulse per cell of an
/// angular grid of `resolution_deg`, with the pulses that meet nothing kept.
pub fn simulate_scan(name: &str, cloud: &PointCloud, origin: Point, resolution_deg: f64) -> OpResult {
    if !(resolution_deg.is_finite() && resolution_deg > 0.0) {
        return Err(format!("the angular step must be positive, got {resolution_deg}"));
    }
    let shots = sylva_rs::synthetic::scan(cloud, origin, resolution_deg, 130.0, 3, 0.3);
    let note = format!("Simulated scan of {name} from ({:.2}, {:.2}, {:.2}): {}", origin[0], origin[1], origin[2], describe(&shots));
    Ok(Outcome::Pulses { name: format!("{name} (simulated scan)"), shots: Box::new(shots), note })
}

/// Height above ground of every echo: the layer's `height` attribute, whose points are the echoes in order.
fn echo_heights(cloud: &PointCloud, shots: &Shots) -> Result<Vec<f64>, String> {
    let h = cloud.attr_f64("height").ok_or("this layer has no 'height' attribute: run Ground and heights first")?;
    if h.len() != shots.n_echoes() {
        return Err("the points of this layer are no longer the echoes of its pulses".into());
    }
    Ok(h)
}

/// Gap probability by zenith and height (Jupp et al. 2009) and the plant
/// area, clumping and cover read from it.
pub fn gap_profile(layer: u64, cloud: &PointCloud, shots: &Shots, min_height: f64, height_bin: f64) -> OpResult {
    let heights = echo_heights(cloud, shots)?;
    let top = heights.iter().copied().filter(|h| h.is_finite()).fold(0.0, f64::max);
    let n_heights = ((top / height_bin).ceil() as usize + 1).max(2);
    let edges: Vec<f64> = (0..=18).map(|k| k as f64 * 5.0).collect();
    let n_azimuth = 8;
    let mut hist = PgapHistogram::new(edges.clone(), n_azimuth, height_bin, n_heights);
    hist.add(shots, &heights, min_height, None);
    let g = GapArrays { zenith_edges: &edges, n_azimuth, height_bin, n_heights, hits: &hist.hits, shots: &hist.shots, min_height };
    let n_rings = edges.len() - 1;
    let first_bin = (min_height / height_bin + 1e-9).floor().max(0.0) as usize;
    let cell = |r: usize, s: usize| &hist.hits[(r * n_azimuth + s) * n_heights..(r * n_azimuth + s + 1) * n_heights];
    let scan_hits: Vec<f64> = (0..n_rings * n_azimuth).map(|i| cell(i / n_azimuth, i % n_azimuth).iter().sum()).collect();
    let scan_low: Vec<f64> = (0..n_rings * n_azimuth).map(|i| cell(i / n_azimuth, i % n_azimuth)[..first_bin.min(n_heights)].iter().sum()).collect();
    let r = gap_report(&g, &[&scan_hits], &[&hist.shots], &[&scan_low], 0.99, 0.005).map_err(err)?;
    let pgap = g.pgap().map_err(err)?;
    // Gap through the whole canopy per ring: the profile at its top bin.
    let zenith = g.zenith();
    let through: Vec<[f64; 2]> = (0..n_rings).map(|ring| [zenith[ring], pgap[ring * n_heights + n_heights - 1]]).filter(|p| p[1].is_finite()).collect();
    let lai_miller = sylva_rs::canopy::lai_from_gap_fraction(&through.iter().map(|p| p[0]).collect::<Vec<_>>(), &through.iter().map(|p| p[1]).collect::<Vec<_>>(), "miller").unwrap_or(f64::NAN);
    let mut summary = vec![
        format!("{:.0} pulses in {n_rings} zenith rings; gap at 57.5° {:.3}{}", r.pulses, r.gap_57, if r.saturated { " (saturated: the plant area is a lower bound)" } else { "" }),
        format!("effective PAI: hinge {:.2}, linear fit {:.2}, weighted {:.2}, Miller integral {lai_miller:.2}", r.pai_hinge, r.pai_linear, r.pai_weighted),
        format!("clumping index at 57.5° {:.2}; hinge PAI corrected for clumping {:.2}", r.clumping, r.pai_hinge_corrected),
        format!("mean leaf angle {:.1}°; canopy height {:.1} m; cover {:.2} at {:.1}°; closure at 57.5° {:.2}", r.mla_linear, r.canopy_height, r.cover, r.cover_zenith, r.closure_57),
    ];
    if shots.echo_count.iter().all(|c| *c > 0) {
        summary.push("These pulses hold no pulse without a return, so every gap is counted as a hit somewhere: the gap probability is biased low and the plant area high.".into());
    }
    let note = format!("Gap profile: PAI {:.2} (hinge), clumping {:.2}, canopy height {:.1} m", r.pai_hinge, r.clumping, r.canopy_height);
    let gap = Chart { title: "Gap probability by zenith".into(), x_label: "zenith angle (°)".into(), y_label: "gap probability".into(), series: vec![("gap".into(), through)], summary: summary.clone(), scatter: false, centred: false };
    let pavd = Chart {
        title: "Plant area volume density (pulses)".into(),
        x_label: "plant area volume density (m²/m³)".into(),
        y_label: "height above ground (m)".into(),
        series: vec![("hinge".into(), r.pavd_hinge.iter().zip(&r.height).map(|(v, h)| [*v, *h]).collect()), ("linear fit".into(), r.pavd_linear.iter().zip(&r.height).map(|(v, h)| [*v, *h]).collect())],
        summary,
        scatter: false,
        centred: false,
    };
    Ok(Outcome::Many(vec![Outcome::Chart { layer, chart: gap, note: String::new() }, Outcome::Chart { layer, chart: pavd, note }]))
}

/// The hemispherical image the scanner would have taken: sky where the
/// pulses through a pixel met no canopy.
pub fn hemispherical(layer: u64, cloud: &PointCloud, shots: &Shots, size: usize, lens: Lens, min_height: f64) -> OpResult {
    let heights = cloud.attr_f64("height").filter(|h| h.len() == shots.n_echoes());
    let geometry = HemiGeometry::new(size, lens, 90.0, 0.0, false).map_err(err)?;
    let image = hemi::from_shots(shots, geometry, heights.as_deref(), if heights.is_some() { min_height } else { 0.0 }, None, None).map_err(err)?;
    let mut rgba = vec![0u8; size * size * 4];
    let (mut sky, mut seen) = (0usize, 0usize);
    for i in 0..size * size {
        let (n, hits) = (image.shots[i], image.hits[i]);
        let px = if n == 0 {
            // Not sampled: outside the image circle, or a direction no pulse went.
            [38, 40, 46]
        } else {
            seen += 1;
            let open = 1.0 - hits as f32 / n as f32;
            if hits == 0 {
                sky += 1;
            }
            let v = (28.0 + open * 215.0) as u8;
            [v, v, (v as f32 * 1.04).min(255.0) as u8]
        };
        rgba[4 * i..4 * i + 3].copy_from_slice(&px);
        rgba[4 * i + 3] = 255;
    }
    if seen == 0 {
        return Err("no pulse points into the upper hemisphere".into());
    }
    let open = sky as f64 / seen as f64;
    let summary = vec![format!("{size} x {size} pixels, {lens:?} projection, north up; {:.1} % of the sampled pixels are open sky", open * 100.0), if heights.is_some() { format!("canopy is every echo above {min_height} m") } else { "no heights on this layer: every echo counts as canopy".into() }];
    let note = format!("Hemispherical image: {:.1} % open sky", open * 100.0);
    Ok(Outcome::Picture { layer, picture: Picture { title: "Hemispherical image".into(), size: [size, size], rgba, summary }, note })
}

/// Ray-traced voxels (after AMAPVox): what each voxel saw of the pulses, and
/// the plant area density from it. The sampled voxels become a layer.
/// Most voxels a grid may hold: beyond this its arrays do not fit in memory.
const MAX_VOXELS: f64 = 3.0e8;

/// Ray-traced voxels of the pulses. The grid is fitted to the echoes within
/// `max_range` of where their pulse was fired (m, 0 = every echo): a real
/// scan has stray echoes hundreds of metres away, and a grid stretched to
/// them is mostly empty.
pub fn voxels(layer: u64, name: &str, shots: &Shots, dtm: Option<&Raster>, voxel_size: f64, max_range: f64) -> OpResult {
    let limit = if max_range > 0.0 { max_range } else { f64::INFINITY };
    let (mut lo, mut hi) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
    for (p, r) in shots.echo_xyz().iter().zip(&shots.echo_range) {
        if *r <= limit && p.iter().all(|v| v.is_finite()) {
            for k in 0..3 {
                lo[k] = lo[k].min(p[k]);
                hi[k] = hi[k].max(p[k]);
            }
        }
    }
    if lo[0] > hi[0] {
        return Err(if max_range > 0.0 { format!("no echo lies within {max_range} m of the scanner") } else { "the pulses have no echoes".to_string() });
    }
    let cells: f64 = (0..3).map(|k| ((hi[k] - lo[k]) / voxel_size).ceil().max(1.0)).product();
    if cells > MAX_VOXELS {
        return Err(format!(
            "a grid of {voxel_size} m voxels over {:.0} x {:.0} x {:.0} m would hold {:.0} million voxels; use larger voxels or a shorter range",
            hi[0] - lo[0],
            hi[1] - lo[1],
            hi[2] - lo[2],
            cells / 1e6
        ));
    }
    // A hair beyond the outermost echoes, which would otherwise fall in the cell past the last.
    for k in 0..3 {
        lo[k] -= 1e-4;
        hi[k] += 1e-4;
    }
    let params = VoxelParams { voxel_size, bounds: Some((lo, hi)), ..Default::default() };
    let mut inputs = VoxelInputs::new(shots);
    inputs.dtm = dtm;
    let grid = sylva_rs::voxel::voxelize(&inputs, &params).map_err(err)?;
    let beams = grid.values("num_beams").map_err(err)?;
    let keep: Vec<usize> = (0..grid.n_voxels()).filter(|&i| beams[i] > 0.0).collect();
    if keep.is_empty() {
        return Err("no voxel was crossed by a pulse".into());
    }
    let [x, y, z] = grid.centers();
    let mut cloud = PointCloud::new(keep.iter().map(|&i| [x[i], y[i], z[i]]).collect());
    for field in ["pad_fpl", "transmittance", "num_beams", "num_hits"] {
        let v = grid.values(field).map_err(err)?;
        cloud.set_attr(field, Attr::F32(keep.iter().map(|&i| v[i] as f32).collect())).map_err(err)?;
    }
    let profile = grid.profile("pad_fpl", 1.0).map_err(err)?;
    let levels = grid.z_levels();
    let curve: Vec<[f64; 2]> = profile.iter().zip(&levels).filter(|(p, _)| p.is_finite()).map(|(p, z)| [*p, z + 0.5 * voxel_size]).collect();
    let pai: f64 = curve.iter().map(|p| p[0]).sum::<f64>() * voxel_size;
    let filled = keep.iter().filter(|&&i| grid.i[sylva_rs::voxel::I::NumHits as usize][i] > 0).count();
    let summary = vec![
        format!("{} x {} x {} voxels of {voxel_size} m; {} crossed by a pulse ({:.1} %), {} with returns", grid.shape[0], grid.shape[1], grid.shape[2], keep.len(), 100.0 * keep.len() as f64 / grid.n_voxels() as f64, filled),
        format!("plant area index from the mean profile {pai:.2} m²/m² (free path length estimator, spherical leaf angles)"),
    ];
    let note = format!("Ray-traced voxels of {name}: {} sampled voxels, PAI {pai:.2}", keep.len());
    let chart = Chart { title: "Plant area density (ray-traced voxels)".into(), x_label: "plant area density (m²/m³)".into(), y_label: "elevation (m)".into(), series: vec![("PAD".into(), curve)], summary, scatter: false, centred: false };
    Ok(Outcome::Voxels { source: layer, name: format!("{name} (voxels {voxel_size} m)"), cloud, grid: Arc::new(grid), chart, note })
}

pub fn export_vox(grid: &RayVoxels, path: &Path) -> OpResult {
    let n = grid.write_vox(path, Default::default()).map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(Outcome::Note(format!("Wrote {n} voxels to {}", path.display())))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ops;

    /// A simulated scan of the synthetic plot from its middle, with heights on its echoes.
    fn scan() -> (PointCloud, Shots) {
        let Ok(Outcome::Layer { cloud, .. }) = ops::synthetic_plot() else { unreachable!() };
        let Ok(Outcome::Pulses { shots, .. }) = simulate_scan("plot", &cloud, [15.0, 15.0, 2.4], 0.5) else { panic!("no scan") };
        let mut echoes = shots.to_pointcloud();
        let Ok(Outcome::Update { attrs, .. }) = ops::ground_and_heights(1, &echoes, &ops::GroundMethod::Csf(Default::default()), 1.0) else { panic!("no ground") };
        for (name, a) in attrs {
            echoes.set_attr(name, a).unwrap();
        }
        (echoes, *shots)
    }

    #[test]
    fn pulses_give_gaps_an_image_and_voxels() {
        let (cloud, shots) = scan();
        assert!(shots.echo_count.contains(&0), "a scan keeps its misses");
        assert_eq!(cloud.len(), shots.n_echoes());

        let Ok(Outcome::Many(charts)) = gap_profile(1, &cloud, &shots, 1.0, 0.5) else { panic!("no gap profile") };
        assert_eq!(charts.len(), 2);
        let Outcome::Chart { chart, .. } = &charts[0] else { panic!() };
        assert!(chart.series[0].1.iter().all(|p| (0.0..=1.0).contains(&p[1])), "gap probabilities lie in 0..1");
        assert!(chart.summary[1].contains("hinge"));

        let Ok(Outcome::Picture { picture, .. }) = hemispherical(1, &cloud, &shots, 200, Lens::Equidistant, 1.0) else { panic!("no image") };
        assert_eq!(picture.rgba.len(), 200 * 200 * 4);
        let centre = &picture.rgba[4 * (100 * 200 + 100)..][..3];
        let corner = &picture.rgba[..3];
        assert_ne!(centre, corner, "the image circle differs from what lies outside it");

        let Ok(Outcome::Voxels { cloud: v, grid, chart, .. }) = voxels(1, "plot", &shots, None, 1.0, 0.0) else { panic!("no voxels") };
        assert!(v.len() > 100 && v.len() <= grid.n_voxels());
        assert!(v.attr("pad_fpl").is_some() && v.attr("transmittance").is_some());
        assert!(chart.series[0].1.iter().any(|p| p[0] > 0.0));

        let dir = std::env::temp_dir().join(format!("sylva_gui_pulses_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        export_vox(&grid, &dir.join("plot.vox")).unwrap();
        save(&shots, &dir.join("plot.parquet")).unwrap();
        let Ok(Outcome::Pulses { shots: back, .. }) = load(&dir.join("plot.parquet")) else { panic!("not read back") };
        assert_eq!((back.n_shots(), back.n_echoes()), (shots.n_shots(), shots.n_echoes()));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn rxp_settings_are_checked_before_reading() {
        let missing = Path::new("no_such_scan.rxp");
        let bad = RxpSettings { zenith: Some((30.0, 30.2)), ..Default::default() };
        assert!(load_rxp(missing, &bad).err().unwrap().contains("zenith limits"));
        assert!(load_rxp(missing, &RxpSettings { zenith: Some((-5.0, 130.0)), ..Default::default() }).is_err());
        // Without RiVLib, or without the file, the error names the file.
        assert!(load(missing).err().unwrap().contains("no_such_scan.rxp"));
        assert_eq!(["1st", "2nd", "3rd", "4th", "11th", "12th", "13th", "21st", "102nd"], [1, 2, 3, 4, 11, 12, 13, 21, 102].map(ordinal));
    }

    /// On a real scan, where one is given: `SYLVA_TEST_RXP` names an `.rxp`
    /// file and `SYLVA_TEST_RXP_MATRIX`, optionally, the matrix that levels it.
    #[test]
    fn a_real_scan_is_read_with_its_misses() {
        let Some(path) = std::env::var_os("SYLVA_TEST_RXP").map(PathBuf::from) else { return };
        let matrix = std::env::var_os("SYLVA_TEST_RXP_MATRIX").map(PathBuf::from);
        let settings = RxpSettings { stride: 16, matrix, ..Default::default() };
        let Outcome::Pulses { shots, note, .. } = load_rxp(&path, &settings).map_err(|e| panic!("{e}")).unwrap() else { panic!("not pulses") };
        println!("{note}");
        let misses = shots.echo_count.iter().filter(|c| **c == 0).count();
        assert!(misses > 0 && misses < shots.n_shots(), "{misses} of {} pulses without a return", shots.n_shots());
        assert!(shots.direction.iter().all(|d| ((d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt() - 1.0).abs() < 1e-6));

        let Outcome::Pulses { shots: plain, note, .. } = load_rxp(&path, &RxpSettings { misses: false, ..settings.clone() }).map_err(|e| panic!("{e}")).unwrap() else { panic!("not pulses") };
        assert!(plain.echo_count.iter().all(|c| *c > 0) && note.contains("biased low"));
        assert!(plain.n_shots() < shots.n_shots());

        let mut echoes = shots.to_pointcloud();
        let Ok(Outcome::Update { attrs, .. }) = ops::ground_and_heights(1, &echoes, &ops::GroundMethod::Csf(Default::default()), 1.0) else { panic!("no ground") };
        for (name, a) in attrs {
            echoes.set_attr(name, a).unwrap();
        }
        let Outcome::Many(charts) = gap_profile(1, &echoes, &shots, 1.0, 0.5).map_err(|e| panic!("{e}")).unwrap() else { panic!("no gap profile") };
        for c in &charts {
            let Outcome::Chart { chart, .. } = c else { panic!() };
            println!("{}", chart.summary.join("\n"));
        }
        let Outcome::Voxels { grid, note, .. } = voxels(1, "scan", &shots, None, 1.0, 50.0).map_err(|e| panic!("{e}")).unwrap() else { panic!("no voxels") };
        println!("{note}");
        assert!(grid.shape.iter().all(|n| *n <= 101));
    }

    #[test]
    fn points_alone_have_no_misses() {
        let Ok(Outcome::Layer { cloud, .. }) = ops::synthetic_plot() else { unreachable!() };
        let Ok(Outcome::Pulses { shots, note, .. }) = from_scan("plot", &cloud, [15.0, 15.0, 2.0]) else { panic!() };
        assert_eq!(shots.n_echoes(), cloud.len());
        assert!(shots.echo_count.iter().all(|c| *c > 0) && note.contains("not known"));
        assert!(gap_profile(1, &cloud, &shots, 1.0, 0.5).is_err(), "heights are needed");
        assert!(simulate_scan("plot", &cloud, [0.0; 3], 0.0).is_err());
    }
}
