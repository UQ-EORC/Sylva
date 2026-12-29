// Sylva: LiDAR processing for forest ecology and remote sensing research.
// Copyright (C) 2026 Tim Devereux, The University of Queensland.
// Free software under the GNU General Public License v3.0 or later;
// see the LICENSE file. There is no warranty, to the extent permitted by law.
//! Coregistration of the scan positions of a survey, as the interface runs it.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use sylva_rs::coreg::icp::{transform_points, Mat4};
use sylva_rs::coreg::pipeline::{CoregConfig, ScanInput};
use sylva_rs::coreg::reflectors::read_tiepoint_list;
use sylva_rs::coreg::simulate;
use sylva_rs::coreg::survey::{self, ScanSpec, ScanSummary, SurveyOptions, SurveyResult};
use sylva_rs::coreg::transforms::{invert, yaw_transform};
use sylva_rs::{Attr, Point, PointCloud};

/// The scans of a survey and what is known about them beforehand.
#[derive(Debug, Clone)]
pub struct Source {
    /// What the scans are, for the interface: a project name or a count of files.
    pub label: String,
    pub names: Vec<String>,
    pub specs: Vec<ScanSpec>,
    /// What was chosen: the project folder, or the scan files. Empty for a simulated survey.
    pub inputs: Vec<PathBuf>,
    pub options: SurveyOptions,
    /// Scanner poses of the project (SOP), offered as priors; empty when there are none.
    priors: Vec<Option<Mat4>>,
    /// The clouds of the scans that are in memory with their attributes; empty where there are none.
    pub clouds: Vec<Option<Arc<PointCloud>>>,
    /// The scans are layers of the window: what was taken from their
    /// coordinates by their `levelling`, to work near zero.
    pub layers: Option<Point>,
}

impl Source {
    pub fn len(&self) -> usize {
        self.specs.len()
    }

    /// The project carries poses that could start the registration.
    pub fn has_priors(&self) -> bool {
        self.priors.iter().any(Option::is_some)
    }

    /// The scanner pose the project gives a scan (`world_from_levelled`).
    pub fn prior(&self, k: usize) -> Option<Mat4> {
        self.priors.get(k).copied().flatten()
    }
}

fn err(e: sylva_rs::Error) -> String {
    e.to_string()
}

fn mat4(rows: &[f64; 16]) -> Mat4 {
    Mat4::from_row_slice(rows)
}

/// The scans of a RiSCAN PRO project or a scanner `.PROJ` folder, with the
/// levelling, targets and rough positions it records for them.
pub fn from_project(dir: &Path) -> Result<Source, String> {
    let project = sylva_rs::riscan::read_project(dir).map_err(err)?;
    let positions: Vec<_> = project.with_scans(false).into_iter().map(|k| &project.positions[k]).collect();
    if positions.is_empty() {
        return Err(format!("no scans found in {}", dir.display()));
    }
    let mut specs = Vec::new();
    let mut priors = Vec::new();
    for p in &positions {
        let sop = p.sop.as_ref().map(mat4);
        // Level with the recorded attitude where there is one, else with the rotation of the SOP.
        let levelling = match (&p.attitude, &sop) {
            (Some(a), _) => {
                let mut m = Mat4::identity();
                for r in 0..3 {
                    for c in 0..3 {
                        m[(r, c)] = a[3 * r + c];
                    }
                }
                Some(m)
            }
            (None, Some(sop)) => {
                let mut m = Mat4::identity();
                m.fixed_view_mut::<3, 3>(0, 0).copy_from(&sop.fixed_view::<3, 3>(0, 0));
                Some(m)
            }
            (None, None) => None,
        };
        // A target list that cannot be read costs the targets, not the scan.
        let reflectors = p.tiepoints.as_ref().and_then(|t| read_tiepoint_list(t).ok()).unwrap_or_default();
        // world_from_levelled = SOP x scanner_from_levelled
        priors.push(sop.map(|sop| sop * levelling.as_ref().map_or_else(Mat4::identity, invert)));
        specs.push(ScanSpec { input: ScanInput::Path(p.rxp().expect("positions with scans").to_path_buf()), reflectors, levelling });
    }
    let gnss = sylva_rs::riscan::gnss_to_local(&positions.iter().map(|p| p.gnss).collect::<Vec<_>>());
    let approximate_positions = gnss.iter().flatten().any(|v| v.is_finite()).then(|| gnss.iter().map(|g| g.to_vec()).collect());
    Ok(Source {
        label: if project.name.is_empty() { crate::ops::file_name(dir) } else { project.name.clone() },
        names: positions.iter().map(|p| p.name.clone()).collect(),
        specs,
        inputs: vec![dir.to_path_buf()],
        options: SurveyOptions { approximate_positions, ..Default::default() },
        priors,
        clouds: Vec::new(),
        layers: None,
    })
}

/// Scans given as files, each in its scanner's own frame and taken as level.
pub fn from_files(paths: &[PathBuf]) -> Source {
    Source {
        label: format!("{} scan files", paths.len()),
        names: paths.iter().map(|p| p.file_stem().map_or_else(|| p.display().to_string(), |s| s.to_string_lossy().into_owned())).collect(),
        specs: paths.iter().map(|p| ScanSpec { input: ScanInput::Path(p.clone()), reflectors: Vec::new(), levelling: None }).collect(),
        inputs: paths.to_vec(),
        options: SurveyOptions::default(),
        priors: Vec::new(),
        clouds: Vec::new(),
        layers: None,
    }
}

/// A simulated survey: `n_scans` scans of a synthetic plot, each in its own
/// scanner frame with an unknown heading, for trying the tool without data.
pub fn synthetic(n_scans: usize, seed: u64) -> Source {
    simulated(n_scans, seed).0
}

/// Where the scans of [`synthetic`] stand (`world_from_scan`).
pub fn synthetic_poses(n_scans: usize, seed: u64) -> Vec<Mat4> {
    simulated(n_scans, seed).1
}

fn simulated(n_scans: usize, seed: u64) -> (Source, Vec<Mat4>) {
    let mut poses = Vec::new();
    let mut rng = sylva_rs::util::nprandom::Generator::new(seed.wrapping_add(11));
    let mut uniform = |lo: f64, hi: f64| rng.uniform(lo, hi);
    let size = 40.0;
    let coeffs = [0.0, 0.04, -0.02, 0.5, 0.4, 0.3, 1.1];
    let mut trees: Vec<simulate::Tree> = Vec::new();
    let mut tries = 0;
    while trees.len() < 45 && tries < 20_000 {
        tries += 1;
        let (x, y) = (uniform(-0.5 * size, 0.5 * size), uniform(-0.5 * size, 0.5 * size));
        if trees.iter().any(|t| (t.x - x).hypot(t.y - y) < 1.8) {
            continue;
        }
        let dbh = (0.28 * (uniform(-0.8, 0.8)).exp()).clamp(0.08, 0.9);
        let height = (8.0 + 45.0 * dbh).min(35.0);
        trees.push(simulate::Tree { x, y, base_z: simulate::terrain(&coeffs, x, y), dbh, height, lean: [0.0, 0.0, 1.0], taper: 0.4 * dbh / height, crown_base: 0.5 * height });
    }
    let params = simulate::ScanParams::default();
    let start = uniform(0.0, 1.0);
    let mut names = Vec::new();
    let mut specs = Vec::new();
    for k in 0..n_scans {
        let a = start + k as f64 / n_scans as f64 * std::f64::consts::TAU;
        // One scan near the middle ties the others together.
        let xy = if k == 0 && n_scans > 3 { [uniform(-1.0, 1.0), uniform(-1.0, 1.0)] } else { [12.0 * a.cos() + uniform(-1.5, 1.5), 12.0 * a.sin() + uniform(-1.5, 1.5)] };
        let scan = simulate::scan_plot(&trees, size, &coeffs, xy, seed * 100 + k as u64, &params);
        let world_from_scan = yaw_transform(uniform(-std::f64::consts::PI, std::f64::consts::PI), scan.scanner[0], scan.scanner[1], scan.scanner[2]);
        names.push(format!("ScanPos{:03}", k + 1));
        poses.push(world_from_scan);
        specs.push(ScanSpec { input: ScanInput::Points(transform_points(&invert(&world_from_scan), &scan.xyz)), reflectors: Vec::new(), levelling: None });
    }
    (Source { label: format!("synthetic survey of {n_scans} scans"), names, specs, inputs: Vec::new(), options: SurveyOptions::default(), priors: Vec::new(), clouds: Vec::new(), layers: None }, poses)
}

/// The simulated survey with targets set out in it: spheres on poles and
/// reflectors, seen from every scan, and a reflectance for every point. The
/// targets are not listed, but left to be found.
pub fn synthetic_with_targets(n_scans: usize, seed: u64) -> Source {
    /// Radius of the spheres and half the width of the reflectors (m).
    const SPHERE: f64 = 0.0725;
    const PATCH: f64 = 0.05;
    let mut source = synthetic(n_scans, seed);
    let mut rng = sylva_rs::util::nprandom::Generator::new(seed.wrapping_add(77));
    let truth = synthetic_poses(n_scans, seed);
    let ring = |k: usize, of: usize, r: f64, z: f64| {
        let a = (k as f64 + 0.37 * ((k * k) % 3) as f64) / of as f64 * std::f64::consts::TAU;
        [r * a.cos(), r * a.sin(), z]
    };
    let spheres: Vec<Point> = (0..6).map(|k| ring(k, 6, 5.0 + 0.6 * k as f64, 1.9 + 0.13 * k as f64)).collect();
    let patches: Vec<Point> = (0..6).map(|k| ring(k, 6, 8.5 - 0.5 * k as f64, 2.3 + 0.11 * k as f64)).map(|p| [-p[0], p[1], p[2]]).collect();
    for (spec, pose) in source.specs.iter_mut().zip(&truth) {
        let ScanInput::Points(points) = &mut spec.input else { continue };
        let into = invert(pose);
        let mut strength: Vec<f32> = points.iter().map(|_| rng.uniform(-16.0, -4.0) as f32).collect();
        for c in &spheres {
            let c = transform_points(&into, &[*c])[0];
            let far = c.iter().map(|v| v * v).sum::<f64>().sqrt();
            for _ in 0..(14_000.0 / far) as usize {
                let u = [rng.uniform(-1.0, 1.0), rng.uniform(-1.0, 1.0), rng.uniform(-1.0, 1.0)];
                let n = u.iter().map(|v| v * v).sum::<f64>().sqrt();
                if !(0.1..=1.0).contains(&n) {
                    continue;
                }
                let u = u.map(|v| v / n);
                // The side that faces the scanner, with some noise along the beam.
                if u.iter().zip(&c).map(|(a, b)| a * b).sum::<f64>() < 0.0 {
                    let along = rng.uniform(-0.003, 0.003) / far;
                    points.push([0, 1, 2].map(|k| c[k] * (1.0 + along) + SPHERE * u[k]));
                    strength.push(rng.uniform(-3.0, 1.0) as f32);
                }
            }
        }
        for c in &patches {
            let c = transform_points(&into, &[*c])[0];
            for _ in 0..60 {
                points.push([c[0] + rng.uniform(-PATCH, PATCH), c[1] + rng.uniform(-PATCH, PATCH), c[2] + rng.uniform(-PATCH, PATCH)]);
                strength.push(rng.uniform(12.0, 20.0) as f32);
            }
        }
        let mut cloud = PointCloud::new(points.clone());
        cloud.set_attr("reflectance", Attr::F32(strength)).expect("one value a point");
        source.clouds.push(Some(Arc::new(cloud)));
    }
    source.label.push_str(" with targets");
    source
}

/// Layers of the window as the scans of a survey, each standing where its
/// coordinates put it. The first is the one the others are aligned to.
pub fn from_layers(layers: Vec<(String, Arc<PointCloud>)>) -> Source {
    let centre = layers.first().and_then(|(_, c)| c.bounds()).map_or([0.0; 3], |(lo, hi)| [0, 1, 2].map(|k| (0.5 * (lo[k] + hi[k])).round()));
    let back = crate::align::shift(centre.map(|v| -v));
    Source {
        label: format!("{} layers", layers.len()),
        names: layers.iter().map(|(name, _)| name.clone()).collect(),
        specs: layers.iter().map(|_| ScanSpec { input: ScanInput::Points(Vec::new()), reflectors: Vec::new(), levelling: Some(back) }).collect(),
        inputs: Vec::new(),
        options: SurveyOptions::default(),
        priors: Vec::new(),
        clouds: layers.into_iter().map(|(_, c)| Some(c)).collect(),
        layers: Some(centre),
    }
}

/// The settings of a coregistration.
#[derive(Debug, Clone)]
pub struct Settings {
    /// The library's settings of the coregistration. Of these,
    /// `use_reflectors` uses reflective targets where two scans share enough
    /// of them, `refine_multiview` refines all scans jointly after the pose
    /// graph, `max_pair_distance` is the farthest apart (m) two scan
    /// positions may be for the pair to be tried, and `workers` the threads
    /// preparing scans (0 chooses from the cores and free memory).
    pub config: CoregConfig,
    /// Start from the project's own scanner poses.
    pub use_priors: bool,
    /// Spacing (m) the merged cloud is thinned to; 0 keeps every point.
    pub merged_voxel: f64,
    /// Keep scans as they were prepared, for the next time they are opened,
    pub keep_prepared: bool,
    /// in at most this many GB.
    pub kept_gb: f64,
}

impl Default for Settings {
    fn default() -> Self {
        Settings { config: CoregConfig { workers: 0, ..Default::default() }, use_priors: false, merged_voxel: 0.05, keep_prepared: true, kept_gb: 40.0 }
    }
}

/// One accepted or rejected pair, for the view and the table.
#[derive(Debug, Clone)]
pub struct Link {
    pub i: usize,
    pub j: usize,
    pub accepted: bool,
    pub fitness: f64,
    pub rmse: f64,
    pub reason: String,
}

/// A finished coregistration.
#[derive(Debug, Clone)]
pub struct Survey {
    pub label: String,
    pub scans: Vec<ScanSummary>,
    pub result: SurveyResult,
    /// The plain-text report of the run.
    pub report: String,
    /// The text of `transforms.json`.
    pub json: String,
    /// Where each scanner stood in the common frame; None for a scan that was not registered.
    pub scanners: Vec<Option<Point>>,
    pub links: Vec<Link>,
}

impl Survey {
    pub fn n_registered(&self) -> usize {
        self.result.registered.iter().filter(|r| **r).count()
    }
}

/// Coregister the scans and merge the registered ones into one cloud with a `scan_id` attribute.
pub fn run(source: &Source, settings: &Settings, log: &(dyn Fn(&str) + Sync)) -> Result<(Survey, PointCloud), String> {
    if source.len() < 2 {
        return Err("coregistration needs at least two scans".into());
    }
    let cfg = settings.config.clone();
    let mut options = source.options.clone();
    if settings.use_priors && source.has_priors() {
        options.priors = Some(source.priors.clone());
    }
    let (features, result) = survey::coregister(&source.specs, &cfg, Some(&source.names), &options, log).map_err(err)?;
    let scans: Vec<ScanSummary> = features.iter().map(ScanSummary::from).collect();
    let scanners = features.iter().enumerate().map(|(k, f)| (result.registered[k] && f.usable()).then(|| f.location(&result.poses[k]))).collect();
    let survey = describe(source.label.clone(), scans, result, scanners)?;
    if survey.n_registered() == 0 {
        return Err(format!("no scan could be registered\n{}", survey.report));
    }
    let inputs: Vec<ScanInput> = source.specs.iter().map(|s| s.input.clone()).collect();
    let merged = merge(&survey, &inputs, settings, log)?;
    Ok((survey, merged))
}

/// A coregistration with its report, its file of transforms and its links.
pub fn describe(label: String, scans: Vec<ScanSummary>, result: SurveyResult, scanners: Vec<Option<Point>>) -> Result<Survey, String> {
    let report = survey::report(&scans, &result.pairs, &result.poses, result.reference as i64, result.optimisation.as_ref(), &result.registered, result.seconds, &result.edge_to_pair).map_err(err)?;
    let json = survey::survey_json(&scans, &result.pairs, &result.poses, result.reference as i64, &result.registered, result.seconds).map_err(err)?;
    let links = result
        .pairs
        .iter()
        .filter(|p| p.i >= 0 && p.j >= 0 && (p.i as usize) < scans.len() && (p.j as usize) < scans.len())
        .map(|p| Link { i: p.i as usize, j: p.j as usize, accepted: p.success, fitness: p.fitness(), rmse: p.rmse(), reason: p.reason.clone() })
        .collect();
    Ok(Survey { label, scans, result, report, json, scanners, links })
}

/// Merge the registered scans into one cloud with a `scan_id` attribute.
pub fn merge(survey: &Survey, inputs: &[ScanInput], settings: &Settings, log: &(dyn Fn(&str) + Sync)) -> Result<PointCloud, String> {
    log("Merging the registered scans ...");
    let levellings: Vec<Mat4> = survey.scans.iter().map(|s| s.levelling).collect();
    let voxel = (settings.merged_voxel > 0.0).then_some(settings.merged_voxel);
    survey::merge_clouds(inputs, &survey.result.poses, &levellings, &survey.result.registered, true, voxel, &settings.config).map_err(|e| e.describe())
}

/// Write `transforms.json`, `report.txt` and one `<scan>.dat` matrix per
/// registered scan into `dir`, as the `sylva coreg` command does.
pub fn save(survey: &Survey, dir: &Path) -> Result<String, String> {
    survey::save_survey(&dir.join("transforms.json"), &survey.json).map_err(err)?;
    let io = |e: std::io::Error| format!("{}: {e}", dir.display());
    std::fs::write(dir.join("report.txt"), format!("{}\n", survey.report)).map_err(io)?;
    let mut written = 0;
    for (k, scan) in survey.scans.iter().enumerate() {
        if !survey.result.registered[k] {
            continue;
        }
        let t = survey::transform_for(&survey.result.poses[k], &scan.levelling);
        let text: String = (0..4).map(|r| (0..4).map(|c| format!("{:.12}", t[(r, c)])).collect::<Vec<_>>().join(" ") + "\n").collect();
        std::fs::write(dir.join(format!("{}.dat", scan.name)), text).map_err(io)?;
        written += 1;
    }
    Ok(format!("Wrote transforms.json, report.txt and {written} scan matrices to {}", dir.display()))
}

fn escape(text: &str) -> String {
    text.replace('&', "&amp;").replace('<', "&lt;").replace('>', "&gt;").replace('"', "&quot;")
}

/// A self-contained HTML report of a coregistration: a map of the survey
/// with its pairs, the scans, the pairs from worst to best, and the text
/// report. It needs no other file and no network to read.
pub fn html_report(survey: &Survey) -> String {
    let placed: Vec<(usize, Point)> = survey.scanners.iter().enumerate().filter_map(|(k, p)| p.map(|p| (k, p))).collect();
    let (mut lo, mut hi) = ([f64::INFINITY; 2], [f64::NEG_INFINITY; 2]);
    for (_, p) in &placed {
        for k in 0..2 {
            lo[k] = lo[k].min(p[k]);
            hi[k] = hi[k].max(p[k]);
        }
    }
    let span = (hi[0] - lo[0]).max(hi[1] - lo[1]).max(1.0);
    let (size, margin) = (640.0, 50.0);
    let scale = (size - 2.0 * margin) / span;
    // North up: y grows down the page.
    let at = |p: &Point| (margin + (p[0] - lo[0] + 0.5 * (span - (hi[0] - lo[0]))) * scale, size - margin - (p[1] - lo[1] + 0.5 * (span - (hi[1] - lo[1]))) * scale);
    let mut map = format!("<svg viewBox=\"0 0 {size} {size}\" role=\"img\" aria-label=\"Map of the scan positions and the pairs between them\">\n");
    for l in &survey.links {
        if let (Some(a), Some(b)) = (survey.scanners.get(l.i).copied().flatten(), survey.scanners.get(l.j).copied().flatten()) {
            let ((x1, y1), (x2, y2)) = (at(&a), at(&b));
            map.push_str(&format!("<line x1=\"{x1:.1}\" y1=\"{y1:.1}\" x2=\"{x2:.1}\" y2=\"{y2:.1}\" class=\"{}\"/>\n", if l.accepted { "ok" } else { "bad" }));
        }
    }
    for (k, p) in &placed {
        let (x, y) = at(p);
        let reference = *k == survey.result.reference;
        map.push_str(&format!("<circle cx=\"{x:.1}\" cy=\"{y:.1}\" r=\"{}\" class=\"{}\"/><text x=\"{:.1}\" y=\"{:.1}\">{}</text>\n", if reference { 7 } else { 5 }, if reference { "ref" } else { "scan" }, x + 9.0, y - 7.0, escape(&survey.scans[*k].name)));
    }
    let bar = 10f64.powf((span / 4.0).log10().floor());
    map.push_str(&format!("<line x1=\"{margin}\" y1=\"{0}\" x2=\"{1:.1}\" y2=\"{0}\" class=\"bar\"/><text x=\"{margin}\" y=\"{2}\">{bar} m</text>\n</svg>", size - 18.0, margin + bar * scale, size - 24.0));

    let mut scans = String::new();
    for (k, s) in survey.scans.iter().enumerate() {
        let (class, status) = if !s.error.is_empty() { ("bad", format!("set aside: {}", escape(&s.error))) } else if survey.result.registered[k] { ("ok", "registered".to_string()) } else { ("warn", "not registered".to_string()) };
        let position = survey.scanners[k].map_or("&ndash;".to_string(), |p| format!("{:.2}, {:.2}, {:.2}", p[0], p[1], p[2]));
        scans.push_str(&format!("<tr><td>{}</td><td class=\"n\">{}</td><td class=\"n\">{}</td><td class=\"n\">{position}</td><td class=\"{class}\">{status}</td></tr>\n", escape(&s.name), s.n_points, s.n_stems));
    }
    let mut links: Vec<&Link> = survey.links.iter().collect();
    // Rejected pairs first, then the accepted ones from the largest residual down.
    links.sort_by(|a, b| a.accepted.cmp(&b.accepted).then(b.rmse.total_cmp(&a.rmse)));
    let mut pairs = String::new();
    let number = |v: f64, d: usize| if v.is_finite() { format!("{v:.d$}") } else { "&ndash;".to_string() };
    for l in links {
        pairs.push_str(&format!(
            "<tr><td>{}</td><td>{}</td><td class=\"{}\">{}</td><td class=\"n\">{}</td><td class=\"n\">{}</td><td>{}</td></tr>\n",
            escape(&survey.scans[l.i].name),
            escape(&survey.scans[l.j].name),
            if l.accepted { "ok" } else { "bad" },
            if l.accepted { "accepted" } else { "rejected" },
            number(l.fitness, 3),
            number(l.rmse * 1000.0, 1),
            escape(&l.reason)
        ));
    }
    let accepted = survey.links.iter().filter(|l| l.accepted).count();
    format!(
        r#"<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Coregistration report: {title}</title>
<style>
body {{ font: 15px/1.5 system-ui, sans-serif; margin: 2rem auto; max-width: 62rem; padding: 0 1rem; color: #1c1f24; background: #fff; }}
h1 {{ font-size: 1.5rem; }} h2 {{ font-size: 1.15rem; margin-top: 2rem; }}
table {{ border-collapse: collapse; width: 100%; }} th, td {{ text-align: left; padding: .25rem .6rem; border-bottom: 1px solid #dde1e6; }}
td.n, th.n {{ text-align: right; font-variant-numeric: tabular-nums; }}
.ok {{ color: #1a7f37; }} .bad {{ color: #c62828; }} .warn {{ color: #b26a00; }}
.wide {{ overflow-x: auto; }} pre {{ background: #f4f6f8; padding: 1rem; overflow-x: auto; font-size: 12px; }}
svg {{ max-width: 40rem; width: 100%; height: auto; background: #f4f6f8; }}
svg line.ok {{ stroke: #2e9a4d; stroke-width: 2; }} svg line.bad {{ stroke: #c62828; stroke-width: 1.5; stroke-dasharray: 5 4; }} svg line.bar {{ stroke: #1c1f24; stroke-width: 2; }}
svg circle.scan {{ fill: #1c1f24; }} svg circle.ref {{ fill: #1565c0; }} svg text {{ font: 12px system-ui, sans-serif; fill: #1c1f24; }}
</style></head><body>
<h1>Coregistration report: {title}</h1>
<p><strong>{registered} of {n} scans registered</strong>; {accepted} of {n_pairs} pairs accepted; {seconds:.0} s. Reference scan: {reference}.</p>
<h2>Survey</h2>
<p>Scan positions in the common frame, north up. Solid lines join accepted pairs, dashed lines rejected ones; the reference scan is blue.</p>
{map}
<h2>Scans</h2>
<div class="wide"><table><tr><th>Scan</th><th class="n">Points</th><th class="n">Stems</th><th class="n">Position (m)</th><th>Status</th></tr>
{scans}</table></div>
<h2>Pairs</h2>
<p>Rejected pairs first, then accepted pairs from the largest residual down.</p>
<div class="wide"><table><tr><th>Source</th><th>Target</th><th>Result</th><th class="n">Fitness</th><th class="n">RMSE (mm)</th><th>Note</th></tr>
{pairs}</table></div>
<h2>Text report</h2>
<pre>{report}</pre>
</body></html>
"#,
        title = escape(&survey.label),
        registered = survey.n_registered(),
        n = survey.scans.len(),
        n_pairs = survey.links.len(),
        seconds = survey.result.seconds,
        reference = survey.scans.get(survey.result.reference).map_or("?".to_string(), |s| escape(&s.name)),
        report = escape(&survey.report),
    )
}

/// Write the HTML report of a coregistration.
pub fn save_html(survey: &Survey, path: &Path) -> Result<String, String> {
    std::fs::write(path, html_report(survey)).map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(format!("Wrote the coregistration report to {}", path.display()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_synthetic_survey_is_registered_and_saved() {
        let source = synthetic(4, 3);
        assert_eq!((source.len(), source.names.len()), (4, 4));
        assert!(!source.has_priors());
        let lines = std::sync::Mutex::new(Vec::new());
        let (survey, merged) = run(&source, &Settings::default(), &|s| lines.lock().unwrap().push(s.to_string())).unwrap();
        assert!(survey.n_registered() >= 3, "{}", survey.report);
        assert!(!lines.lock().unwrap().is_empty());
        assert!(survey.links.iter().any(|l| l.accepted));
        assert_eq!(survey.scanners.iter().filter(|s| s.is_some()).count(), survey.n_registered());
        let ids = merged.attr_f64("scan_id").expect("the merged cloud names its scans");
        assert!(ids.iter().any(|v| *v != ids[0]), "more than one scan is in the merged cloud");

        // In the view a pair is taken along its line, and a scan position where the lines meet.
        {
            use crate::layer::Product;
            use crate::viewer::{Target, Viewer};
            let mut v = Viewer::new(None);
            let (id, _) = v.apply(crate::ops::Outcome::Survey { survey: Box::new(survey.clone()), merged: merged.clone(), note: String::new() });
            let id = id.unwrap();
            v.layer_mut(id).unwrap().set_shown(Product::Points, false);
            v.fit();
            v.camera.pitch = 1.2;
            let size = [800.0, 600.0];
            let (k, link) = survey.links.iter().enumerate().find(|(_, l)| survey.scanners[l.i].is_some() && survey.scanners[l.j].is_some()).expect("a pair between placed scans");
            let (a, b) = (survey.scanners[link.i].unwrap(), survey.scanners[link.j].unwrap());
            let at = |p: [f64; 3]| v.camera.to_screen(v.local(p), size).unwrap().0;
            let third = [a[0] + (b[0] - a[0]) / 3.0, a[1] + (b[1] - a[1]) / 3.0, a[2] + (b[2] - a[2]) / 3.0];
            assert_eq!(v.pick_any(at(third), size, 8.0), Some(Target::Link { layer: id, link: k }));
            assert_eq!(v.pick_any(at(a), size, 8.0), Some(Target::Product { layer: id, product: Product::Survey }));
            let on_line = at(third);
            v.layer_mut(id).unwrap().set_shown(Product::Survey, false);
            assert_eq!(v.pick_any(on_line, size, 8.0), None, "what is hidden is not taken");
        }

        let dir = std::env::temp_dir().join(format!("sylva_gui_survey_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let note = save(&survey, &dir).unwrap();
        assert!(note.contains("transforms.json"));
        let transforms = survey::load_transforms(&dir.join("transforms.json")).unwrap();
        assert_eq!(transforms.len(), survey.n_registered());
        assert!(dir.join(format!("{}.dat", survey.scans[survey.result.reference].name)).exists());
        save_html(&survey, &dir.join("report.html")).unwrap();
        let html = std::fs::read_to_string(dir.join("report.html")).unwrap();
        assert!(html.starts_with("<!DOCTYPE html>") && html.contains("<svg") && html.contains("ScanPos001"));
        assert_eq!(html.matches("<circle").count(), survey.n_registered());
        assert!(!html.contains("http"), "the report refers to nothing outside itself");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn one_scan_is_not_a_survey() {
        let mut source = synthetic(2, 1);
        source.specs.truncate(1);
        assert!(run(&source, &Settings::default(), &|_| {}).is_err());
        assert!(from_project(Path::new("/no/such/project")).is_err());
        assert_eq!(from_files(&[PathBuf::from("/a/ScanPos001.laz"), PathBuf::from("b.rxp")]).names, ["ScanPos001", "b"]);
    }
}
