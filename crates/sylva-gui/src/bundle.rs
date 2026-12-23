// Sylva: LiDAR processing for forest ecology and remote sensing research.
// Copyright (C) 2026 Tim Devereux, The University of Queensland.
// Free software under the GNU General Public License v3.0 or later;
// see the LICENSE file. There is no warranty, to the extent permitted by law.
//! A debug bundle: everything about a session that is needed to see what
//! happened in it and to repeat it. The steps that ran with the settings they
//! ran under, the messages, where every layer came from and what it holds,
//! the products made, and, if wanted, the points themselves.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use serde_json::{json, Value};
use sylva_rs::trees::Tree;
use sylva_rs::{PointCloud, Raster};

use crate::analysis::{Chart, QsmSet};
use crate::layer::Layer;
use crate::ops::{OpResult, Outcome};

/// One step that ran: what it was, when, how long it took and what came of it.
#[derive(Debug, Clone, PartialEq)]
pub struct Step {
    pub name: String,
    /// When it finished (seconds since 1970).
    pub unix_time: u64,
    pub seconds: f64,
    pub ok: bool,
    pub cancelled: bool,
    /// Its message, or its error.
    pub message: String,
    /// The settings of the tools when it finished, where they differ from
    /// those the step before finished under; the first step carries them all.
    pub settings: Option<Value>,
    /// The `sylva` command that does what the step did, for the tools that have one.
    pub command: Option<String>,
}

impl Step {
    fn json(&self) -> Value {
        let mut v = json!({ "step": self.name, "finished_unix": self.unix_time, "seconds": self.seconds, "outcome": if self.cancelled { "cancelled" } else if self.ok { "done" } else { "failed" }, "message": self.message });
        if let Some(s) = &self.settings {
            v["settings"] = s.clone();
        }
        if let Some(c) = &self.command {
            v["command"] = json!(c);
        }
        v
    }
}

/// What a layer held when the bundle was asked for.
pub struct LayerSnapshot {
    pub name: String,
    pub path: Option<PathBuf>,
    pub unsaved: bool,
    pub cloud: Arc<PointCloud>,
    pub trees: Vec<Tree>,
    pub crowns: std::collections::BTreeMap<i64, [f64; 4]>,
    pub dtm: Option<Raster>,
    pub qsm: Option<Box<QsmSet>>,
    pub leaves: Option<Arc<sylva_rs::leaves::LeafMesh>>,
    pub charts: Vec<Chart>,
    pub pictures: Vec<crate::pulses::Picture>,
    pub survey: Option<Box<crate::survey::Survey>>,
    pub epochs: Option<Box<crate::epochs::EpochChange>>,
    pub shots: Option<Arc<sylva_rs::Shots>>,
    pub voxels: Option<Arc<sylva_rs::voxel::RayVoxels>>,
}

impl LayerSnapshot {
    pub fn of(l: &Layer) -> LayerSnapshot {
        LayerSnapshot {
            name: l.name.clone(),
            path: l.path.clone(),
            unsaved: l.holds_unsaved(),
            cloud: l.cloud.clone(),
            trees: l.trees.clone(),
            crowns: l.crowns.clone(),
            dtm: l.dtm.clone(),
            qsm: l.qsm.clone(),
            leaves: l.leaves.clone(),
            charts: l.charts.clone(),
            pictures: l.pictures.clone(),
            survey: l.survey.clone(),
            epochs: l.epochs.clone(),
            shots: l.shots.clone(),
            voxels: l.voxels.clone(),
        }
    }
}

/// A session, as the bundle writes it.
pub struct Bundle {
    pub layers: Vec<LayerSnapshot>,
    pub history: Vec<Step>,
    /// The messages of the session, errors marked.
    pub messages: Vec<(bool, String)>,
    /// The settings of the tools as they stand ([`crate::store`]).
    pub settings: Value,
    /// Write the points of every layer too, and its pulses: the inputs
    /// themselves, which may be large.
    pub points: bool,
}

/// A name that is safe as a folder or file name.
fn safe(name: &str) -> String {
    let s: String = name.chars().map(|c| if c.is_ascii_alphanumeric() || c == '-' || c == '_' || c == '.' { c } else { '_' }).collect();
    let s = s.trim_matches('_').to_string();
    if s.is_empty() {
        "unnamed".into()
    } else {
        s
    }
}

fn unix(time: std::time::SystemTime) -> Option<u64> {
    time.duration_since(std::time::UNIX_EPOCH).ok().map(|d| d.as_secs())
}

/// Seconds since 1970, now.
pub fn now() -> u64 {
    unix(std::time::SystemTime::now()).unwrap_or(0)
}

/// What is known of a layer's source file: where it is, and its size and
/// date, by which a later reader can tell whether the file is still the same.
fn source(path: &Path) -> Value {
    match std::fs::metadata(path) {
        Ok(m) => json!({ "path": path.display().to_string(), "bytes": m.len(), "modified_unix": m.modified().ok().and_then(unix) }),
        Err(e) => json!({ "path": path.display().to_string(), "missing": e.to_string() }),
    }
}

fn attributes(cloud: &PointCloud) -> Value {
    Value::Array(
        cloud
            .attrs
            .iter()
            .map(|(name, a)| {
                let (mut lo, mut hi, mut missing) = (f64::INFINITY, f64::NEG_INFINITY, 0usize);
                for i in 0..a.len() {
                    let v = a.get_f64(i);
                    if v.is_finite() {
                        lo = lo.min(v);
                        hi = hi.max(v);
                    } else {
                        missing += 1;
                    }
                }
                let bound = |v: f64| if v.is_finite() { json!(v) } else { Value::Null };
                json!({ "name": name, "type": a.dtype(), "min": bound(lo), "max": bound(hi), "not_finite": missing })
            })
            .collect(),
    )
}

fn bounds(cloud: &PointCloud) -> Value {
    let (mut lo, mut hi) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
    for p in cloud.xyz.iter().filter(|p| p.iter().all(|v| v.is_finite())) {
        for k in 0..3 {
            lo[k] = lo[k].min(p[k]);
            hi[k] = hi[k].max(p[k]);
        }
    }
    if lo[0] > hi[0] {
        Value::Null
    } else {
        json!({ "min": lo, "max": hi })
    }
}

const README: &str = "Sylva debug bundle

Written by sylva-gui (File > Export debug bundle). It describes one session:

  environment.json   the program, the machine and the command line
  settings.json      the settings of every tool as they stood; File > Import
                     settings reads this file back
  history.json       every step that ran, in order: when it finished, how long
                     it took, what came of it, and the settings of the tools
                     where they had changed since the step before
  messages.txt       the messages of the session; errors begin with '!'
  layers.json        every layer: the file it came from (with its size and
                     date), its points, bounds and attributes, what it holds,
                     and the folder its products are in
  NN_<layer>/        the products of a layer: trees.csv, terrain.tif,
                     models.csv and cylinders/, leaves.obj, charts/, images/,
                     coregistration/, tree_change/, voxels.vox; with the
                     points included, points.laz and pulses.parquet
  problems.txt       what could not be written, if anything

To repeat the session: open the source files named in layers.json (or the
points.laz of each layer), import settings.json, and run the steps of
history.json in order.
";

/// Write the bundle into `dir`, which is made if it is not there. A product
/// that cannot be written is noted in `problems.txt` and the rest goes on.
pub fn export(b: &Bundle, dir: &Path) -> OpResult {
    std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    let mut problems: Vec<String> = Vec::new();
    let text = |path: PathBuf, content: String, problems: &mut Vec<String>| {
        if let Err(e) = std::fs::write(&path, content) {
            problems.push(format!("{}: {e}", path.display()));
        }
    };
    let pretty = |v: &Value| serde_json::to_string_pretty(v).unwrap_or_default() + "\n";

    text(dir.join("README.txt"), README.to_string(), &mut problems);
    let environment = json!({
        "program": "sylva-gui",
        "version": env!("CARGO_PKG_VERSION"),
        "os": std::env::consts::OS,
        "arch": std::env::consts::ARCH,
        "threads": std::thread::available_parallelism().map_or(0, |n| n.get()),
        "command_line": std::env::args().collect::<Vec<_>>(),
        "written_unix": now(),
        "points_included": b.points,
    });
    text(dir.join("environment.json"), pretty(&environment), &mut problems);
    text(dir.join("settings.json"), pretty(&b.settings), &mut problems);
    text(dir.join("history.json"), pretty(&Value::Array(b.history.iter().map(Step::json).collect())), &mut problems);
    text(dir.join("messages.txt"), b.messages.iter().map(|(error, m)| format!("{}{m}\n", if *error { "! " } else { "" })).collect(), &mut problems);

    let mut layers = Vec::new();
    for (k, l) in b.layers.iter().enumerate() {
        let folder = format!("{:02}_{}", k + 1, safe(&l.name));
        let at = dir.join(&folder);
        if let Err(e) = std::fs::create_dir_all(&at) {
            problems.push(format!("{}: {e}", at.display()));
            continue;
        }
        let mut holds: Vec<&str> = Vec::new();
        // A step of the tools, with what it wrote counted or its failure noted.
        let step = |what: &'static str, result: Result<(), String>, problems: &mut Vec<String>, holds: &mut Vec<&'static str>| match result {
            Ok(()) => holds.push(what),
            Err(e) => problems.push(format!("{folder}/{what}: {e}")),
        };
        let done = |r: OpResult| r.map(|_| ());
        if b.points {
            step("points.laz", sylva_rs::io::write(&l.cloud, at.join("points.laz")).map_err(|e| e.to_string()), &mut problems, &mut holds);
            if let Some(shots) = &l.shots {
                step("pulses.parquet", done(crate::pulses::save(shots, &at.join("pulses.parquet"))), &mut problems, &mut holds);
            }
        }
        if !l.trees.is_empty() {
            step("trees.csv", std::fs::write(at.join("trees.csv"), crate::ops::trees_csv(&l.trees, &l.crowns)).map_err(|e| e.to_string()), &mut problems, &mut holds);
        }
        if let Some(dtm) = &l.dtm {
            step("terrain.tif", done(crate::ops::export_dtm(dtm, &at.join("terrain.tif"))), &mut problems, &mut holds);
        }
        if let Some(set) = &l.qsm {
            step("models.csv", done(crate::analysis::export_qsm_table(set, &at.join("models.csv"))), &mut problems, &mut holds);
            step("cylinders", std::fs::create_dir_all(at.join("cylinders")).map_err(|e| e.to_string()).and_then(|()| done(crate::analysis::export_qsm_cylinders(set, &at.join("cylinders")))), &mut problems, &mut holds);
        }
        if let Some(mesh) = &l.leaves {
            step("leaves.obj", done(crate::analysis::export_leaves(mesh, &at.join("leaves.obj"))), &mut problems, &mut holds);
        }
        if !l.charts.is_empty() {
            let charts = at.join("charts");
            let written = std::fs::create_dir_all(&charts).map_err(|e| e.to_string()).and_then(|()| {
                for (i, c) in l.charts.iter().enumerate() {
                    let summary: String = c.summary.iter().map(|s| format!("# {s}\n")).collect();
                    std::fs::write(charts.join(format!("{:02}_{}.csv", i + 1, safe(&c.title))), format!("# {}\n{summary}{}", c.title, c.csv())).map_err(|e| e.to_string())?;
                }
                Ok(())
            });
            step("charts", written, &mut problems, &mut holds);
        }
        if !l.pictures.is_empty() {
            let images = at.join("images");
            let written = std::fs::create_dir_all(&images).map_err(|e| e.to_string()).and_then(|()| {
                for (i, p) in l.pictures.iter().enumerate() {
                    crate::ops::write_png(&images.join(format!("{:02}_{}.png", i + 1, safe(&p.title))), [p.size[0] as u32, p.size[1] as u32], &p.rgba)?;
                }
                Ok(())
            });
            step("images", written, &mut problems, &mut holds);
        }
        if let Some(survey) = &l.survey {
            let to = at.join("coregistration");
            let written = std::fs::create_dir_all(&to).map_err(|e| e.to_string()).and_then(|()| crate::survey::save(survey, &to).map(|_| ())).and_then(|()| crate::survey::save_html(survey, &to.join("report.html")).map(|_| ()));
            step("coregistration", written, &mut problems, &mut holds);
        }
        if let Some(change) = &l.epochs {
            let to = at.join("tree_change");
            step("tree_change", std::fs::create_dir_all(&to).map_err(|e| e.to_string()).and_then(|()| done(crate::epochs::export(change, &to))), &mut problems, &mut holds);
        }
        if let Some(grid) = &l.voxels {
            step("voxels.vox", done(crate::pulses::export_vox(grid, &at.join("voxels.vox"), Default::default())), &mut problems, &mut holds);
        }
        layers.push(json!({
            "name": l.name,
            "folder": folder,
            "source": l.path.as_deref().map(source),
            "holds_unsaved_results": l.unsaved,
            "points": l.cloud.len(),
            "bounds": bounds(&l.cloud),
            "attributes": attributes(&l.cloud),
            "trees": l.trees.len(),
            "pulses": l.shots.as_ref().map(|s| s.n_shots()),
            "written": holds,
        }));
    }
    text(dir.join("layers.json"), pretty(&Value::Array(layers)), &mut problems);
    if !problems.is_empty() {
        text(dir.join("problems.txt"), problems.join("\n") + "\n", &mut Vec::new());
    }
    let note = format!("Wrote a debug bundle of {} layers and {} steps to {}{}", b.layers.len(), b.history.len(), dir.display(), if problems.is_empty() { String::new() } else { format!("; {} things could not be written (problems.txt): {}", problems.len(), problems[0]) });
    Ok(Outcome::Note(note))
}
