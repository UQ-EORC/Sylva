// Sylva: LiDAR processing for forest ecology and remote sensing research.
// Copyright (C) 2026 Tim Devereux, The University of Queensland.
// Free software under the GNU General Public License v3.0 or later;
// see the LICENSE file. There is no warranty, to the extent permitted by law.
//! Change between two epochs of a plot, tree by tree: which trees survived,
//! died or were recruited, how much the survivors grew and how sure that
//! is, what it adds up to for the plot, and how the structure models changed.

use std::path::Path;

use sylva_rs::change::qsm::{self as qsm_change, Fate, PlotRow, PlotTotals, PlotTree};
use sylva_rs::change::summary::{plot_summary, Quantity, Single, SummaryParams, Survivor};
use sylva_rs::change::trees::{increment, match_trees, measure_trees, Change, IncrementParams, MatchParams, StatusA, StatusB, TreeMeasure, TreeRow};
use sylva_rs::leaves::model::qsm_from_rows;
use sylva_rs::trees::Tree;
use sylva_rs::PointCloud;

use crate::analysis::QsmSet;
use crate::ops::{OpResult, Outcome};

fn err(e: sylva_rs::Error) -> String {
    e.to_string()
}

/// One epoch of a plot, as a layer holds it.
pub struct Epoch<'a> {
    pub name: &'a str,
    pub cloud: &'a PointCloud,
    pub trees: &'a [Tree],
    pub qsm: Option<&'a QsmSet>,
}

/// The settings of the comparison of two epochs.
#[derive(Debug, Clone)]
pub struct Settings {
    /// How the trees of the two epochs are paired.
    pub matching: MatchParams,
    /// How the diameter and height of each tree are remeasured, and their increments tested.
    pub increments: IncrementParams,
    /// The plot summary: its area (m²), the years between the epochs and the uncertainty of its totals.
    pub summary: SummaryParams,
    /// How the structure models of a tree are compared.
    pub models: sylva_rs::change::qsm::CompareParams,
    /// Registration error between the epochs (1 sigma, m).
    pub registration_sigma: f64,
    /// Range noise of the scans (m): a floor on the residual of the circles the diameters are measured on.
    pub range_sigma: f64,
}

impl Default for Settings {
    fn default() -> Self {
        Settings { matching: MatchParams::default(), increments: IncrementParams::default(), summary: SummaryParams { area: 1000.0, years: 1.0, ..Default::default() }, models: Default::default(), registration_sigma: 0.005, range_sigma: 0.0 }
    }
}

/// One tree of either epoch.
#[derive(Debug, Clone, PartialEq)]
pub struct Row {
    /// "survivor", "dead", "recruit", "merged" or "split".
    pub status: &'static str,
    pub id_a: Option<i64>,
    pub id_b: Option<i64>,
    /// DBH in each epoch (m); NaN where the tree is not in it.
    pub dbh_a: f64,
    pub dbh_b: f64,
    pub height_a: f64,
    pub height_b: f64,
    /// Increments with their standard errors (m); NaN where not measured.
    pub d_dbh: f64,
    pub d_dbh_se: f64,
    pub d_height: f64,
    pub d_height_se: f64,
    /// "growth", "decrease", "none" or "unmeasured" for the DBH and the height.
    pub dbh_change: &'static str,
    pub height_change: &'static str,
}

/// The change between two epochs.
#[derive(Debug, Clone)]
pub struct EpochChange {
    pub other: String,
    pub rows: Vec<Row>,
    /// Plot-level quantities with their intervals.
    pub summary: Vec<Quantity>,
    /// Structure model change per tree, where both epochs have models.
    pub models: Vec<PlotRow>,
    pub model_totals: Option<PlotTotals>,
}

fn labels(cloud: &PointCloud, which: &str) -> Result<Vec<i64>, String> {
    let a = cloud.attr("tree_id").ok_or(format!("{which} has no 'tree_id' attribute: segment its trees first"))?;
    Ok((0..cloud.len()).map(|i| a.get_f64(i) as i64).map(|l| if l > 0 { l } else { -1 }).collect())
}

fn heights(cloud: &PointCloud, which: &str) -> Result<Vec<f64>, String> {
    cloud.attr_f64("height").ok_or(format!("{which} has no 'height' attribute: run Ground and heights on it first"))
}

fn change_name(c: Change) -> &'static str {
    c.name()
}

/// Compare two epochs of a plot. `a` is the earlier one. The epochs must be
/// registered to each other.
pub fn compare(layer: u64, a: &Epoch, b: &Epoch, s: &Settings) -> OpResult {
    if a.trees.is_empty() || b.trees.is_empty() {
        return Err("both epochs need stems: run Detect stems and Segment trees on each".into());
    }
    let row = |t: &Tree| TreeRow { x: t.x, y: t.y, dbh: t.dbh, height: t.height };
    let (rows_a, rows_b): (Vec<TreeRow>, Vec<TreeRow>) = (a.trees.iter().map(row).collect(), b.trees.iter().map(row).collect());
    let m = match_trees(&rows_a, &rows_b, &s.matching).map_err(err)?;

    let p = s.increments.clone();
    let measure = |e: &Epoch| -> Result<Vec<TreeMeasure>, String> {
        let trees: Vec<(i64, f64, f64)> = e.trees.iter().map(|t| (t.tree_id, t.x, t.y)).collect();
        measure_trees(&e.cloud.xyz, &heights(e.cloud, e.name)?, &labels(e.cloud, e.name)?, &trees, s.range_sigma, &p).map_err(err)
    };
    let (ma, mb) = (measure(a)?, measure(b)?);

    // The size of a tree for the plot summary: as remeasured on its slices,
    // else as the stem detection and the segmentation gave it, with no
    // standard error. None where even those are missing.
    let size = |t: &TreeMeasure, tree: &Tree| -> Option<Single> {
        let (dbh, dbh_se) = if t.dbh.is_finite() { (t.dbh, t.dbh_se) } else { (tree.dbh, f64::NAN) };
        let (height, height_se) = if t.height.is_finite() { (t.height, t.height_se) } else { (tree.height, f64::NAN) };
        (dbh.is_finite() && height.is_finite()).then_some(Single { dbh, dbh_se, height, height_se })
    };
    let mut ambiguous = 0usize;
    let mut rows = Vec::new();
    let mut survivors = Vec::new();
    for &(i, j) in &m.pairs {
        let inc = increment(&ma[i], &mb[j], s.registration_sigma, &p);
        match size(&ma[i], &a.trees[i]) {
            Some(z) => survivors.push(Survivor { dbh: z.dbh, dbh_se: z.dbh_se, height: z.height, height_se: z.height_se, d_dbh: inc.d_dbh, d_dbh_se: inc.d_dbh_se, d_height: inc.d_height, d_height_se: inc.d_height_se }),
            None => ambiguous += 1,
        }
        rows.push(Row {
            status: "survivor",
            id_a: Some(a.trees[i].tree_id),
            id_b: Some(b.trees[j].tree_id),
            dbh_a: ma[i].dbh,
            dbh_b: mb[j].dbh,
            height_a: ma[i].height,
            height_b: mb[j].height,
            d_dbh: inc.d_dbh,
            d_dbh_se: inc.d_dbh_se,
            d_height: inc.d_height,
            d_height_se: inc.d_height_se,
            dbh_change: change_name(inc.dbh_change),
            height_change: change_name(inc.height_change),
        });
    }
    let lone = |status, id_a: Option<i64>, id_b: Option<i64>, t: &TreeMeasure| {
        let nan = f64::NAN;
        let (da, ha, db, hb) = if id_a.is_some() { (t.dbh, t.height, nan, nan) } else { (nan, nan, t.dbh, t.height) };
        Row { status, id_a, id_b, dbh_a: da, dbh_b: db, height_a: ha, height_b: hb, d_dbh: nan, d_dbh_se: nan, d_height: nan, d_height_se: nan, dbh_change: "unmeasured", height_change: "unmeasured" }
    };
    let (mut dead, mut recruits) = (Vec::new(), Vec::new());
    for (i, status) in m.status_a.iter().enumerate() {
        match status {
            StatusA::Survivor => {}
            StatusA::Dead => {
                match size(&ma[i], &a.trees[i]) {
                    Some(z) => dead.push(z),
                    None => ambiguous += 1,
                }
                rows.push(lone("dead", Some(a.trees[i].tree_id), None, &ma[i]));
            }
            other => {
                ambiguous += 1;
                rows.push(lone(other.name(), Some(a.trees[i].tree_id), None, &ma[i]));
            }
        }
    }
    for (j, status) in m.status_b.iter().enumerate() {
        match status {
            StatusB::Survivor => {}
            StatusB::Recruit => {
                match size(&mb[j], &b.trees[j]) {
                    Some(z) => recruits.push(z),
                    None => ambiguous += 1,
                }
                rows.push(lone("recruit", None, Some(b.trees[j].tree_id), &mb[j]));
            }
            other => {
                ambiguous += 1;
                rows.push(lone(other.name(), None, Some(b.trees[j].tree_id), &mb[j]));
            }
        }
    }
    let summary = plot_summary(&survivors, &dead, &recruits, ambiguous, &s.summary).map_err(err)?;

    // Structure models, where both layers have them.
    let (mut models, mut model_totals) = (Vec::new(), None);
    if let (Some(qa), Some(qb)) = (a.qsm, b.qsm) {
        let build = |set: &QsmSet| -> Vec<(i64, sylva_rs::qsm::Qsm)> { set.models.models.iter().map(|(id, rows)| (*id, qsm_from_rows(rows))).collect() };
        let (built_a, built_b) = (build(qa), build(qb));
        let find = |built: &'_ [(i64, sylva_rs::qsm::Qsm)], id: i64| built.iter().position(|(t, _)| *t == id);
        let mut plot: Vec<PlotTree> = Vec::new();
        for &(i, j) in &m.pairs {
            let (ia, ib) = (a.trees[i].tree_id, b.trees[j].tree_id);
            plot.push(PlotTree { fate: Fate::Survivor, id_a: Some(ia), id_b: Some(ib), a: find(&built_a, ia).map(|k| &built_a[k].1), b: find(&built_b, ib).map(|k| &built_b[k].1) });
        }
        for (i, status) in m.status_a.iter().enumerate() {
            if *status == StatusA::Dead {
                let id = a.trees[i].tree_id;
                plot.push(PlotTree { fate: Fate::Death, id_a: Some(id), id_b: None, a: find(&built_a, id).map(|k| &built_a[k].1), b: None });
            }
        }
        for (j, status) in m.status_b.iter().enumerate() {
            if *status == StatusB::Recruit {
                let id = b.trees[j].tree_id;
                plot.push(PlotTree { fate: Fate::Recruit, id_a: None, id_b: Some(id), a: None, b: find(&built_b, id).map(|k| &built_b[k].1) });
            }
        }
        let change = qsm_change::compare_plot(&plot, None, None, &s.models).map_err(err)?;
        models = change.rows;
        model_totals = Some(change.totals);
    }

    let count = |status: &str| rows.iter().filter(|r| r.status == status).count();
    let grew = rows.iter().filter(|r| r.dbh_change == "growth").count();
    let note = format!("Change from {} to {}: {} survivors ({grew} with measurable diameter growth), {} dead, {} recruits, {ambiguous} ambiguous", a.name, b.name, count("survivor"), count("dead"), count("recruit"));
    Ok(Outcome::Epochs { layer, change: Box::new(EpochChange { other: b.name.to_string(), rows, summary, models, model_totals }), note })
}

fn num(v: f64, decimals: usize) -> String {
    if v.is_finite() {
        format!("{v:.decimals$}")
    } else {
        String::new()
    }
}

fn id(v: Option<i64>) -> String {
    v.map_or(String::new(), |v| v.to_string())
}

/// The tree table as CSV text.
pub fn trees_csv(change: &EpochChange) -> String {
    let mut out = String::from("status,tree_id_a,tree_id_b,dbh_a,dbh_b,d_dbh,d_dbh_se,dbh_change,height_a,height_b,d_height,d_height_se,height_change\n");
    for r in &change.rows {
        out.push_str(&format!("{},{},{},{},{},{},{},{},{},{},{},{},{}\n", r.status, id(r.id_a), id(r.id_b), num(r.dbh_a, 4), num(r.dbh_b, 4), num(r.d_dbh, 4), num(r.d_dbh_se, 4), r.dbh_change, num(r.height_a, 2), num(r.height_b, 2), num(r.d_height, 2), num(r.d_height_se, 2), r.height_change));
    }
    out
}

/// The plot summary as CSV text.
pub fn summary_csv(change: &EpochChange) -> String {
    let mut out = String::from("quantity,unit,estimate,low,high\n");
    for q in &change.summary {
        out.push_str(&format!("{},{},{},{},{}\n", q.name, q.unit, q.estimate, q.low, q.high));
    }
    out
}

/// Write the tree table, the plot summary and, where there is one, the model change table into `dir`.
pub fn export(change: &EpochChange, dir: &Path) -> OpResult {
    let io = |e: std::io::Error| format!("{}: {e}", dir.display());
    std::fs::create_dir_all(dir).map_err(io)?;
    std::fs::write(dir.join("tree_change.csv"), trees_csv(change)).map_err(io)?;
    std::fs::write(dir.join("plot_change.csv"), summary_csv(change)).map_err(io)?;
    let mut what = "tree_change.csv and plot_change.csv".to_string();
    if !change.models.is_empty() {
        qsm_change::write_plot_csv(dir.join("model_change.csv"), &change.models).map_err(err)?;
        what = "tree_change.csv, plot_change.csv and model_change.csv".into();
    }
    Ok(Outcome::Note(format!("Wrote {what} to {}", dir.display())))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{analysis, ops};

    /// The synthetic plot processed as far as structure models.
    fn epoch(drop_tree: Option<i64>) -> (PointCloud, Vec<Tree>, QsmSet) {
        let Ok(Outcome::Layer { mut cloud, .. }) = ops::synthetic_plot() else { unreachable!() };
        if let Some(t) = drop_tree {
            let keep: Vec<bool> = cloud.attr_f64("tree_id").unwrap().iter().map(|v| *v as i64 != t).collect();
            cloud = cloud.filter(&keep);
        }
        cloud.attrs.clear();
        let mut trees = Vec::new();
        for step in 0..3 {
            let outcome = match step {
                0 => ops::ground_and_heights(1, &cloud, &ops::GroundMethod::Csf(Default::default()), 0.5),
                1 => ops::detect_stems(1, &cloud, &Default::default()),
                _ => ops::segment_trees(1, &cloud, &trees, &Default::default(), 100.0),
            };
            let Ok(Outcome::Update { attrs, trees: t, .. }) = outcome else { panic!("step {step} failed") };
            for (name, a) in attrs {
                cloud.set_attr(name, a).unwrap();
            }
            if let Some(t) = t {
                trees = t;
            }
        }
        let Ok(Outcome::Qsm { set, .. }) = analysis::build_qsms(1, &cloud, &trees, &Default::default()) else { panic!("no models") };
        (cloud, trees, *set)
    }

    #[test]
    fn a_felled_tree_is_a_death_and_the_rest_survive() {
        let (ca, ta, qa) = epoch(None);
        let (cb, tb, qb) = epoch(Some(3));
        let a = Epoch { name: "first", cloud: &ca, trees: &ta, qsm: Some(&qa) };
        let b = Epoch { name: "second", cloud: &cb, trees: &tb, qsm: Some(&qb) };
        let (change, note) = match compare(1, &a, &b, &Settings::default()) {
            Ok(Outcome::Epochs { change, note, .. }) => (change, note),
            Ok(_) => panic!("not an epoch change"),
            Err(e) => panic!("{e}"),
        };
        let count = |s: &str| change.rows.iter().filter(|r| r.status == s).count();
        assert!(count("dead") >= 1, "{note}");
        assert!(count("survivor") >= 10, "{note}");
        assert!(count("survivor") + count("dead") <= ta.len());
        // The same cloud in both epochs: no survivor has grown measurably.
        assert!(change.rows.iter().filter(|r| r.status == "survivor").all(|r| r.dbh_change != "growth" || r.d_dbh.abs() < 0.02), "{:?}", change.rows);
        assert!(change.summary.iter().any(|q| q.name.contains("death") || q.name.contains("mortality")));
        let totals = change.model_totals.as_ref().expect("both epochs have models");
        assert!(totals.n_survivors >= 8 && !change.models.is_empty());
        assert_eq!(trees_csv(&change).lines().count(), change.rows.len() + 1);

        let dir = std::env::temp_dir().join(format!("sylva_gui_epochs_{}", std::process::id()));
        export(&change, &dir).unwrap();
        assert!(dir.join("tree_change.csv").exists() && dir.join("model_change.csv").exists());
        std::fs::remove_dir_all(&dir).unwrap();

        let bare = Epoch { name: "bare", cloud: &ca, trees: &[], qsm: None };
        assert!(compare(1, &a, &bare, &Settings::default()).is_err());
    }
}
