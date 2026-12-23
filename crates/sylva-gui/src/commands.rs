// Sylva: LiDAR processing for forest ecology and remote sensing research.
// Copyright (C) 2026 Tim Devereux, The University of Queensland.
// Free software under the GNU General Public License v3.0 or later;
// see the LICENSE file. There is no warranty, to the extent permitted by law.
//! The `sylva` command that does what a tool of the interface does.
//!
//! Each tool that has a counterpart on the command line gives the command
//! that runs it with the settings of the panels. The command line sets
//! fewer things than the panels do, so a command also says which of the
//! settings in use it cannot carry: with those, it is not the same run.

use std::path::Path;

use serde_json::Value;

use super::Params;
use crate::store::Store;

/// A command line, and the settings in use that it does not carry.
#[derive(Debug, Clone, PartialEq, Default)]
pub(super) struct Command {
    pub line: String,
    pub notes: Vec<String>,
}

impl Command {
    /// The command as text to paste into a shell: the notes as comments, then the line.
    pub fn text(&self) -> String {
        let mut out = String::new();
        for note in &self.notes {
            out.push_str(&format!("# {note}\n"));
        }
        out.push_str(&self.line);
        out
    }
}

/// The tools that have a command.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Tool {
    Ground,
    Trees,
    Chm,
    Pad,
    Qsm,
    Voxels,
    Downsample,
}

impl Tool {
    /// The tool a step of the interface belongs to, by the name the step runs under.
    pub fn of_step(name: &str) -> Option<Tool> {
        Some(match name {
            "Ground and heights" => Tool::Ground,
            "Detecting stems" | "Segmenting trees" | "Pruning trees" => Tool::Trees,
            "Exporting canopy height model" => Tool::Chm,
            "Plant area profile" => Tool::Pad,
            "Building structure models" => Tool::Qsm,
            "Ray-traced voxels" => Tool::Voxels,
            "Voxel downsample" => Tool::Downsample,
            _ => return None,
        })
    }
}

/// A word of a command line, quoted where the shell would split or expand it.
pub(super) fn quote(word: &str) -> String {
    let plain = !word.is_empty() && word.chars().all(|c| c.is_ascii_alphanumeric() || "_-./=:,+@%".contains(c));
    if plain {
        word.to_string()
    } else {
        format!("'{}'", word.replace('\'', "'\\''"))
    }
}

/// The file a layer was read from as a command names it, or a stand-in for a layer that has none.
fn input(path: Option<&Path>) -> String {
    path.map_or_else(|| "INPUT.laz".to_string(), |p| p.display().to_string())
}

/// The path beside `path` with `suffix` added to its stem, and `ext` in place of its extension if given.
pub(super) fn beside(path: &str, suffix: &str, ext: Option<&str>) -> String {
    let p = Path::new(path);
    let stem = p.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
    let ext = ext.map(str::to_string).or_else(|| p.extension().map(|e| e.to_string_lossy().into_owned())).unwrap_or_default();
    let name = if ext.is_empty() { format!("{stem}{suffix}") } else { format!("{stem}{suffix}.{ext}") };
    p.with_file_name(name).display().to_string()
}

/// The file the thinning command writes for `path`.
pub(super) fn thinned(path: &Path) -> std::path::PathBuf {
    beside(&path.display().to_string(), "_thinned", None).into()
}

/// The height-normalised file `sylva ground` writes for `path`, which the later commands read.
fn normalised(path: &str) -> String {
    if Path::new(path).file_stem().is_some_and(|s| s.to_string_lossy().ends_with("_norm")) {
        path.to_string()
    } else {
        beside(path, "_norm", None)
    }
}

/// The settings of `value` that differ from `default` and are not in
/// `carried`, as `name = value` under `prefix`.
fn left_out(prefix: &str, value: &Value, default: &Value, carried: &[&str], out: &mut Vec<String>) {
    match (value, default) {
        (Value::Object(v), Value::Object(d)) => {
            for (key, item) in v {
                let name = if prefix.is_empty() { key.clone() } else { format!("{prefix}.{key}") };
                if carried.contains(&name.as_str()) {
                    continue;
                }
                left_out(&name, item, d.get(key).unwrap_or(&Value::Null), carried, out);
            }
        }
        _ if value != default => out.push(format!("{prefix} = {value}")),
        _ => {}
    }
}

/// The note for settings the command line cannot carry, if there are any.
fn note_left_out(what: &str, settings: Vec<String>, notes: &mut Vec<String>) {
    if !settings.is_empty() {
        notes.push(format!("{what} not set by this command, which uses the library's values: {}", settings.join(", ")));
    }
}

fn words(parts: Vec<String>) -> String {
    parts.iter().map(|w| quote(w)).collect::<Vec<_>>().join(" ")
}

/// The command for `tool` with the settings `p`, on the file at `path`.
pub(super) fn command(tool: Tool, p: &Params, path: Option<&Path>) -> Command {
    let source = input(path);
    let norm = normalised(&source);
    let mut notes = Vec::new();
    if path.is_none() {
        notes.push("This layer was not read from a file: put the path of the cloud in place of INPUT.laz".to_string());
    }
    let s = |v: &str| v.to_string();
    let n = |v: f64| format!("{v}");
    let line = match tool {
        Tool::Ground => {
            let mut left = Vec::new();
            let resolution = if p.use_pmf {
                left_out("pmf", &p.pmf.store(), &sylva_rs::ground::PmfParams::default().store(), &["pmf.cell_size"], &mut left);
                p.pmf.cell_size
            } else {
                left_out("csf", &p.csf.store(), &sylva_rs::ground::CsfParams::default().store(), &["csf.cloth_resolution"], &mut left);
                p.csf.cloth_resolution
            };
            note_left_out("Ground settings", left, &mut notes);
            if p.dtm_resolution != resolution {
                notes.push(format!("The command makes the terrain model at the resolution of the filter ({resolution} m); here its cell is {} m", p.dtm_resolution));
            }
            words(vec![s("sylva"), s("ground"), source.clone(), norm.clone(), s("--method"), s(if p.use_pmf { "pmf" } else { "csf" }), s("--resolution"), n(resolution), s("--dtm"), beside(&source, "_dtm", Some("tif"))])
        }
        Tool::Trees => {
            notes.push("One command detects the stems, segments the trees and prunes them: the three steps of the Trees tool".to_string());
            let mut left = Vec::new();
            left_out("stems", &p.stems.store(), &sylva_rs::trees::stems::StemParams::default().store(), &["stems.min_radius"], &mut left);
            left_out("segment", &p.segment.store(), &sylva_rs::trees::SegmentParams::default().store(), &["segment.voxel_size"], &mut left);
            left_out("prune", &p.prune.store(), &sylva_rs::trees::prune::PruneParams::default().store(), &["prune.min_height", "prune.min_slenderness", "prune.min_quality_short", "prune.short_slices"], &mut left);
            if p.height_percentile != 100.0 {
                left.push(format!("height_percentile = {}", p.height_percentile));
            }
            note_left_out("Tree settings", left, &mut notes);
            words(vec![
                s("sylva"),
                s("trees"),
                norm.clone(),
                s("-o"),
                beside(&source, "_trees", Some("csv")),
                s("--segment"),
                beside(&source, "_segmented", None),
                s("--min-dbh"),
                n(2.0 * p.stems.min_radius),
                s("--voxel"),
                n(p.segment.voxel_size),
                s("--min-height"),
                n(p.prune.min_height),
                s("--min-slenderness"),
                n(p.prune.min_slenderness),
                s("--min-quality-short"),
                n(p.prune.min_quality_short),
                s("--short-slices"),
                format!("{}", p.prune.short_slices),
                // The interface has no step that merges touching trees.
                s("--merge-touching"),
                s("0"),
            ])
        }
        Tool::Chm => words(vec![s("sylva"), s("chm"), norm.clone(), beside(&source, "_chm", Some("asc")), s("--resolution"), n(p.chm_resolution)]),
        Tool::Pad => {
            let pad = &p.canopy.pad;
            let mut left = Vec::new();
            if let Some(top) = pad.max_height {
                left.push(format!("max_height = {top}"));
            }
            if pad.clumping != 1.0 {
                left.push(format!("clumping = {}", pad.clumping));
            }
            note_left_out("Profile settings", left, &mut notes);
            let mut parts = vec![s("sylva"), s("pad"), norm.clone(), s("--voxel"), n(pad.voxel_size)];
            if let Some(low) = pad.min_height {
                parts.extend([s("--min-height"), n(low)]);
            }
            words(parts) + " > " + &quote(&beside(&source, "_pad", Some("csv")))
        }
        Tool::Qsm => {
            let plot = &p.qsm.plot;
            let mut left = Vec::new();
            left_out("qsm", &plot.store(), &sylva_rs::qsm::plot::PlotParams::default().store(), &["qsm.voxel_size", "qsm.wood", "qsm.buttress", "qsm.min_points", "qsm.qsm.bin_length"], &mut left);
            note_left_out("Model settings", left, &mut notes);
            if p.qsm.min_height > 0.0 {
                notes.push(format!("Here trees lower than {} m are not modelled; the command models every tree with enough points", p.qsm.min_height));
            }
            let segmented = beside(&source, "_segmented", None);
            let mut parts = vec![
                s("sylva"),
                s("qsm-plot"),
                segmented,
                beside(&source, "_qsm", Some("csv")),
                s("--stems"),
                beside(&source, "_trees", Some("csv")),
                s("--cylinders"),
                beside(&source, "_cylinders", Some("")),
                s("--voxel"),
                n(plot.voxel_size),
                s("--bin-length"),
                n(plot.qsm.bin_length),
                s("--min-points"),
                format!("{}", plot.min_points.round() as i64),
            ];
            if plot.buttress {
                parts.push(s("--buttress"));
            }
            if !plot.wood {
                parts.push(s("--no-wood"));
            }
            words(parts)
        }
        Tool::Voxels => {
            let v = &p.voxels.params;
            let mut left = Vec::new();
            let carried = ["voxels.voxel_size", "voxels.bounds", "voxels.weighting", "voxels.occlusion", "voxels.flat_top", "voxels.neighbour_prior_min_rays", "voxels.subvoxel_split", "voxels.average_leaf_area", "voxels.inclination"];
            left_out("voxels", &v.store(), &sylva_rs::voxel::VoxelParams::default().store(), &carried, &mut left);
            note_left_out("Voxel settings", left, &mut notes);
            if v.bounds.is_none() && p.voxels.max_range > 0.0 {
                notes.push(format!("Here the grid is fitted to the echoes within {} m of the scanner; the command fits it to all of them unless --bounds is given", p.voxels.max_range));
            }
            let mut parts = vec![s("sylva"), s("voxel"), source.clone(), beside(&source, "", Some("vox")), s("--voxel"), n(v.voxel_size)];
            if let Some((lo, hi)) = v.bounds {
                parts.push(s("--bounds"));
                parts.extend(lo.iter().chain(hi.iter()).map(|c| n(*c)));
            }
            if let Some(Value::String(name)) = Some(v.weighting.store()) {
                parts.extend([s("--weighting"), name]);
            }
            for (on, flag) in [(v.occlusion, "--occlusion"), (v.flat_top, "--flat-top"), (v.inclination, "--inclination")] {
                if on {
                    parts.push(s(flag));
                }
            }
            if v.neighbour_prior_min_rays > 0 {
                parts.extend([s("--neighbour-priors"), format!("{}", v.neighbour_prior_min_rays)]);
            }
            if v.subvoxel_split > 0 {
                parts.extend([s("--subvoxel-split"), format!("{}", v.subvoxel_split)]);
            }
            parts.extend([s("--average-leaf-area"), n(v.average_leaf_area)]);
            words(parts)
        }
        Tool::Downsample => {
            if p.clean.centroid {
                notes.push("The command keeps the first point of each voxel with its attributes; here each voxel gives its centre of mass".to_string());
            }
            words(vec![s("sylva"), s("convert"), source.clone(), beside(&source, "_thinned", None), s("--voxel"), n(p.voxel_size)])
        }
    };
    Command { line, notes }
}

/// The command that coregisters `inputs` (a project folder, or scan files)
/// with the settings `p.survey`.
pub(super) fn coregister(p: &Params, inputs: &[std::path::PathBuf]) -> Command {
    let cfg = &p.survey.config;
    let mut notes = Vec::new();
    let mut left = Vec::new();
    let mut carried = vec!["coreg.max_pair_distance", "coreg.workers", "coreg.refine_multiview", "coreg.use_reflectors", "coreg.riscan_filter", "coreg.reading.any", "coreg.reading.bounds"];
    // What the command line has no flag for is compared with the library's settings.
    carried.push("coreg.verbose");
    left_out("coreg", &cfg.store(), &sylva_rs::coreg::pipeline::CoregConfig::default().store(), &carried, &mut left);
    note_left_out("Coregistration settings", left, &mut notes);
    if inputs.is_empty() {
        notes.push("Choose the scans first: put the project folder or the scan files in place of SCANS".to_string());
    }
    let mut parts = vec!["sylva".to_string(), "coreg".to_string()];
    if inputs.is_empty() {
        parts.push("SCANS".into());
    }
    parts.extend(inputs.iter().map(|p| p.display().to_string()));
    parts.extend(["--max-pair-distance".to_string(), format!("{}", cfg.max_pair_distance), "--workers".to_string(), format!("{}", cfg.workers)]);
    if p.survey.use_priors {
        parts.push("--sop-priors".into());
    }
    if cfg.refine_multiview {
        parts.push("--refine".into());
    }
    if !cfg.use_reflectors {
        parts.push("--no-reflectors".into());
    }
    if cfg.riscan_filter != "none" {
        parts.extend(["--riscan-filter".to_string(), cfg.riscan_filter.clone()]);
    }
    for (gate, (low, high)) in sylva_rs::coreg::pipeline::GATES.iter().zip(cfg.reading.bounds) {
        if let Some(v) = low {
            parts.extend([format!("--min-{gate}"), format!("{v}")]);
        }
        if let Some(v) = high {
            parts.extend([format!("--max-{gate}"), format!("{v}")]);
        }
    }
    parts.extend(["--merged".to_string(), "merged.laz".to_string(), "--voxel".to_string(), format!("{}", p.survey.merged_voxel)]);
    Command { line: words(parts), notes }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn words_are_quoted_where_the_shell_needs_it() {
        assert_eq!(quote("plot_norm.laz"), "plot_norm.laz");
        assert_eq!(quote("/data/my plot/scan.laz"), "'/data/my plot/scan.laz'");
        assert_eq!(quote("it's"), "'it'\\''s'");
        assert_eq!(quote(""), "''");
        assert_eq!(beside("/data/plot.laz", "_trees", Some("csv")), "/data/plot_trees.csv");
        assert_eq!(beside("/data/plot.laz", "_norm", None), "/data/plot_norm.laz");
        assert_eq!(beside("plot.laz", "_cylinders", Some("")), "plot_cylinders");
    }

    #[test]
    fn commands_carry_the_settings_and_say_what_they_cannot() {
        let mut p = Params::default();
        let path = Path::new("/data/plot.laz");
        let ground = command(Tool::Ground, &p, Some(path));
        assert_eq!(ground.line, "sylva ground /data/plot.laz /data/plot_norm.laz --method csf --resolution 0.5 --dtm /data/plot_dtm.tif");
        assert!(ground.notes.is_empty(), "{:?}", ground.notes);
        p.use_pmf = true;
        p.pmf.cell_size = 0.25;
        p.pmf.slope = 0.5;
        let ground = command(Tool::Ground, &p, Some(path));
        assert!(ground.line.contains("--method pmf --resolution 0.25"));
        assert!(ground.notes.iter().any(|n| n.contains("pmf.slope = 0.5")) && ground.notes.iter().any(|n| n.contains("terrain model")), "{:?}", ground.notes);

        // The interface's own defaults differ from the library's where the command cannot say so.
        let trees = command(Tool::Trees, &Params::default(), Some(Path::new("/data/plot_norm.laz")));
        assert!(trees.line.starts_with("sylva trees /data/plot_norm.laz -o /data/plot_norm_trees.csv --segment /data/plot_norm_segmented.laz --min-dbh 0.03"), "{}", trees.line);
        assert!(trees.line.contains("--min-slenderness 10") && trees.line.ends_with("--merge-touching 0"));
        let note = trees.notes.iter().find(|n| n.starts_with("Tree settings")).expect("a note on what is left out");
        assert!(note.contains("stems.min_slices = 5") && note.contains("segment.understorey_height = 10"), "{note}");
        assert!(!note.contains("min_radius") && !note.contains("prune.min_height"));
        assert!(trees.text().starts_with("# One command") && trees.text().ends_with(&trees.line));

        // A layer that is not a file, and a path the shell would split.
        let none = command(Tool::Chm, &Params::default(), None);
        assert!(none.line.starts_with("sylva chm INPUT_norm.laz INPUT_chm.asc") && none.notes[0].contains("INPUT.laz"));
        let spaced = command(Tool::Downsample, &Params::default(), Some(Path::new("/my data/plot.laz")));
        assert_eq!(spaced.line, "sylva convert '/my data/plot.laz' '/my data/plot_thinned.laz' --voxel 0.05");

        let qsm = command(Tool::Qsm, &Params::default(), Some(path));
        assert!(qsm.line.starts_with("sylva qsm-plot /data/plot_segmented.laz /data/plot_qsm.csv --stems /data/plot_trees.csv --cylinders /data/plot_cylinders"), "{}", qsm.line);
        assert!(qsm.notes.iter().any(|n| n.contains("lower than 4 m")));
        let pad = command(Tool::Pad, &Params::default(), Some(path));
        assert_eq!(pad.line, "sylva pad /data/plot_norm.laz --voxel 0.5 > /data/plot_pad.csv");
        let voxels = command(Tool::Voxels, &Params::default(), Some(Path::new("/data/scan.parquet")));
        assert!(voxels.line.starts_with("sylva voxel /data/scan.parquet /data/scan.vox --voxel 0.5 --weighting equal"), "{}", voxels.line);

        let coreg = coregister(&Params::default(), &[std::path::PathBuf::from("/data/survey.RiSCAN")]);
        assert!(coreg.line.starts_with("sylva coreg /data/survey.RiSCAN --max-pair-distance"), "{}", coreg.line);
        assert!(coreg.line.ends_with("--merged merged.laz --voxel 0.05"));
        assert!(coregister(&Params::default(), &[]).line.contains(" SCANS "));

        assert_eq!(Tool::of_step("Segmenting trees"), Some(Tool::Trees));
        assert_eq!(Tool::of_step("Leaf angles"), None);
    }
}
