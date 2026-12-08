// Sylva: LiDAR processing for forest ecology and remote sensing research.
// Copyright (C) 2026 Tim Devereux, The University of Queensland.
// Free software under the GNU General Public License v3.0 or later;
// see the LICENSE file. There is no warranty, to the extent permitted by law.
//! What is remembered from one run of the window to the next: how the scene
//! is displayed, the settings of the tools, and the files opened last. The layout of the window (its
//! size, the widths of the panels, which sections are open) is kept by the
//! windowing library beside it.

use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::viewer::Settings;

/// Most recent files remembered.
pub const MAX_RECENT: usize = 10;

/// The remembered state. A field missing from what was stored (an older
/// version wrote it) takes its default.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Saved {
    pub point_size: f32,
    pub edl: bool,
    pub edl_strength: f32,
    pub background: [u8; 3],
    pub budget: usize,
    pub show_bounds: bool,
    pub show_stems: bool,
    pub show_qsm: bool,
    pub qsm_by_tree: bool,
    pub ortho: bool,
    /// Files opened, the latest first.
    pub recent: Vec<PathBuf>,
    /// The settings of the tools and of the scan reader, each under its
    /// name ([`crate::store`]); null where none were stored.
    pub tools: serde_json::Value,
    pub rxp: serde_json::Value,
}

impl Default for Saved {
    fn default() -> Self {
        Saved::new(&Settings::default(), false, Vec::new())
    }
}

impl Saved {
    pub fn new(s: &Settings, ortho: bool, recent: Vec<PathBuf>) -> Saved {
        Saved { point_size: s.point_size, edl: s.edl, edl_strength: s.edl_strength, background: s.background, budget: s.budget, show_bounds: s.show_bounds, show_stems: s.show_stems, show_qsm: s.show_qsm, qsm_by_tree: s.qsm_by_tree, ortho, recent, tools: serde_json::Value::Null, rxp: serde_json::Value::Null }
    }

    /// The display settings, with anything out of range brought back in: a
    /// stored file can be edited by hand or damaged.
    pub fn settings(&self) -> Settings {
        let d = Settings::default();
        let within = |v: f32, lo: f32, hi: f32, fallback: f32| if v.is_finite() { v.clamp(lo, hi) } else { fallback };
        Settings {
            point_size: within(self.point_size, 1.0, 10.0, d.point_size),
            edl: self.edl,
            edl_strength: within(self.edl_strength, 0.1, 4.0, d.edl_strength),
            background: self.background,
            budget: self.budget.clamp(100_000, 500_000_000),
            show_bounds: self.show_bounds,
            show_stems: self.show_stems,
            show_qsm: self.show_qsm,
            qsm_by_tree: self.qsm_by_tree,
        }
    }

    pub fn to_json(&self) -> String {
        serde_json::to_string(self).unwrap_or_default()
    }

    /// The state stored as `json`; the defaults if it cannot be read.
    pub fn from_json(json: &str) -> Saved {
        let mut saved: Saved = serde_json::from_str(json).unwrap_or_default();
        saved.recent.truncate(MAX_RECENT);
        saved
    }
}

/// Put `path` at the head of the recent files, once.
pub fn remember(recent: &mut Vec<PathBuf>, path: &Path) {
    let path = path.canonicalize().unwrap_or_else(|_| path.to_path_buf());
    recent.retain(|p| *p != path);
    recent.insert(0, path);
    recent.truncate(MAX_RECENT);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_state_survives_being_stored() {
        let settings = Settings { point_size: 4.0, edl: false, background: [255, 255, 255], qsm_by_tree: true, ..Default::default() };
        let saved = Saved::new(&settings, true, vec![PathBuf::from("/data/plot.laz")]);
        let back = Saved::from_json(&saved.to_json());
        assert_eq!(back, saved);
        assert_eq!(back.settings(), settings);
        assert!(back.ortho);
    }

    #[test]
    fn what_cannot_be_read_gives_the_defaults() {
        assert_eq!(Saved::from_json("not json"), Saved::default());
        assert_eq!(Saved::from_json(""), Saved::default());
        // A field an older version did not write, and values out of range.
        let partial = Saved::from_json(r#"{"point_size": 900.0, "edl_strength": -3.0, "budget": 5, "recent": ["a.laz"]}"#);
        let s = partial.settings();
        assert_eq!((s.point_size, s.edl_strength, s.budget), (10.0, 0.1, 100_000));
        assert_eq!((s.edl, s.show_bounds), (true, true));
        assert_eq!(partial.recent, [PathBuf::from("a.laz")]);
        let many: Vec<String> = (0..30).map(|k| format!("\"{k}.laz\"")).collect();
        assert_eq!(Saved::from_json(&format!("{{\"recent\": [{}]}}", many.join(","))).recent.len(), MAX_RECENT);
    }

    #[test]
    fn recent_files_are_kept_once_latest_first() {
        let mut recent = Vec::new();
        for name in ["a.laz", "b.laz", "a.laz", "c.laz"] {
            remember(&mut recent, Path::new(name));
        }
        assert_eq!(recent, [PathBuf::from("c.laz"), PathBuf::from("a.laz"), PathBuf::from("b.laz")]);
        for k in 0..20 {
            remember(&mut recent, Path::new(&format!("{k}.laz")));
        }
        assert_eq!(recent.len(), MAX_RECENT);
        assert_eq!(recent[0], PathBuf::from("19.laz"));
    }
}
