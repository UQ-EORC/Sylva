// Sylva: LiDAR processing for forest ecology and remote sensing research.
// Copyright (C) 2026 Tim Devereux, The University of Queensland.
// Free software under the GNU General Public License v3.0 or later;
// see the LICENSE file. There is no warranty, to the extent permitted by law.
//! Projects in the interface: saving the session to a file and opening one
//! in its place ([`crate::project`] is the file).

use std::path::{Path, PathBuf};

use eframe::egui;

use super::ux::Confirm;
use super::App;
use crate::ops;
use crate::project::{self, LayerState, Opened, Project};

impl App {
    /// The session as a project holds it, with the ids of its layers in their order.
    pub(super) fn project(&self) -> (Project, Vec<u64>) {
        let layers = &self.viewer.layers;
        let project = Project {
            layers: layers.iter().map(LayerState::of).collect(),
            selected: self.selected.and_then(|id| layers.iter().position(|l| l.id == id)),
            camera: self.viewer.camera.clone(),
            origin: self.viewer.origin,
            settings: self.settings_document(),
            history: self.history.clone(),
            messages: self.log.clone(),
            shapes: self.viewer.shapes.clone(),
            section: self.viewer.section,
        };
        (project, layers.iter().map(|l| l.id).collect())
    }

    /// Whether the session can be saved now; if not, why not.
    pub(super) fn project_blocked(&self) -> Option<&'static str> {
        if self.viewer.layers.is_empty() {
            Some("There is nothing to save yet")
        } else if self.jobs.busy() {
            Some("Wait for the running step to finish")
        } else {
            None
        }
    }

    /// Save the session to its project file; ask for one if it has none yet or with `ask`.
    pub(super) fn save_project(&mut self, ask: bool) {
        if let Some(why) = self.project_blocked() {
            self.note(false, format!("The project was not saved: {}", why.to_lowercase()));
            return;
        }
        let path = match (&self.project_path, ask) {
            (Some(path), false) => path.clone(),
            (known, _) => {
                let mut dialog = rfd::FileDialog::new().add_filter("Sylva project", &[project::EXTENSION]);
                // Beside the project it has, or the file of its first layer.
                let near = known.clone().or_else(|| self.viewer.layers.iter().find_map(|l| l.path.clone()));
                let name = match (known, self.viewer.layers.first()) {
                    (Some(path), _) => ops::file_name(path),
                    (None, Some(l)) => format!("{}.{}", l.name.rsplit_once('.').map_or(l.name.as_str(), |s| s.0), project::EXTENSION),
                    (None, None) => format!("project.{}", project::EXTENSION),
                };
                dialog = dialog.set_file_name(name);
                if let Some(dir) = near.as_deref().and_then(Path::parent) {
                    dialog = dialog.set_directory(dir);
                }
                let Some(path) = dialog.save_file() else { return };
                path
            }
        };
        self.save_project_to(path);
    }

    /// Save the session to `path`, which is given the extension of a project if it has another.
    pub(super) fn save_project_to(&mut self, mut path: PathBuf) {
        if !project::is_project(&path) {
            let mut name = path.file_name().unwrap_or_default().to_os_string();
            name.push(format!(".{}", project::EXTENSION));
            path.set_file_name(name);
        }
        let (project, ids) = self.project();
        self.viewer.layers.iter_mut().for_each(crate::layer::Layer::begin_save);
        self.jobs.push(format!("Saving the project {}", ops::file_name(&path)), move || project::save(&project, &ids, &path));
    }

    /// Ask for a project to open.
    pub(super) fn open_project_dialog(&mut self) {
        let mut dialog = rfd::FileDialog::new().add_filter("Sylva project", &[project::EXTENSION]);
        if let Some(dir) = self.project_path.as_deref().and_then(Path::parent) {
            dialog = dialog.set_directory(dir);
        }
        if let Some(path) = dialog.pick_file() {
            self.open_project(path);
        }
    }

    /// Open a project in the place of the session, asking first if the
    /// session holds work that is in no file.
    pub(super) fn open_project(&mut self, path: PathBuf) {
        if self.unsaved_layers().is_empty() {
            self.load_project(path);
        } else {
            self.confirm = Some(Confirm::OpenProject(path));
        }
    }

    /// Read a project; the session gives way to it once it is read, and
    /// stays as it is if the file cannot be.
    pub(super) fn load_project(&mut self, path: PathBuf) {
        self.jobs.push(format!("Opening the project {}", ops::file_name(&path)), move || project::load(&path));
    }

    /// Put a project that was read in the place of the session.
    pub(super) fn take_project(&mut self, opened: Opened) -> String {
        let Opened { mut project, path, note } = opened;
        // Whatever the session was doing with its layers ends with them.
        self.editing = None;
        self.lasso.clear();
        self.crop = None;
        self.workflow.clear();
        self.pick = None;
        self.measure.clear();
        self.product = None;
        self.other = None;
        self.chart = 0;
        self.picture = 0;
        self.picture_texture = None;
        self.alert = None;
        // The tool in hand is put down, with what it had under way.
        self.tools = super::tools::State { thickness: self.tools.thickness, tiles: self.tools.tiles, ..Default::default() };
        self.measure.clear();
        // The command line's view was for what it opened; a project has its own.
        self.start_view = None;

        if let Err(e) = self.take_settings(&project.settings) {
            self.note(true, format!("{}: the settings of the tools were not taken up: {e}", path.display()));
        }
        self.history = std::mem::take(&mut project.history);
        // The next step notes every setting it ran under.
        self.history_settings = serde_json::Value::Null;
        self.log = std::mem::take(&mut project.messages);
        self.selected = self.viewer.restore(project);
        // Labels that were being corrected by hand when the project was saved are still under correction.
        if let Some(id) = self.viewer.layers.iter().find(|l| l.labels_edited).map(|l| l.id) {
            self.start_editing(id);
        }
        crate::saved::remember(&mut self.recent, &path);
        self.project_path = Some(path);
        note
    }

    /// The session was written to `path`: that is its project from now on.
    pub(super) fn project_saved(&mut self, path: &Path) {
        crate::saved::remember(&mut self.recent, path);
        self.project_path = Some(path.to_path_buf());
    }

    /// Name the project in the title of the window.
    pub(super) fn title_window(&mut self, ctx: &egui::Context) {
        let title = match &self.project_path {
            Some(path) => format!("{} - Sylva", ops::file_name(path)),
            None => "Sylva".to_string(),
        };
        if title != self.window_title {
            ctx.send_viewport_cmd(egui::ViewportCommand::Title(title.clone()));
            self.window_title = title;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::tests::{headless_app, settle};
    use super::super::Next;
    use super::*;

    #[test]
    fn a_project_is_saved_and_opened_from_the_interface() {
        let Some((mut app, ctx)) = headless_app() else { return };
        let dir = std::env::temp_dir().join(format!("sylva-session-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        // Nothing to save yet; then a plot with ground, stems and trees.
        assert!(app.project_blocked().is_some());
        app.jobs.push("Synthetic plot", ops::synthetic_plot);
        settle(&mut app, &ctx);
        let id = app.selected.expect("the plot is selected");
        for next in [Next::Ground, Next::Stems, Next::Segment] {
            app.queue_step(id, next);
            settle(&mut app, &ctx);
        }
        assert!(app.project_blocked().is_none());
        assert!(app.viewer.layer(id).unwrap().unsaved, "the heights and labels are in no file");
        app.params.dtm_resolution = 0.75;
        app.viewer.camera.yaw = 1.25;
        let (trees, steps) = (app.viewer.layer(id).unwrap().trees.clone(), app.history.len());
        assert!(trees.len() >= 10 && steps == 4);

        // Saved under a name without the extension: it is given one, and the session is that project from then on.
        app.save_project_to(dir.join("plot"));
        settle(&mut app, &ctx);
        let file = dir.join("plot.sylva");
        assert!(app.log.iter().all(|(error, _)| !error), "{:?}", app.log);
        assert!(file.exists() && !dir.join("plot.sylva.part").exists());
        assert_eq!(app.project_path.as_deref(), Some(file.as_path()));
        assert_eq!(app.window_title, "plot.sylva - Sylva");
        assert_eq!(app.recent.first(), Some(&file.canonicalize().unwrap()));
        assert!(!app.viewer.layer(id).unwrap().unsaved, "the project holds the results");

        // The session moves on, then the project is opened over it: nothing unsaved, so without a question.
        app.params.dtm_resolution = 2.0;
        app.viewer.camera.yaw = -0.5;
        app.jobs.push("Synthetic plot", ops::synthetic_plot);
        settle(&mut app, &ctx);
        assert_eq!(app.viewer.layers.len(), 2);
        app.open(file.clone());
        assert!(app.confirm.is_none());
        settle(&mut app, &ctx);
        assert!(app.log.iter().all(|(error, _)| !error), "{:?}", app.log);
        assert_eq!(app.viewer.layers.len(), 1);
        let l = app.selected_layer().expect("the layer of the project is selected");
        // As text: a tree no point was given has no height, and no number equals that.
        assert_eq!(format!("{:?}", l.trees), format!("{trees:?}"));
        assert!(l.dtm.is_some() && l.cloud.attr("height").is_some() && l.cloud.attr("tree_id").is_some());
        assert!(!l.unsaved && l.gpu.is_some(), "the layer is drawn and holds nothing unsaved");
        assert_eq!((app.params.dtm_resolution, app.viewer.camera.yaw), (0.75, 1.25));
        assert_eq!(app.history.len(), steps + 1, "the steps of the project, and the opening of it");
        assert!(app.history[..steps].iter().map(|s| s.name.as_str()).eq(["Synthetic plot", "Ground and heights", "Detecting stems", "Segmenting trees"]));
        assert!(app.log.iter().any(|(_, m)| m.starts_with("Synthetic plot")) && app.log.last().is_some_and(|(_, m)| m.starts_with("Opened the project")));

        // With work that is in no file, opening asks first and touches nothing.
        let id = l.id;
        app.queue_step(id, Next::Ground);
        settle(&mut app, &ctx);
        assert!(app.viewer.layer(id).unwrap().unsaved);
        app.open(file.clone());
        assert_eq!(app.confirm, Some(Confirm::OpenProject(file.clone())));
        assert!(!app.busy() && app.viewer.layer(id).is_some());
        // Answered with yes.
        app.confirm = None;
        app.load_project(file.clone());
        settle(&mut app, &ctx);
        assert!(app.viewer.layers.len() == 1 && !app.viewer.layers[0].unsaved);

        // A file that is no project is refused, and the session stays.
        let bad = dir.join("bad.sylva");
        std::fs::write(&bad, b"not a project at all, whatever its name says").unwrap();
        app.open(bad);
        settle(&mut app, &ctx);
        assert!(app.log.last().is_some_and(|(error, m)| *error && m.contains("not a Sylva project")), "{:?}", app.log.last());
        assert_eq!(app.viewer.layers.len(), 1);
        assert_eq!(app.project_path.as_deref(), Some(file.as_path()));
        std::fs::remove_dir_all(dir).unwrap();
    }
}
