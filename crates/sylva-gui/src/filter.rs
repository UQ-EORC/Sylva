// Sylva: LiDAR processing for forest ecology and remote sensing research.
// Copyright (C) 2026 Tim Devereux, The University of Queensland.
// Free software under the GNU General Public License v3.0 or later;
// see the LICENSE file. There is no warranty, to the extent permitted by law.
//! Thresholds on the tables of results: a table shows the rows whose values
//! pass every threshold set on it (a diameter of at least 10 cm, a height of
//! at most 30 m), and what is counted and summed under the table, and
//! exported from it, is those rows.

use eframe::egui;

/// One threshold: the value in a column must be at least, or at most, `value`.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct Condition {
    /// The column, by its place among those the table offers.
    pub column: usize,
    pub at_least: bool,
    pub value: f64,
}

impl Condition {
    /// Whether a value passes. One that is missing (not a number) does not:
    /// a tree without a height is neither at least nor at most anything.
    pub fn passes(&self, v: f64) -> bool {
        if self.at_least {
            v >= self.value
        } else {
            v <= self.value
        }
    }
}

/// The thresholds set on one table, and the one being put together.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct TableFilter {
    pub conditions: Vec<Condition>,
    draft: Condition,
}

impl Default for TableFilter {
    fn default() -> Self {
        TableFilter { conditions: Vec::new(), draft: Condition { column: 0, at_least: true, value: 0.0 } }
    }
}

impl TableFilter {
    /// Whether a row passes every threshold; `row` holds its value in each
    /// column the table offers, in their order.
    pub fn keeps(&self, row: &[f64]) -> bool {
        self.conditions.iter().all(|c| row.get(c.column).is_some_and(|v| c.passes(*v)))
    }

    pub fn is_set(&self) -> bool {
        !self.conditions.is_empty()
    }

    /// "12 of 40 trees" under a filter, "40 trees" without one.
    pub fn count(&self, shown: usize, all: usize, what: &str) -> String {
        if self.is_set() {
            format!("{shown} of {all} {what}")
        } else {
            format!("{all} {what}")
        }
    }

    /// The line over a table that sets its thresholds. `columns` names the
    /// values a row gives to [`Self::keeps`], with their units, in order.
    pub fn bar(&mut self, ui: &mut egui::Ui, salt: &str, columns: &[&str]) {
        // A table that lost columns (crowns removed) drops the thresholds on them.
        self.conditions.retain(|c| c.column < columns.len());
        self.draft.column = self.draft.column.min(columns.len().saturating_sub(1));
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing.x = 4.0;
            ui.label("Show rows with").on_hover_text("Only the rows that pass every threshold are shown; the counts and sums beside the table, and the table exported from it, are of those rows. A row with no value in a column passes no threshold on it");
            egui::ComboBox::from_id_salt(("filter column", salt)).width(130.0).selected_text(columns.get(self.draft.column).copied().unwrap_or_default()).show_ui(ui, |ui| {
                for (k, name) in columns.iter().enumerate() {
                    ui.selectable_value(&mut self.draft.column, k, *name);
                }
            });
            if ui.button(if self.draft.at_least { "≥" } else { "≤" }).on_hover_text("At least, or at most: click to change").clicked() {
                self.draft.at_least = !self.draft.at_least;
            }
            ui.add(egui::DragValue::new(&mut self.draft.value).speed(0.1).max_decimals(3));
            if ui.button("Add").on_hover_text("Add this threshold to those the table is shown under").clicked() && self.draft.value.is_finite() && !self.conditions.contains(&self.draft) {
                // One threshold a column and direction: a new one takes the place of the old.
                self.conditions.retain(|c| (c.column, c.at_least) != (self.draft.column, self.draft.at_least));
                self.conditions.push(self.draft.clone());
            }
            let mut drop = None;
            for (k, c) in self.conditions.iter().enumerate() {
                let text = format!("{} {} {}  ×", columns[c.column], if c.at_least { "≥" } else { "≤" }, c.value);
                if ui.add(egui::Button::new(egui::RichText::new(text).small()).selected(true)).on_hover_text("Click to take this threshold off").clicked() {
                    drop = Some(k);
                }
            }
            if let Some(k) = drop {
                self.conditions.remove(k);
            }
            if self.conditions.len() > 1 && ui.small_button("Clear").clicked() {
                self.conditions.clear();
            }
        });
    }
}

/// The thresholds of every table.
#[derive(Debug, Clone, Default)]
pub(super) struct Filters {
    pub trees: TableFilter,
    pub models: TableFilter,
    pub change: TableFilter,
    pub model_change: TableFilter,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_row_is_shown_when_it_passes_every_threshold() {
        let mut f = TableFilter::default();
        assert!(f.keeps(&[1.0, f64::NAN]) && !f.is_set() && f.count(3, 3, "trees") == "3 trees");
        f.conditions.push(Condition { column: 0, at_least: true, value: 10.0 });
        assert!(f.keeps(&[10.0, 5.0]) && f.keeps(&[25.0, f64::NAN]) && !f.keeps(&[9.99, 5.0]));
        f.conditions.push(Condition { column: 1, at_least: false, value: 30.0 });
        assert!(f.keeps(&[12.0, 30.0]) && !f.keeps(&[12.0, 30.5]) && !f.keeps(&[5.0, 20.0]));
        // A value that is missing passes neither way; nor does a column the row does not have.
        assert!(!f.keeps(&[12.0, f64::NAN]) && !f.keeps(&[12.0]));
        assert!(!Condition { column: 0, at_least: false, value: 1.0 }.passes(f64::NAN));
        assert_eq!(f.count(12, 40, "trees"), "12 of 40 trees");
    }

    #[test]
    fn the_tables_are_shown_under_their_thresholds() {
        use super::super::tests::{headless_app, settle};
        use super::super::{tree_values, Next, Tab};
        let Some((mut app, ctx)) = headless_app() else { return };
        app.jobs.push("Synthetic plot", crate::ops::synthetic_plot);
        settle(&mut app, &ctx);
        let id = app.selected.expect("the plot is selected");
        for next in [Next::Ground, Next::Stems, Next::Segment, Next::Crowns, Next::Qsm] {
            app.queue_step(id, next);
            settle(&mut app, &ctx);
        }
        let trees = app.viewer.layer(id).unwrap().trees.clone();
        let crowns = app.viewer.layer(id).unwrap().crowns.clone();
        // A diameter of at least 30 cm and a height of at most 22 m: the thresholds are in the units the table shows.
        app.filters.trees.conditions = vec![Condition { column: 0, at_least: true, value: 30.0 }, Condition { column: 1, at_least: false, value: 22.0 }];
        let shown: Vec<i64> = trees.iter().filter(|t| app.filters.trees.keeps(&tree_values(t, crowns.get(&t.tree_id)))).map(|t| t.tree_id).collect();
        let expected: Vec<i64> = trees.iter().filter(|t| t.dbh >= 0.30 && t.height <= 22.0).map(|t| t.tree_id).collect();
        assert_eq!(shown, expected);
        assert!(!shown.is_empty() && shown.len() < trees.len(), "{} of {} trees pass", shown.len(), trees.len());
        // A threshold on the crowns holds for the trees that have one.
        app.filters.trees.conditions = vec![Condition { column: 5, at_least: true, value: 0.0 }];
        assert_eq!(trees.iter().filter(|t| app.filters.trees.keeps(&tree_values(t, crowns.get(&t.tree_id)))).count(), crowns.len());
        // Every table lays out under thresholds, those that leave it empty among them.
        app.filters.models.conditions = vec![Condition { column: 1, at_least: true, value: 0.2 }];
        app.filters.change.conditions = vec![Condition { column: 2, at_least: true, value: 1.0e9 }];
        let l = &app.viewer.layers[0];
        let epoch = crate::epochs::Epoch { name: &l.name, cloud: &l.cloud, trees: &l.trees, qsm: l.qsm.as_deref() };
        let change = crate::epochs::compare(id, &epoch, &epoch, &Default::default()).unwrap();
        app.viewer.apply(change);
        app.selected = Some(id);
        for (tab, models) in [(Tab::Trees, false), (Tab::Models, false), (Tab::Epochs, false), (Tab::Epochs, true)] {
            (app.pinned_tab, app.tab, app.epoch_models) = (Some(tab), tab, models);
            settle(&mut app, &ctx);
        }
        assert!(app.log.iter().all(|(error, _)| !error), "{:?}", app.log);
    }
}
