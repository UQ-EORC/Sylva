// Sylva: LiDAR processing for forest ecology and remote sensing research.
// Copyright (C) 2026 Tim Devereux, The University of Queensland.
// Free software under the GNU General Public License v3.0 or later;
// see the LICENSE file. There is no warranty, to the extent permitted by law.
//! Correcting a tree segmentation by hand: points chosen with a lasso in the
//! view are given to a tree, to a new tree or to none, whole trees are
//! merged, and every change can be undone. The labels are the layer's
//! `tree_id` attribute (0 for no tree), so everything computed afterwards
//! uses the corrected trees.

use rayon::prelude::*;
use sylva_rs::trees::Tree;
use sylva_rs::Point;

use crate::camera::{project, Mat4};

/// Which points a lasso may take.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Restrict {
    /// Every point inside the lasso.
    Any,
    /// Only points of no tree.
    Unassigned,
    /// Only points of this tree.
    Tree(i32),
}

/// One change to the labels: the points it touched and what they were before.
#[derive(Debug, Clone, PartialEq)]
pub struct Edit {
    pub indices: Vec<u32>,
    pub before: Vec<i32>,
    pub after: i32,
}

/// The changes made, for undoing and redoing them.
#[derive(Debug, Clone, Default)]
pub struct History {
    done: Vec<Edit>,
    undone: Vec<Edit>,
}

impl History {
    pub fn push(&mut self, edit: Edit) {
        self.done.push(edit);
        self.undone.clear();
    }

    pub fn can_undo(&self) -> bool {
        !self.done.is_empty()
    }

    pub fn can_redo(&self) -> bool {
        !self.undone.is_empty()
    }

    /// Changes made and not undone.
    pub fn len(&self) -> usize {
        self.done.len()
    }

    /// Take back the last change; false if there is none.
    pub fn undo(&mut self, labels: &mut [i32]) -> bool {
        let Some(edit) = self.done.pop() else { return false };
        for (&i, &b) in edit.indices.iter().zip(&edit.before) {
            labels[i as usize] = b;
        }
        self.undone.push(edit);
        true
    }

    /// Make the last undone change again; false if there is none.
    pub fn redo(&mut self, labels: &mut [i32]) -> bool {
        let Some(edit) = self.undone.pop() else { return false };
        for &i in &edit.indices {
            labels[i as usize] = edit.after;
        }
        self.done.push(edit);
        true
    }
}

/// Is `p` inside the polygon (even-odd rule)? Fewer than three corners enclose nothing.
pub fn point_in_polygon(p: [f32; 2], polygon: &[[f32; 2]]) -> bool {
    if polygon.len() < 3 {
        return false;
    }
    let mut inside = false;
    let mut j = polygon.len() - 1;
    for i in 0..polygon.len() {
        let (a, b) = (polygon[i], polygon[j]);
        if (a[1] > p[1]) != (b[1] > p[1]) && p[0] < (b[0] - a[0]) * (p[1] - a[1]) / (b[1] - a[1]) + a[0] {
            inside = !inside;
        }
        j = i;
    }
    inside
}

/// The points whose position on screen falls inside `polygon` (pixels of a
/// view `size` wide and high), whatever their depth. `shown`, when not
/// empty, lists the trees on display: points of other trees are not taken.
/// Every point of the cloud is tested, displayed or not.
#[allow(clippy::too_many_arguments)]
pub fn lasso(xyz: &[Point], labels: &[i32], origin: [f64; 3], view_proj: &Mat4, size: [f32; 2], polygon: &[[f32; 2]], restrict: Restrict, shown: &[i32]) -> Vec<u32> {
    if polygon.len() < 3 {
        return Vec::new();
    }
    let (mut lo, mut hi) = ([f32::INFINITY; 2], [f32::NEG_INFINITY; 2]);
    for c in polygon {
        for k in 0..2 {
            lo[k] = lo[k].min(c[k]);
            hi[k] = hi[k].max(c[k]);
        }
    }
    (0..xyz.len() as u32)
        .into_par_iter()
        .filter(|&i| {
            let label = labels[i as usize];
            let allowed = match restrict {
                Restrict::Any => true,
                Restrict::Unassigned => label <= 0,
                Restrict::Tree(t) => label == t,
            };
            if !allowed || (!shown.is_empty() && !shown.contains(&label)) {
                return false;
            }
            let p = xyz[i as usize];
            let c = project(view_proj, [(p[0] - origin[0]) as f32, (p[1] - origin[1]) as f32, (p[2] - origin[2]) as f32]);
            if c[3] <= 0.0 {
                return false;
            }
            let px = [(c[0] / c[3] * 0.5 + 0.5) * size[0], (0.5 - c[1] / c[3] * 0.5) * size[1]];
            px[0] >= lo[0] && px[0] <= hi[0] && px[1] >= lo[1] && px[1] <= hi[1] && point_in_polygon(px, polygon)
        })
        .collect()
}

/// Give `indices` the label `id`; None when nothing changes.
pub fn assign(labels: &mut [i32], indices: &[u32], id: i32) -> Option<Edit> {
    let changed: Vec<u32> = indices.iter().copied().filter(|&i| labels[i as usize] != id).collect();
    if changed.is_empty() {
        return None;
    }
    let before = changed.iter().map(|&i| labels[i as usize]).collect();
    for &i in &changed {
        labels[i as usize] = id;
    }
    Some(Edit { indices: changed, before, after: id })
}

/// Every point of tree `from` becomes a point of tree `into`.
pub fn merge(labels: &mut [i32], from: i32, into: i32) -> Option<Edit> {
    if from <= 0 || from == into {
        return None;
    }
    let indices: Vec<u32> = (0..labels.len() as u32).filter(|&i| labels[i as usize] == from).collect();
    assign(labels, &indices, into)
}

/// The first label no tree has.
pub fn next_id(labels: &[i32]) -> i32 {
    labels.iter().copied().max().unwrap_or(0).max(0) + 1
}

fn median(v: &mut [f64]) -> f64 {
    if v.is_empty() {
        return f64::NAN;
    }
    v.sort_unstable_by(f64::total_cmp);
    v[v.len() / 2]
}

/// The tree records after the labels changed: a tree that lost all its
/// points is dropped, a tree that kept some keeps its stem record, and a
/// new tree gets one from its points near breast height (a circle fitted
/// there where the points allow it, else their middle and no diameter).
/// Heights and point counts are taken afresh for every tree.
pub fn refresh_trees(xyz: &[Point], heights: Option<&[f64]>, labels: &[i32], old: &[Tree]) -> Vec<Tree> {
    let mut members: std::collections::BTreeMap<i32, Vec<u32>> = std::collections::BTreeMap::new();
    for (i, &l) in labels.iter().enumerate() {
        if l > 0 {
            members.entry(l).or_default().push(i as u32);
        }
    }
    let floor = xyz.iter().map(|p| p[2]).filter(|z| z.is_finite()).fold(f64::INFINITY, f64::min);
    let height_of = |i: u32| heights.map_or(xyz[i as usize][2] - floor, |h| h[i as usize]);
    let mut trees: Vec<Tree> = members
        .iter()
        .map(|(&id, idx)| {
            if let Some(t) = old.iter().find(|t| t.tree_id == id as i64) {
                return t.clone();
            }
            // Points around breast height; failing that, the lowest tenth of the tree.
            let mut band: Vec<u32> = idx.iter().copied().filter(|&i| (1.0..=1.6).contains(&height_of(i))).collect();
            if band.len() < 5 {
                let mut hs: Vec<f64> = idx.iter().map(|&i| height_of(i)).filter(|h| h.is_finite()).collect();
                hs.sort_unstable_by(f64::total_cmp);
                let cut = hs.get(hs.len() / 10).copied().unwrap_or(f64::INFINITY);
                band = idx.iter().copied().filter(|&i| height_of(i) <= cut).collect();
            }
            let xy: Vec<[f64; 2]> = band.iter().map(|&i| [xyz[i as usize][0], xyz[i as usize][1]]).collect();
            let (mut x, mut y, mut dbh, mut rmse) = (median(&mut xy.iter().map(|p| p[0]).collect::<Vec<_>>()), median(&mut xy.iter().map(|p| p[1]).collect::<Vec<_>>()), f64::NAN, f64::NAN);
            if xy.len() >= 10 {
                if let Ok((cx, cy, r, e)) = sylva_rs::trees::fit_circle(&xy) {
                    if (0.01..=1.5).contains(&r) && e < 0.05 && (cx - x).hypot(cy - y) < 1.0 {
                        (x, y, dbh, rmse) = (cx, cy, 2.0 * r, e);
                    }
                }
            }
            Tree { tree_id: id as i64, x, y, dbh, height: f64::NAN, n_points: idx.len(), inlier_fraction: f64::NAN, n_slices: 0, rmse, lean_deg: f64::NAN, quality: 0.0 }
        })
        .collect();
    let wide: Vec<i64> = labels.iter().map(|&l| if l > 0 { l as i64 } else { -1 }).collect();
    let h: Vec<f64> = (0..xyz.len() as u32).map(height_of).collect();
    sylva_rs::trees::tree_heights(&h, &wide, &mut trees, 100.0);
    trees
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::camera::Camera;

    #[test]
    fn polygons_enclose_what_they_should() {
        let square = [[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]];
        assert!(point_in_polygon([5.0, 5.0], &square));
        assert!(!point_in_polygon([15.0, 5.0], &square) && !point_in_polygon([5.0, -1.0], &square));
        // A notch cut into the right side leaves its inside out.
        let notched = [[0.0, 0.0], [10.0, 0.0], [10.0, 4.0], [4.0, 5.0], [10.0, 6.0], [10.0, 10.0], [0.0, 10.0]];
        assert!(!point_in_polygon([8.0, 5.0], &notched) && point_in_polygon([2.0, 5.0], &notched));
        assert!(!point_in_polygon([1.0, 1.0], &square[..2]));
    }

    #[test]
    fn edits_are_undone_and_redone() {
        let mut labels = vec![1, 1, 2, 2, 0, 0];
        let mut history = History::default();
        assert!(assign(&mut labels, &[0, 1], 1).is_none(), "nothing changes");
        history.push(assign(&mut labels, &[1, 2, 4], 3).unwrap());
        assert_eq!(labels, [1, 3, 3, 2, 3, 0]);
        history.push(merge(&mut labels, 3, 2).unwrap());
        assert_eq!(labels, [1, 2, 2, 2, 2, 0]);
        assert!(merge(&mut labels, 0, 2).is_none() && merge(&mut labels, 2, 2).is_none());
        assert_eq!(next_id(&labels), 3);
        assert!(history.undo(&mut labels) && history.undo(&mut labels) && !history.undo(&mut labels));
        assert_eq!(labels, [1, 1, 2, 2, 0, 0]);
        assert!(history.redo(&mut labels));
        assert_eq!(labels, [1, 3, 3, 2, 3, 0]);
        // A new change after an undo forgets what was undone.
        history.push(assign(&mut labels, &[5], 9).unwrap());
        assert!(!history.can_redo() && history.len() == 2);
        assert_eq!(next_id(&[]), 1);
    }

    #[test]
    fn a_lasso_takes_the_points_under_it() {
        // Two columns of points, 4 m apart, and a camera looking from the south.
        let xyz: Vec<Point> = (0..40).map(|i| [if i < 20 { 0.0 } else { 4.0 }, 0.0, (i % 20) as f64 * 0.5]).collect();
        let labels: Vec<i32> = (0..40).map(|i| if i < 20 { 1 } else { 0 }).collect();
        let mut cam = Camera::default();
        cam.side(270.0);
        cam.fit([0.0, 0.0, 0.0], [4.0, 0.0, 10.0]);
        let size = [800.0, 600.0];
        let vp = cam.view(size[0] / size[1]).view_proj;
        let (left, _) = cam.to_screen([0.0, 0.0, 5.0], size).unwrap();
        let around_left = [[left[0] - 30.0, 0.0], [left[0] + 30.0, 0.0], [left[0] + 30.0, 600.0], [left[0] - 30.0, 600.0]];
        let hit = lasso(&xyz, &labels, [0.0; 3], &vp, size, &around_left, Restrict::Any, &[]);
        assert_eq!(hit, (0..20).collect::<Vec<u32>>());
        assert!(lasso(&xyz, &labels, [0.0; 3], &vp, size, &around_left, Restrict::Unassigned, &[]).is_empty());
        let everything = [[0.0, 0.0], [800.0, 0.0], [800.0, 600.0], [0.0, 600.0]];
        assert_eq!(lasso(&xyz, &labels, [0.0; 3], &vp, size, &everything, Restrict::Unassigned, &[]).len(), 20);
        assert_eq!(lasso(&xyz, &labels, [0.0; 3], &vp, size, &everything, Restrict::Tree(1), &[]).len(), 20);
        assert_eq!(lasso(&xyz, &labels, [0.0; 3], &vp, size, &everything, Restrict::Any, &[1]).len(), 20, "only the trees on display");
    }

    #[test]
    fn trees_follow_the_labels() {
        // A ring of points round (5, 5) from the ground to 10 m, and a tree record for label 1 elsewhere.
        let mut xyz: Vec<Point> = Vec::new();
        for k in 0..400 {
            let a = k as f64 * 0.37;
            xyz.push([5.0 + 0.2 * a.cos(), 5.0 + 0.2 * a.sin(), k as f64 * 0.025]);
        }
        let heights: Vec<f64> = xyz.iter().map(|p| p[2]).collect();
        let old = vec![Tree { tree_id: 1, x: 0.0, y: 0.0, dbh: 0.3, height: 5.0, n_points: 10, inlier_fraction: 1.0, n_slices: 5, rmse: 0.0, lean_deg: 0.0, quality: 1.0 }];
        // Every point belongs to the new tree 2: tree 1 has none left.
        let trees = refresh_trees(&xyz, Some(&heights), &vec![2; 400], &old);
        assert_eq!(trees.len(), 1);
        let t = &trees[0];
        assert_eq!((t.tree_id, t.n_points), (2, 400));
        assert!((t.x - 5.0).abs() < 0.02 && (t.y - 5.0).abs() < 0.02, "{t:?}");
        assert!((t.dbh - 0.4).abs() < 0.02 && (t.height - 9.975).abs() < 1e-9, "{t:?}");
        // Half the points back to tree 1: it keeps its stem record and takes its height afresh.
        let labels: Vec<i32> = (0..400).map(|i| if i < 200 { 1 } else { 2 }).collect();
        let trees = refresh_trees(&xyz, Some(&heights), &labels, &old);
        assert_eq!(trees.iter().map(|t| t.tree_id).collect::<Vec<_>>(), [1, 2]);
        assert_eq!((trees[0].x, trees[0].dbh, trees[0].n_points), (0.0, 0.3, 200));
        assert!((trees[0].height - 4.975).abs() < 1e-9);
        assert!(refresh_trees(&xyz, None, &vec![0; 400], &old).is_empty());
    }
}
