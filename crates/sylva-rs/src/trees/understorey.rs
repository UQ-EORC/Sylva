// Sylva: LiDAR processing for forest ecology and remote sensing research.
// Copyright (C) 2026 Tim Devereux, The University of Queensland.
// Free software under the GNU General Public License v3.0 or later;
// see the LICENSE file. There is no warranty, to the extent permitted by law.
//! The understorey of a plot: the low vegetation that is not part of a tree.

use std::collections::HashMap;

use crate::error::{Error, Result};
use crate::trees::Tree;
use crate::Point;

/// Settings of [`classify_understorey`].
#[derive(Debug, Clone, PartialEq)]
pub struct UnderstoreyParams {
    /// Vegetation up to this height above ground (m) is understorey unless it
    /// is part of a tree. What belongs to no tree above it (crown points the
    /// segmentation let go) is left unclassified.
    pub max_height: f64,
    /// Points lower than this (m) are not understorey: litter, and the
    /// remnants of the ground the ground filter left.
    pub min_height: f64,
    /// A tree lower than this (m) is understorey itself, with all its
    /// points: a shrub or a sapling that was found as a stem. 0 keeps every
    /// tree a tree.
    pub min_tree_height: f64,
    /// Before the trees are segmented, the points within this distance (m)
    /// of the surface of a detected stem are that stem and not understorey.
    /// It is not used once the points carry tree labels.
    pub stem_margin: f64,
}

impl Default for UnderstoreyParams {
    fn default() -> Self {
        UnderstoreyParams { max_height: 5.0, min_height: 0.1, min_tree_height: 0.0, stem_margin: 0.1 }
    }
}

/// Which points are understorey: vegetation between `min_height` and
/// `max_height` above ground that is not part of a tree.
///
/// `heights` are heights above ground, one per point (a point without one,
/// NaN, is never understorey). `ground`, if given, flags the ground points,
/// which are never understorey. `labels`, if given, are the tree labels of a
/// segmentation, one per point and 0 or less for no tree: a labelled point
/// is understorey only where its tree is lower than `min_tree_height`, by
/// the height in `trees` or, for a label that is not in `trees`, by the
/// highest of its points. Without labels the trees are known by their stems
/// alone, and a low point is understorey unless it lies on one
/// (`stem_margin`); the low branches and foliage of the trees are then
/// understorey too, which a segmentation tells apart. Segment with
/// understorey sources ([`crate::trees::SegmentParams::understorey_height`])
/// so that the low vegetation is not given to the trees first.
pub fn classify_understorey(points: &[Point], heights: &[f64], ground: Option<&[bool]>, labels: Option<&[i64]>, trees: &[Tree], p: &UnderstoreyParams) -> Result<Vec<bool>> {
    let n = points.len();
    if heights.len() != n {
        return Err(Error::invalid("heights must have one value per point"));
    }
    if ground.is_some_and(|g| g.len() != n) || labels.is_some_and(|l| l.len() != n) {
        return Err(Error::invalid("the ground flags and the labels must have one value per point"));
    }
    if p.max_height.is_nan() || p.min_height.is_nan() || p.max_height < p.min_height {
        return Err(Error::invalid(format!("max_height ({}) must be at least min_height ({})", p.max_height, p.min_height)));
    }
    let candidate = |i: usize| heights[i].is_finite() && heights[i] >= p.min_height && !ground.is_some_and(|g| g[i]);
    match labels {
        Some(labels) => {
            // The height of each tree: as listed, else the highest of its points.
            let mut tree_height: HashMap<i64, f64> = trees.iter().filter(|t| t.height.is_finite()).map(|t| (t.tree_id, t.height)).collect();
            if p.min_tree_height > 0.0 {
                let mut tops: HashMap<i64, f64> = HashMap::new();
                for i in 0..n {
                    crate::util::progress::check_every(i);
                    if labels[i] > 0 && heights[i].is_finite() && !tree_height.contains_key(&labels[i]) {
                        let top = tops.entry(labels[i]).or_insert(f64::NEG_INFINITY);
                        *top = top.max(heights[i]);
                    }
                }
                tree_height.extend(tops);
            }
            Ok((0..n)
                .map(|i| {
                    crate::util::progress::check_every(i);
                    if !candidate(i) {
                        false
                    } else if labels[i] > 0 {
                        p.min_tree_height > 0.0 && tree_height.get(&labels[i]).is_some_and(|h| *h < p.min_tree_height)
                    } else {
                        heights[i] <= p.max_height
                    }
                })
                .collect())
        }
        None => {
            let stems: Vec<(f64, f64, f64)> = trees.iter().map(|t| (t.x, t.y, if t.dbh.is_finite() { 0.5 * t.dbh } else { 0.0 } + p.stem_margin)).collect();
            Ok((0..n)
                .map(|i| {
                    crate::util::progress::check_every(i);
                    candidate(i) && heights[i] <= p.max_height && !stems.iter().any(|&(x, y, r)| (points[i][0] - x).hypot(points[i][1] - y) <= r)
                })
                .collect())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tree(id: i64, x: f64, height: f64) -> Tree {
        Tree { tree_id: id, x, y: 0.0, dbh: 0.3, height, n_points: 0, inlier_fraction: 1.0, n_slices: 5, rmse: 0.0, lean_deg: 0.0, quality: 1.0 }
    }

    /// A stem of tree 1 at x = 0, a shrub at x = 3 found as tree 2, loose low
    /// vegetation at x = 6, a crown point no tree holds, litter and ground.
    fn scene() -> (Vec<Point>, Vec<f64>, Vec<bool>, Vec<i64>, Vec<Tree>) {
        let rows: [(f64, f64, bool, i64); 8] = [
            (0.1, 1.3, false, 1),  // 0 stem surface of tree 1
            (0.5, 12.0, false, 1), // 1 crown of tree 1
            (3.0, 1.0, false, 2),  // 2 the shrub
            (6.0, 0.8, false, 0),  // 3 low vegetation
            (6.0, 4.9, false, 0),  // 4 tall shrub, no tree
            (6.0, 9.0, false, 0),  // 5 crown point let go
            (6.0, 0.03, false, 0), // 6 litter
            (6.0, 0.0, true, 0),   // 7 ground
        ];
        let points = rows.iter().map(|r| [r.0, 0.0, r.1]).collect();
        (points, rows.iter().map(|r| r.1).collect(), rows.iter().map(|r| r.2).collect(), rows.iter().map(|r| r.3).collect(), vec![tree(1, 0.0, 12.0), tree(2, 3.0, 1.2)])
    }

    #[test]
    fn low_vegetation_outside_the_trees_is_understorey() {
        let (points, h, ground, labels, trees) = scene();
        let p = UnderstoreyParams::default();
        let u = classify_understorey(&points, &h, Some(&ground), Some(&labels), &trees, &p).unwrap();
        assert_eq!(u, [false, false, false, true, true, false, false, false]);
        // A tree lower than the limit is understorey whole; one found only among the labels by its highest point.
        let low = UnderstoreyParams { min_tree_height: 3.0, ..p.clone() };
        let u = classify_understorey(&points, &h, Some(&ground), Some(&labels), &trees, &low).unwrap();
        assert_eq!(u, [false, false, true, true, true, false, false, false]);
        assert_eq!(classify_understorey(&points, &h, Some(&ground), Some(&labels), &trees[..1], &low).unwrap(), u);
        // A lower ceiling leaves the tall shrub out.
        let u = classify_understorey(&points, &h, Some(&ground), Some(&labels), &trees, &UnderstoreyParams { max_height: 2.0, ..p }).unwrap();
        assert_eq!(u, [false, false, false, true, false, false, false, false]);
    }

    #[test]
    fn before_segmentation_the_stems_are_set_aside() {
        let (points, h, ground, _, trees) = scene();
        let p = UnderstoreyParams::default();
        // The stem surface of tree 1 lies on its stem; the shrub lies on the stem found in it.
        let u = classify_understorey(&points, &h, Some(&ground), None, &trees, &p).unwrap();
        assert_eq!(u, [false, false, false, true, true, false, false, false]);
        // Without stems every low point off the ground is understorey; without ground flags the height floor still holds.
        let u = classify_understorey(&points, &h, None, None, &[], &p).unwrap();
        assert_eq!(u, [true, false, true, true, true, false, false, false]);
        // No height, no class.
        let mut h = h;
        h[3] = f64::NAN;
        assert!(!classify_understorey(&points, &h, None, None, &[], &p).unwrap()[3]);
    }

    #[test]
    fn bad_input_is_refused() {
        let (points, h, ground, labels, trees) = scene();
        let p = UnderstoreyParams::default();
        assert!(classify_understorey(&points, &h[1..], None, None, &trees, &p).is_err());
        assert!(classify_understorey(&points, &h, Some(&ground[1..]), None, &trees, &p).is_err());
        assert!(classify_understorey(&points, &h, None, Some(&labels[1..]), &trees, &p).is_err());
        assert!(classify_understorey(&points, &h, None, None, &trees, &UnderstoreyParams { max_height: 0.0, ..p }).is_err());
    }
}
