// Sylva: LiDAR processing for forest ecology and remote sensing research.
// Copyright (C) 2026 Tim Devereux, The University of Queensland.
// Free software under the GNU General Public License v3.0 or later;
// see the LICENSE file. There is no warranty, to the extent permitted by law.
//! Bindings for pruning tree lists, merging trees that touch, corrections
//! to a segmentation, basal area and buttress detection.
//!
//! Backs sylva.trees (also used by sylva.qsm.plot, sylva.als.tiles_trees and
//! the CLI) with sylva_rs::trees::prune, sylva_rs::trees::touch and
//! sylva_rs::qsm::buttress_detect.
//! Tree lists cross as lists of dicts via `crate::trees_from_py` and
//! `crate::tree_to_py`, points as `(N, 3)` arrays, results as new arrays or
//! dicts; core errors become ValueError via `crate::err`.
#![allow(clippy::too_many_arguments)]

use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use sylva_rs::qsm::buttress_detect as bd;
use sylva_rs::trees::edit as te;
use sylva_rs::trees::prune as tp;
use sylva_rs::trees::touch as tt;

use crate::{err, tree_to_py, trees_from_py, xyz_from_py};

/// Survivors as `(index of the input tree, tree dict)` and the new labels.
#[pyfunction]
#[pyo3(signature = (trees_list, labels, min_height=3.0, merge_radius=0.2, max_dbh=None, min_quality_short=0.0, short_slices=4, min_slenderness=0.0, slender_min_dbh=0.2))]
#[allow(clippy::too_many_arguments)]
fn prune_trees<'py>(py: Python<'py>, trees_list: &Bound<'_, PyList>, labels: PyReadonlyArray1<i64>, min_height: f64, merge_radius: f64, max_dbh: Option<f64>, min_quality_short: f64, short_slices: i64, min_slenderness: f64, slender_min_dbh: f64) -> PyResult<(Bound<'py, PyList>, Bound<'py, PyArray1<i64>>)> {
    let t = trees_from_py(trees_list)?;
    let p = tp::PruneParams { min_height, merge_radius, max_dbh, min_quality_short, short_slices, min_slenderness, slender_min_dbh };
    let (kept, lab) = tp::prune_trees(&t, &crate::slice_from_py(&labels), &p).map_err(err)?;
    let list = PyList::empty(py);
    for (i, tr) in &kept {
        list.append((*i, tree_to_py(py, tr)?))?;
    }
    Ok((list, lab.into_pyarray(py)))
}

/// Trees left after merging those that lie against a larger neighbour, the
/// new labels, and for every input tree the id it now belongs to.
#[pyfunction]
#[pyo3(signature = (xyz, heights, labels, trees_list, threshold=0.1, voxel_size=0.05, reach=0.1, min_height=0.5, neighbours=8, min_top=3.0))]
fn merge_touching<'py>(py: Python<'py>, xyz: PyReadonlyArray2<f64>, heights: PyReadonlyArray1<f64>, labels: PyReadonlyArray1<i64>, trees_list: &Bound<'_, PyList>, threshold: f64, voxel_size: f64, reach: f64, min_height: f64, neighbours: usize, min_top: f64) -> PyResult<(Bound<'py, PyList>, Bound<'py, PyArray1<i64>>, Bound<'py, PyArray1<i64>>)> {
    let p = xyz_from_py(xyz)?;
    let (h, l) = (crate::slice_from_py(&heights), crate::slice_from_py(&labels));
    let (h, l) = (&*h, &*l);
    crate::same_len("heights", h.len(), p.len())?;
    crate::same_len("labels", l.len(), p.len())?;
    let t = trees_from_py(trees_list)?;
    let params = tt::TouchParams { threshold, voxel_size, reach, min_height, neighbours, min_top };
    let (kept, lab, into) = py.detach(|| tt::merge_touching(&p, h, l, &t, &params)).map_err(err)?;
    let list = PyList::empty(py);
    for tr in &kept {
        list.append(tree_to_py(py, tr)?)?;
    }
    Ok((list, lab.into_pyarray(py), into.into_pyarray(py)))
}

#[pyfunction]
#[pyo3(signature = (dbh, area, min_dbh=0.0))]
fn basal_area(dbh: PyReadonlyArray1<f64>, area: f64, min_dbh: f64) -> PyResult<f64> {
    tp::basal_area(dbh.as_slice()?, area, min_dbh).map_err(err)
}

#[pyfunction]
#[pyo3(signature = (persistence, level=0.6, dip=0.2))]
fn count_ridges(persistence: PyReadonlyArray1<f64>, level: f64, dip: f64) -> PyResult<usize> {
    Ok(bd::count_ridges(persistence.as_slice()?, level, dip))
}

#[pyfunction]
#[pyo3(signature = (xyz, heights, base_xy=None, max_radius=4.0, slice_height=0.1, max_height=6.0, low=1.0, bins=36, max_circle_fit=0.55, min_ridges=2, bark_only=true, voxel=0.02))]
fn detect_buttress<'py>(py: Python<'py>, xyz: PyReadonlyArray2<f64>, heights: PyReadonlyArray1<f64>, base_xy: Option<(f64, f64)>, max_radius: f64, slice_height: f64, max_height: f64, low: f64, bins: usize, max_circle_fit: f64, min_ridges: usize, bark_only: bool, voxel: f64) -> PyResult<Bound<'py, PyDict>> {
    let p = xyz_from_py(xyz)?;
    let h = heights.as_array().to_vec();
    let params = bd::ButtressParams { max_radius, slice_height, max_height, low, bins, max_circle_fit, min_ridges, bark_only, voxel };
    let b = py.detach(|| bd::detect_buttress(&p, &h, base_xy.map(|(x, y)| [x, y]), &params)).map_err(err)?;
    let d = PyDict::new(py);
    d.set_item("buttressed", b.buttressed)?;
    d.set_item("base_circle_fit", b.base_circle_fit)?;
    d.set_item("stem_circle_fit", b.stem_circle_fit)?;
    d.set_item("stem_radius", b.stem_radius)?;
    d.set_item("ridges", b.ridges)?;
    d.set_item("ridge_share", b.ridge_share)?;
    d.set_item("spread", b.spread)?;
    d.set_item("top", b.top)?;
    d.set_item("centre", b.centre.to_vec().into_pyarray(py))?;
    Ok(d)
}

/// The labels after the edits of the JSON text `edits`, what each edit did
/// (a JSON list) and the tree records that follow from the new labels.
#[pyfunction]
#[pyo3(signature = (xyz, labels, edits, heights=None, trees_list=None, max_points=None))]
fn apply_tree_edits<'py>(py: Python<'py>, xyz: PyReadonlyArray2<f64>, labels: PyReadonlyArray1<i64>, edits: &str, heights: Option<PyReadonlyArray1<f64>>, trees_list: Option<&Bound<'_, PyList>>, max_points: Option<usize>) -> PyResult<(Bound<'py, PyArray1<i64>>, String, Bound<'py, PyList>)> {
    let p = xyz_from_py(xyz)?;
    let mut ops = te::parse_edits(edits).map_err(err)?;
    if let Some(most) = max_points {
        te::limit_reassigned(&mut ops, most);
    }
    let h = heights.as_ref().map(crate::slice_from_py);
    let mut lab = crate::slice_from_py(&labels).into_owned();
    let old = trees_list.map(trees_from_py).transpose()?.unwrap_or_default();
    let (log, found) = py
        .detach(|| {
            let done = te::apply_all(&p, h.as_deref(), &mut lab, &ops)?;
            let found = te::refresh_trees(&p, h.as_deref(), &lab, &old);
            Ok::<_, sylva_rs::Error>((te::log_json(&ops, &done).to_string(), found))
        })
        .map_err(err)?;
    let list = PyList::empty(py);
    for t in &found {
        list.append(tree_to_py(py, t)?)?;
    }
    Ok((lab.into_pyarray(py), log, list))
}

/// The review report of a segmentation, as JSON text.
#[pyfunction]
#[pyo3(signature = (xyz, labels, heights=None, contact=0.1))]
fn segmentation_report(py: Python<'_>, xyz: PyReadonlyArray2<f64>, labels: PyReadonlyArray1<i64>, heights: Option<PyReadonlyArray1<f64>>, contact: f64) -> PyResult<String> {
    let p = xyz_from_py(xyz)?;
    let h = heights.as_ref().map(crate::slice_from_py);
    let lab = crate::slice_from_py(&labels);
    if lab.len() != p.len() || h.as_ref().is_some_and(|h| h.len() != p.len()) {
        return Err(pyo3::exceptions::PyValueError::new_err("the points, heights and labels differ in length"));
    }
    py.detach(|| te::report_json(&p, h.as_deref(), &lab, contact)).map(|v| v.to_string()).map_err(err)
}

/// Adds this file's functions to the `_core` module.
pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    for f in [wrap_pyfunction!(prune_trees, m)?, wrap_pyfunction!(merge_touching, m)?, wrap_pyfunction!(basal_area, m)?, wrap_pyfunction!(count_ridges, m)?, wrap_pyfunction!(detect_buttress, m)?, wrap_pyfunction!(apply_tree_edits, m)?, wrap_pyfunction!(segmentation_report, m)?] {
        m.add_function(f)?;
    }
    Ok(())
}
