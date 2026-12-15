# Sylva: LiDAR processing for forest ecology and remote sensing research.
# Copyright (C) 2026 Tim Devereux, The University of Queensland.
# Free software under the GNU General Public License v3.0 or later;
# see the LICENSE file. There is no warranty, to the extent permitted by law.
"""Tree-level processing: stem detection, DBH, tree height, segmentation, crowns."""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np

from . import _core
from .pointcloud import PointCloud

__all__ = [
    "Tree", "fit_circle", "fit_circle_ransac", "detect_stems", "stem_surface_heights", "prune_trees",
    "basal_area",
    "dbh_profile",
    "merge_branches", "segment_trees", "merge_touching", "tree_heights", "crown_metrics", "crown_metrics_all",
    "convex_hull_area", "crown_shape", "detect_buttress",
]


@dataclass
class Tree:
    """A detected tree and its stem fit.

    Lengths are metres and positions are in the cloud's frame.

    Attributes
    ----------
    tree_id
        1..n; matches the labels of :func:`segment_trees`.
    x, y
        Stem centre at breast height.
    dbh
        Stem diameter at breast height (m) from the taper fit.
    height
        Filled by :func:`tree_heights`; NaN until then.
    n_points
        Stem points after detection; all points after :func:`tree_heights`.
    n_slices
        Layers the stem was found in.
    rmse
        Circle-fit residual (m).
    lean_deg
        Stem lean from vertical (degrees).
    extra
        Free-form per-tree values, written out by :meth:`as_dict`.
        :func:`detect_stems` puts ``stem_surface_height`` and ``stem_surface_slabs`` there
        (:func:`stem_surface_heights`).
    """

    tree_id: int
    x: float
    y: float
    dbh: float = float("nan")
    height: float = float("nan")
    n_points: int = 0
    inlier_fraction: float = float("nan")
    """Fraction of the stem circumference observed (angular coverage)."""
    n_slices: int = 0
    rmse: float = float("nan")
    lean_deg: float = float("nan")
    quality: float = float("nan")
    """0-1 confidence combining fit residual, coverage and slice support."""
    extra: dict = field(default_factory=dict)

    @property
    def stem_surface_height(self) -> float:
        """Height above ground (m) up to which the stem's own surface was
        followed (:func:`stem_surface_heights`); NaN if it was not measured."""
        return float(self.extra.get("stem_surface_height", float("nan")))

    def as_dict(self) -> dict:
        """Flat dict of every field, with ``extra`` merged in; one row of a tree table.

        Examples
        --------
        >>> import pandas as pd
        >>> table = pd.DataFrame([t.as_dict() for t in stems])
        """
        return {
            "tree_id": self.tree_id, "x": self.x, "y": self.y, "dbh": self.dbh,
            "height": self.height, "n_points": self.n_points,
            "inlier_fraction": self.inlier_fraction, "n_slices": self.n_slices,
            "rmse": self.rmse, "lean_deg": self.lean_deg, "quality": self.quality, **self.extra,
        }

    @classmethod
    def _from_core(cls, d: dict) -> Tree:
        tree = cls(d["tree_id"], d["x"], d["y"], d["dbh"], d["height"], d["n_points"],
                   d["inlier_fraction"], d["n_slices"], d["rmse"], d["lean_deg"], d["quality"])
        # The interior share is counted only when ``max_interior`` asks for it.
        interior = d.get("interior", float("nan"))
        if interior == interior:
            tree.extra["interior"] = interior
        return tree

    def _to_core(self) -> dict:
        return {k: v for k, v in self.as_dict().items() if k != "extra"}


def fit_circle(xy: np.ndarray) -> tuple[float, float, float, float]:
    """Least-squares circle through 2D points.

    An algebraic fit (Kåsa 1976) refined by Levenberg-Marquardt on the
    geometric distance. Not robust to outliers; use :func:`fit_circle_ransac` on raw
    slices.

    Parameters
    ----------
    xy
        ``(N, 2)`` points, N >= 3.

    Returns
    -------
    cx, cy, r, rmse : float
        Centre, radius and RMS distance of the points from the circle.
    """
    return _core.fit_circle(np.ascontiguousarray(xy, dtype=float))


def fit_circle_ransac(xy: np.ndarray, threshold: float = 0.01, iterations: int = 200,
                      min_radius: float = 0.02, max_radius: float = 1.5,
                      seed: int = 0) -> tuple[float, float, float, np.ndarray]:
    """Circle fit that tolerates outliers (twigs, noise, a second stem).

    RANSAC (Fischler & Bolles 1981) on circles through three points, then a
    least-squares refit on the inliers.

    Parameters
    ----------
    xy
        ``(N, 2)`` points of a stem slice.
    threshold
        Inlier distance from the circle (m).
    iterations
        RANSAC trials.
    min_radius, max_radius
        Radius limits (m); candidate circles outside are rejected.
    seed
        Random seed.

    Returns
    -------
    cx, cy, r : float
        Circle refit on the inliers.
    inlier_mask : numpy.ndarray
        Boolean, one per input point.

    Raises
    ------
    ValueError
        If no circle within the radius limits is found.
    """
    return _core.fit_circle_ransac(np.ascontiguousarray(xy, dtype=float), threshold, iterations,
                                   min_radius, max_radius, seed)


def stem_surface_heights(cloud: PointCloud, trees: list[Tree], height_attr: str = "height", *,
                 reference_height: float = 1.3, step: float = 0.5, thickness: float = 0.3,
                 max_height: float = 12.0, max_misses: int = 2, centre_tolerance: float = 0.15,
                 radius_ratio: tuple[float, float] = (0.5, 1.3), max_interior: float = 0.3,
                 min_coverage: float = 0.2, reach: float = 0.4, max_drift: float = 0.15,
                 seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """How far up each stem its own surface is followed.

    From ``reference_height`` upwards, every ``step``, the points of a slab
    around the expected stem are clustered and fitted with circles as a
    layer of :func:`detect_stems` is. The slab shows the stem when one of
    them lies within ``centre_tolerance`` of where the stem is expected, has
    a radius within ``radius_ratio`` of the last one seen, is seen over
    ``min_coverage`` of its circumference and is empty inside (at most
    ``max_interior`` of the points at it lie within it). The stem is then
    expected where that circle is, moving on as the last two circles lean,
    and has ended after more than ``max_misses`` slabs in a row without one.

    A trunk is followed until its crown hides it. A candidate chained
    through a shrub, a clump of foliage or low branches shows no such
    surface above them, and often none where it was found. Also sets
    ``extra["stem_surface_height"]`` and ``extra["stem_surface_slabs"]`` of every tree.

    Parameters
    ----------
    cloud
        The height-normalised cloud the trees were detected in.
    trees
        Trees of :func:`detect_stems`.
    height_attr
        Attribute holding heights; z is used if absent.
    reference_height
        Height (m) the trees' positions and DBH refer to.
    step, thickness
        Spacing and thickness of the slabs (m).
    max_height
        Height above ground (m) at which following stops; a trunk still
        seen there gets about this height.
    max_misses
        Slabs in a row that may show no stem surface (a branch whorl, an
        occluded stretch).
    centre_tolerance
        Farthest a slab's circle may lie from the expected centre (m); wider
        by as much again for every slab just missed.
    radius_ratio
        Smallest and largest radius of a slab's circle, as shares of the
        radius last seen.
    max_interior
        Largest share of the points at a slab's circle that may lie inside it.
    min_coverage
        Least share of the circumference a slab's circle must show.
    reach
        Points farther than this from the expected stem surface are left out (m).
    max_drift
        Largest lean followed (m sideways per m up).
    seed
        Seed of the circle fits' random draws.

    Returns
    -------
    height : numpy.ndarray
        ``(len(trees),)`` top of the highest slab that showed each stem's
        surface (m above ground); ``reference_height`` when none did.
    slabs : numpy.ndarray
        ``(len(trees),)`` number of slabs that showed it.

    Examples
    --------
    >>> stems = trees.detect_stems(cloud)
    >>> trunks = [t for t in stems if t.stem_surface_height >= 6.0]
    """
    trees = list(trees)
    if not trees:
        return np.zeros(0), np.zeros(0, dtype=np.int64)
    rows = np.array([[t.x, t.y, 0.5 * t.dbh, 0.0, 0.0, reference_height] for t in trees],
                    dtype=np.float64)
    if not np.all(np.isfinite(rows)):
        raise ValueError("stem_surface_heights needs trees with finite x, y and dbh")
    xyz = np.ascontiguousarray(cloud.xyz, dtype=np.float64)
    h = np.asarray(cloud.heights(height_attr), dtype=np.float64)
    # Only the points that can matter are passed on.
    widest = float(rows[:, 2].max() * radius_ratio[1] + reach + centre_tolerance
                   + max_drift * max(max_height - reference_height, 0.0))
    lo, hi = rows[:, :2].min(axis=0) - widest, rows[:, :2].max(axis=0) + widest
    keep = (np.all((xyz[:, :2] >= lo) & (xyz[:, :2] <= hi), axis=1)
            & (h >= reference_height - thickness) & (h <= max_height + thickness))
    top, seen = _core.stem_surface_heights(
        np.ascontiguousarray(xyz[keep]), np.ascontiguousarray(h[keep]), rows, float(step),
        float(thickness), float(max_height), int(max_misses), float(centre_tolerance),
        (float(radius_ratio[0]), float(radius_ratio[1])), float(max_interior),
        float(min_coverage), float(reach), float(max_drift), int(seed))
    top, seen = np.asarray(top), np.asarray(seen)
    for t, a, n in zip(trees, top, seen, strict=True):
        t.extra["stem_surface_height"] = float(a)
        t.extra["stem_surface_slabs"] = int(n)
    return top, seen


def detect_stems(cloud: PointCloud, height_attr: str = "height", *, stem_surface: bool = True,
                 min_stem_surface_height: float | None = None, **params) -> list[Tree]:
    """Detect stems in a height-normalised cloud by linking circles across slices.

    The 1-5 m band is cut into 0.3 m layers every 0.25 m; each layer is
    clustered in 2-D and circles fitted by RANSAC (Fischler & Bolles 1981)
    with an angular-coverage check; circles are linked across layers into
    chains that must span ``min_slices`` (3) layers and lean under
    ``max_lean_deg`` (25). DBH is
    read from a linear taper at ``reference_height`` (1.3 m).

    Keyword parameters (defaults in brackets): ``slice_min`` [1.0],
    ``slice_max`` [5.0], ``slice_thickness`` [0.3], ``slice_step`` [0.25],
    ``reference_height`` [1.3], ``min_radius`` [0.015], ``max_radius`` [0.75],
    ``cluster_cell`` [0.06], ``min_cluster_points`` [12],
    ``max_cluster_extent`` [2.0], ``ransac_iterations`` [120],
    ``ransac_tolerance`` [0.02], ``max_circles_per_cluster`` [3],
    ``min_circle_inliers`` [10], ``min_coverage`` [0.12] (fraction of
    circumference seen; ~0.5 for single scans), ``min_arc_deg`` [0]
    (longest arc over which a circle's points lie within 15 degrees of
    each other, or within the wider gap a sparsely sampled circle's point
    count explains; a high value rejects short arcs on merged multi-scan plots,
    and with them the stems seen from one side only: see *Benchmarks > Tree
    detection* for what it costs on thinned clouds),
    ``max_interior`` [1] (largest share of the points at a stem's circles
    that may lie inside them: a laser does not see into a stem, so a circle
    full of points is a shrub or foliage. Counted on every point of each
    layer, on or within the circle; the stem's figure is the median over its
    circles, in ``Tree.extra["interior"]`` whenever the limit is below 1.
    0.5 removes spurious candidates and with them the trees whose only
    candidate is such a circle: see *Benchmarks > Tree detection*),
    ``max_circle_rmse`` [0.02], ``link_radius`` [0.2],
    ``link_radius_ratio`` [0.45], ``link_radius_abs`` [0.02], ``min_slices`` [3],
    ``max_lean_deg`` [25], ``prefilter`` [True] (keep only locally planar points
    with a near-horizontal normal, i.e. stem surface, before slicing; ``prefilter_k``
    [16], ``prefilter_max_nz`` [0.6], ``prefilter_max_variation`` [0.15]),
    ``seed`` [0], ``cluster_seeds`` [False] (a random stream per cluster
    rather than per layer, each cluster's points in input order, and the
    prefilter's neighbours at equal distances taken by index, so that each
    stem depends only on the points around it; :func:`sylva.als.tiles.detect_stems`
    uses it, and gives the same stems as this function with it).

    Parameters
    ----------
    cloud
        A cloud with height above ground (:func:`sylva.ground.normalize_height`).
        Merged multi-scan clouds work best; thin to ~1 cm for speed.
    height_attr
        Attribute holding heights; z is used if absent.
    stem_surface
        Follow each candidate's surface upwards (:func:`stem_surface_heights`) and
        record how far it goes in ``Tree.extra["stem_surface_height"]``
        (:attr:`Tree.stem_surface_height`) and ``extra["stem_surface_slabs"]``. False skips
        it.
    min_stem_surface_height
        Keep only the candidates whose surface is followed at least this
        high above ground (m). None (the default) keeps them all, as
        detection favours recall. 6 m leaves the trunks, and also drops
        stems that fork low, are hidden from most positions or are shorter
        than that: use it to pick trunks to align or match on, not to count
        trees.
    **params
        The keyword parameters above.

    Returns
    -------
    list of Tree
        Sorted by ``quality`` with ids 1..n. ``height`` is NaN until
        :func:`tree_heights`.

    Notes
    -----
    Detection favours recall: some candidates are low branches, shrubs or
    duplicates. The operational sequence is :func:`merge_branches`,
    :func:`segment_trees`, :func:`tree_heights` and :func:`prune_trees`,
    which removes candidates without a canopy above them. Benchmarked on
    manually segmented plots in *Benchmarks > Tree detection*.
    """
    if min_stem_surface_height is not None and not stem_surface:
        raise ValueError("min_stem_surface_height needs stem_surface=True")
    h = np.ascontiguousarray(cloud.heights(height_attr))
    found = _core.detect_stems(cloud.xyz, h, **params)
    stems = [Tree._from_core(t) for t in found]
    if stem_surface and stems:
        top, _ = stem_surface_heights(cloud, stems, height_attr,
                              reference_height=float(params.get("reference_height", 1.3)),
                              seed=int(params.get("seed", 0)))
        if min_stem_surface_height is not None:
            stems = [t for t, a in zip(stems, top, strict=True) if a >= min_stem_surface_height]
            for k, t in enumerate(stems):
                t.tree_id = k + 1
    return stems


def prune_trees(trees: list[Tree], labels: np.ndarray, min_height: float = 3.0,
                merge_radius: float = 0.2, max_dbh: float | None = None,
                min_quality_short: float = 0.0,
                short_slices: int = 4, min_slenderness: float = 0.0,
                slender_min_dbh: float = 0.2) -> tuple[list[Tree], np.ndarray]:
    """Drop short candidates and merge duplicates after segmentation.

    Trees lower than ``min_height`` (from :func:`tree_heights`; NaN, i.e. no
    points, counts as low) are removed; of any two stems closer than
    ``merge_radius`` the one with more points survives and absorbs the
    other's points. ``min_quality_short`` additionally drops candidates
    supported by fewer than ``short_slices`` layers whose ``quality`` is
    below it (0.15 helps in conifer stands with many low branches, at a
    small recall cost in dense rainforest). ``min_slenderness`` drops stems
    wider than ``slender_min_dbh`` whose height is less than that many times
    their DBH: a shrub or an understorey clump fitted as a stem gives a DBH
    of a metre on a tree a few metres tall. In a tall eucalypt forest with a
    dense understorey 10 removed 55 such stems (38 m² ha⁻¹ of basal area)
    and no tree taller than 15 m, whose height / DBH was at least 13.5.

    Parameters
    ----------
    trees
        Trees with ``height`` and ``n_points`` from :func:`tree_heights`.
    labels
        Point labels from :func:`segment_trees`.
    min_height
        Minimum tree height (m).
    merge_radius
        Candidates closer together than this are treated as one stem. A
        coppice stool or a low fork puts real stems 0.3 m apart, so this is
        deliberately small; raise it where a single stem is scanned twice.
        Stems closer than this (m) are merged.
    max_dbh
        Drop stems wider than this (m), e.g. to remove walls or rocks.
    min_quality_short
        Minimum ``quality`` for short-chain candidates.
    short_slices
        Candidates with fewer layers than this count as short.
    min_slenderness
        Minimum height / DBH of stems wider than ``slender_min_dbh``; 0
        (the default) keeps every stem.
    slender_min_dbh
        Stems no wider than this (m) are not tested for slenderness.

    Returns
    -------
    trees : list of Tree
        Survivors sorted by DBH (largest first), ids renumbered 1..n,
        ``n_points`` recounted.
    labels : numpy.ndarray
        Labels remapped to the new ids; points of dropped trees are -1.
    """
    kept, out_labels = _core.prune_trees([t._to_core() for t in trees], np.ascontiguousarray(labels, dtype=np.int64),
                                         float(min_height), float(merge_radius),
                                         None if max_dbh is None else float(max_dbh), float(min_quality_short),
                                         int(short_slices), float(min_slenderness), float(slender_min_dbh))
    out = []
    for i, d in kept:
        t = Tree._from_core(d)
        t.extra = dict(trees[i].extra)
        out.append(t)
    return out, out_labels


def merge_touching(cloud: PointCloud, labels: np.ndarray, trees: list[Tree], threshold: float = 0.1,
                   voxel_size: float = 0.05, reach: float = 0.1, min_height: float = 0.5,
                   min_top: float = 3.0, neighbours: int = 8,
                   height_attr: str = "height") -> tuple[list[Tree], np.ndarray, np.ndarray]:
    """Merge segmented trees that lie against a larger neighbour.

    :func:`detect_stems` favours recall, so some candidates are not trees of
    their own: a second circle on a wide trunk, a low fork, a whorl of
    branches fitted as a stem. :func:`segment_trees` grows each like any
    other stem and it comes away holding a piece of its parent's crown.
    Such a piece lies against the parent along much of its extent, whereas
    two separate trees touch only where their crowns meet.

    The labelled points at or above ``min_height`` are thinned to one node
    per ``voxel_size`` voxel. A node of one tree *touches* another tree when
    one of its ``neighbours`` nearest nodes, no farther than ``reach``,
    belongs to that tree. Of all pairs of trees, the one in which the largest
    share of the smaller tree's nodes touch the larger is merged first, if
    that share is at least ``threshold``; the merged tree keeps the larger
    one's id, and its contacts with the other trees are those of both. This
    repeats until no pair reaches the threshold.

    Call it after :func:`segment_trees` and before :func:`tree_heights` and
    :func:`prune_trees`, so that a merged piece adds to its tree's height
    and point count:

    >>> labels = trees.segment_trees(cloud, stems)                    # doctest: +SKIP
    >>> stems, labels, _ = trees.merge_touching(cloud, labels, stems)  # doctest: +SKIP
    >>> trees.tree_heights(cloud, labels, stems)                      # doctest: +SKIP
    >>> stems, labels = trees.prune_trees(stems, labels)              # doctest: +SKIP

    Measured as paired runs against the same pipeline without it, a
    threshold of 0.1 removed spurious trees and lost none in any run on the
    four reference plots of the tree benchmark, on two plots held out of all
    tuning, on eight simulated plots and on the reference plots thinned to
    5 cm; lower thresholds remove more and begin to merge real neighbours
    (*Benchmarks > Tree detection*). On the coppiced reference plot, where
    stems that share a stool are separate trees, none was merged at 0.1.

    Parameters
    ----------
    cloud
        The height-normalised cloud that was segmented.
    labels
        ``tree_id`` per point from :func:`segment_trees` (-1 unassigned).
    trees
        The stems the labels refer to.
    threshold
        Share (0 to 1) of the smaller tree's nodes that must touch the larger
        for the two to be merged. 0 merges nothing.
    voxel_size
        Spacing of the thinned cloud the contact is measured on (m), so that
        the share does not depend on the point density.
    reach
        Greatest distance (m) between two nodes that touch.
    min_height
        Points below this height above ground (m) are left out: near the
        ground every tree keeps a disc of litter and grass about its stem
        (``low_radius`` of :func:`segment_trees`), and neighbouring discs
        touch whatever the trees do.
    min_top
        Two trees are merged only if the highest point of each is at least
        this high (m above ground). Low clumps that touch a trunk are mostly
        shrubs and saplings: left alone they are dropped by
        :func:`prune_trees`, merged they would add understorey to the tree.
        Keep it at the ``min_height`` you prune with.
    neighbours
        Nearest nodes examined about each node (count).
    height_attr
        Attribute holding heights.

    Returns
    -------
    trees : list of Tree
        The trees that remain, in their input order and otherwise unchanged
        (the same objects; run :func:`tree_heights` to update ``height`` and
        ``n_points``).
    labels : numpy.ndarray
        Labels with the points of every merged tree given the id of the
        tree it joined.
    merged_into : numpy.ndarray
        For every input tree, the id it now belongs to (its own if it
        remains).
    """
    h = np.ascontiguousarray(cloud.heights(height_attr), dtype=np.float64)
    _, out, merged = _core.merge_touching(cloud.xyz, h, np.ascontiguousarray(labels, dtype=np.int64),
                                          [t._to_core() for t in trees], float(threshold), float(voxel_size),
                                          float(reach), float(min_height), int(neighbours), float(min_top))
    merged = np.asarray(merged)
    kept = [t for t, m in zip(trees, merged) if int(m) == t.tree_id]
    return kept, out, merged


def basal_area(trees, area: float, min_dbh: float = 0.0) -> float:
    """Basal area of a plot (m²/ha): the stems' cross-sections at breast height.

    ``sum(pi * (dbh / 2) ** 2) / area * 1e4`` over stems with ``dbh >=
    min_dbh``; stems without a DBH (NaN) are left out. Restrict ``trees`` to
    the plot first (e.g. stems within the plot radius) so that stems and
    ``area`` cover the same ground.

    Parameters
    ----------
    trees
        Trees (DBH from :func:`detect_stems`, usually after
        :func:`prune_trees`), or their DBHs (m) as an array.
    area
        Plot area (m²), e.g. ``np.pi * radius**2`` for a circular plot.
    min_dbh
        Smallest DBH counted (m); 0.1 is a common inventory threshold.

    Returns
    -------
    float
        Basal area in m²/ha.

    Examples
    --------
    >>> radius = 50.0
    >>> in_plot = [t for t in stems if np.hypot(t.x, t.y) <= radius]
    >>> trees.basal_area(in_plot, np.pi * radius**2, min_dbh=0.1)
    """
    if not area > 0:
        raise ValueError(f"area must be positive, got {area}")
    dbh = np.array([getattr(t, "dbh", t) for t in np.ravel(np.asarray(trees, dtype=object))],
                   dtype=float)
    return _core.basal_area(dbh, float(area), float(min_dbh))


def dbh_profile(cloud: PointCloud, center_xy, height_attr: str = "height",
                heights: np.ndarray | None = None, slice_thickness: float = 0.1,
                search_radius: float = 0.75) -> np.ndarray:
    """Stem diameter at a series of heights (a taper curve).

    A RANSAC circle is fitted to each thin slice around the stem.

    Parameters
    ----------
    cloud
        A height-normalised cloud.
    center_xy
        Stem position, e.g. ``(tree.x, tree.y)``.
    height_attr
        Attribute holding heights.
    heights
        Heights to measure at (m); 0.5 to 10 m every 0.5 m if None.
    slice_thickness
        Slice thickness (m).
    search_radius
        Only points within this horizontal distance (m) of ``center_xy``.
        Keep it below the spacing to the next stem.

    Returns
    -------
    numpy.ndarray
        ``(n, 2)`` rows of ``(height, diameter)`` in m; diameter is NaN where
        a slice has fewer than 10 points or no circle fits.
    """
    if heights is None:
        heights = np.arange(0.5, 10.5, 0.5)
    heights = np.ascontiguousarray(heights, dtype=float)
    h = np.ascontiguousarray(cloud.heights(height_attr))
    d = _core.dbh_profile(cloud.xyz, h, float(center_xy[0]), float(center_xy[1]), heights,
                          slice_thickness, search_radius)
    return np.column_stack([heights, d])


def segment_trees(cloud: PointCloud, trees: list[Tree], height_attr: str = "height",
                  k: int = 6, max_edge: float = 1.0, voxel_size: float = 0.03,
                  seed_height: float = 1.5, seed_radius: float = 0.25, seed_ring: bool = True,
                  power: float = 6.0,
                  bend_cost: bool = True, gravity: float = 0.0,
                  ground_clearance: float | None = None, height_prior: bool = True,
                  height_prior_radius: float = 1.5, height_prior_power: float = 1.0,
                  low_height: float = 0.5,
                  low_radius: float = 1.0, understorey_height: float = 0.0,
                  understorey_band: float = 0.5, voxel_origin=None,
                  ground: str | np.ndarray | None = None, bridge: bool = True,
                  bend_power: float = 4.0, bend_floor: float = 0.4,
                  path_weight: float = 0.3, max_reach: float = 0.0) -> np.ndarray:
    """Assign each point to a stem by least-cost path through a directed kNN
    graph (multi-source Dijkstra from stem seeds), after raycloudtools'
    ``rayextract trees`` (Devereux et al. 2026), whose bend cost the edges
    carry.

    An edge of length ``d`` costs ``d ** power / max(bend_floor, cos) **
    bend_power``, ``cos`` being the cosine of the angle between the edge and
    a reference direction: the vertical, turned by ``path_weight`` towards
    the direction the path arrived in. Going on upward, or on along a branch
    the path already follows, is cheap; turning across or back costs up to
    ``1 / bend_floor ** bend_power`` times as much (39 at the defaults) --
    so paths run up
    through a tree instead of leaking across the ground or understorey.
    ``gravity`` adds raycloudtools' term ``1 + g * lateral**2`` from the seed
    (0.3 favours vertical trees). ``height_prior`` scales each tree's costs
    by ``1 / height`` (raycloudtools' per-root scaling) so tall trees win
    contested crown points over understorey stems. The height is that of the
    vegetation over the stem (the 95th percentile of the node heights within
    ``height_prior_radius``), not of the tree itself, which is not known
    until the plot is segmented: under a closed canopy every stem, however
    small, competes as a tree of canopy height. Points below ``ground_clearance`` and
    unreachable points get ``-1``, and so do points below ``low_height``
    further than ``low_radius`` (or 1.5 DBH) from their tree's base: ground
    remnants, litter and understorey reached along the surface would
    otherwise be modelled as part of the tree. Returns ``tree_id`` per
    point.

    The graph is built on a ``voxel_size`` downsample; labels propagate to the
    full cloud by nearest graph node (set 0 to use every point).

    Parameters
    ----------
    cloud
        A height-normalised cloud of the plot.
    trees
        Stems from :func:`detect_stems` (optionally after :func:`merge_branches`).
    height_attr
        Attribute holding heights.
    k
        Neighbours per graph node.
    max_edge
        Longest graph edge (m); gaps wider than this are not crossed.
    voxel_size
        Graph resolution (m); 0 uses every point (slow on plots).
    seed_height, seed_radius
        Graph nodes within ``seed_radius`` of a stem's surface shell (with
        ``seed_ring``) or of its axis, from the ground cut to half a metre
        above ``seed_height``, start that tree's search.
    seed_ring
        Seed along the surface shell (a ring of half-width ``seed_radius`` about
        the fitted radius) rather than a disc about the axis, so a trunk is
        labelled to within a hand of the ground.
    power
        Exponent on edge length; higher prefers many short steps, so paths
        stay inside a crown rather than jumping the gaps between neighbouring
        crowns. 6 was chosen on the validation areas of the Cherlet et al.
        (2026) benchmark, where it raised F1 over the earlier 4 on every plot
        with interlocking crowns (see *Benchmarks > Tree detection*).
    bend_cost
        Apply the bend factor above; without it an edge costs its length
        term alone.
    bend_power, bend_floor, path_weight
        The bend factor, ``1 / max(bend_floor, cos) ** bend_power``, and the
        share of the arriving path's direction in the direction ``cos`` is
        measured from (0 is the vertical alone; 1 the path alone, as in
        raycloudtools). The defaults segment dense, thinned and simulated
        plots alike. On plots scanned densely from many positions a gentler
        factor divides crowns better: ``bend_power=2, bend_floor=0.3``
        raised F1 on the reference plots by 0.02 and on their 5 cm
        thinnings by 0.014, and lowered it by 0.017 on simulated plots
        scanned from five positions and by 0.005 on 8 cm thinnings (see
        *Benchmarks > Tree detection*).
    gravity
        Lateral-distance term; 0 disables it.
    ground_clearance
        Points below this height (m) are left unassigned and kept out of
        the graph. None is 0.1 m, the noise band of a terrain model, so the
        ground surface stays out while a stem is labelled to within a hand
        of the ground; or 0 when ``ground`` is given, the ground then being
        what the classifier found.
    height_prior, height_prior_radius
        Scale each tree's costs by 1 / height, the height being the 95th
        percentile of the heights of the graph nodes within
        ``height_prior_radius`` (m, horizontally) of the stem, and at least
        2 m. This is the height of whatever stands over the stem: the tree's
        own where it stands free, the canopy's where it is overtopped.
    low_height, low_radius
        Near-ground points farther than ``low_radius`` from their stem are
        unassigned.
    understorey_height, understorey_band
        Let the understorey compete, after raycloudtools, where every point's
        path runs to the ground and small plants keep their own. Graph nodes
        up to ``understorey_band`` above ``ground_clearance`` and more than
        ``max(low_radius, 1.5 DBH)`` from every stem become extra sources,
        with path costs scaled as for a tree ``understorey_height`` tall
        (with ``height_prior``). Grass, shrubs and saplings around a stem go
        to them and are left unassigned instead of joining the tree. 0, the
        default, disables. At 10, on the four CHERLET reference plots, the
        share of the points below 2 m on no reference tree that a tree
        takes falls from 26-71 % to 9-64 %, and about two small trees in a
        hundred are lost on two of the plots, their crowns reached by the
        sources from below (see *Benchmarks > Tree detection*): use it when
        the lower two metres of each tree matter more than the tree list.
    voxel_origin
        ``(x, y, z)`` of a corner of the graph's voxel grid; None anchors it
        at the cloud's minimum corner rounded down to whole metres, so that
        neither the cut nor the thinning moves it. A fixed corner puts the
        graph on the grid :func:`sylva.als.tiles.segment_trees` uses, which
        then gives these labels tile by tile.
    ground
        Points to keep out of the graph and leave unassigned, whatever their
        height: ``"classification"`` takes the points classified as ground
        (ASPRS class 2, as :func:`sylva.ground.classify_ground_csf` writes
        them), or give a boolean mask with one value per point. None leaves
        the ground to ``ground_clearance`` alone.
    bridge
        Join the graph's components wherever two come within ``max_edge`` of
        each other, so that a crown reaches its trunk through sparsely
        sampled branches whatever points the thinning kept. Off, the labels
        of trees of 5 to 10 m depended on which point survived each voxel
        (see *Benchmarks > Tree detection*).
    max_reach
        Farthest a tree reaches from its stem (m, horizontal): its paths do
        not enter graph nodes beyond it, and what lies farther from every
        stem is left unassigned. Without it a tree takes all the vegetation
        joined to it, however far: shrubs with no stem of their own on open
        plots and, on a plot cut from a larger scan, the vegetation past the
        outermost stems, which make crowns of tens of metres. Set it to the
        widest crown radius the stand can have. 0, the default, is no limit.

    Returns
    -------
    numpy.ndarray
        int64 per point: the ``tree_id`` of its tree, or -1.

    Notes
    -----
    Accuracy against manually segmented plots is in *Benchmarks > Tree
    detection*; the losses are crown leakage between interlocking
    neighbours. Labels that have to be right can be corrected by hand in
    Segfix (https://github.com/tim-devereux/segfix), which reads a
    ``tree_id`` column from LAS/LAZ and writes it back in place; map -1 to 0
    and use int32 first, because Segfix reads a negative id as noise.
    """
    h = np.ascontiguousarray(cloud.heights(height_attr))
    if isinstance(ground, str):
        if ground != "classification":
            raise ValueError(f"ground must be 'classification', a mask or None, got {ground!r}")
        if "classification" not in cloud.attrs:
            raise ValueError("ground='classification' needs a classification attribute; "
                             "run sylva.ground.classify_ground_csf first")
        exclude = np.asarray(cloud.attrs["classification"]) == 2
    elif ground is None:
        exclude = None
    else:
        exclude = np.ascontiguousarray(np.asarray(ground, dtype=bool))
        if exclude.shape != (len(cloud),):
            raise ValueError(f"ground mask has shape {exclude.shape}, expected ({len(cloud)},)")
    if ground_clearance is None:
        ground_clearance = 0.0 if exclude is not None else 0.1
    max_reach = float(max_reach)
    if not (np.isfinite(max_reach) and max_reach >= 0):
        raise ValueError(f"max_reach must be a non-negative number of metres (0 for no limit), got {max_reach}")
    return _core.segment_trees(cloud.xyz, h, [t._to_core() for t in trees], k, max_edge,
                               voxel_size, seed_height, seed_radius, seed_ring, power, bend_cost,
                               gravity, ground_clearance, height_prior, height_prior_radius,
                               height_prior_power,
                               low_height, low_radius,
                               understorey_height, understorey_band,
                               None if voxel_origin is None else tuple(float(v) for v in voxel_origin),
                               exclude, bool(bridge), float(bend_power), float(bend_floor), float(path_weight),
                               max_reach)


def merge_branches(cloud: PointCloud, trees: list[Tree], height_attr: str = "height",
                   ground_height: float = 0.5, trunk_scale: float = 1.5, trunk_min: float = 0.15,
                   search_radius: float = 6.0, **graph_params) -> tuple[list[Tree], np.ndarray]:
    """Drop candidates that are branches or secondary stems of another candidate.

    Every graph node's least-cost path to the ground is traced (as in
    raycloudtools; Devereux et al. 2026); a candidate whose seed routes to the ground through
    another candidate's trunk (within ``max(trunk_scale * radius,
    trunk_min)`` of its axis, below its seed height) is merged into it.
    ``graph_params`` are the :func:`segment_trees` graph settings. Returns
    ``(surviving trees, merged_into)`` where ``merged_into[i]`` is the id the
    i-th input tree now belongs to. Call before :func:`segment_trees`.

    The step is optional. It removes limbs and forks fitted as stems, and
    where stems share a base (coppice stools, multi-stemmed trees) it merges
    real trees as well: on a coppiced reference plot it cost 15 % of the
    trees found without it (see *Benchmarks > Tree detection*).

    Parameters
    ----------
    cloud
        A height-normalised cloud of the plot.
    trees
        Candidates from :func:`detect_stems`.
    height_attr
        Attribute holding heights.
    ground_height
        Graph nodes below this height (m) count as ground.
    trunk_scale, trunk_min
        Width of the trunk zone around a candidate's axis, in stem radii and
        its minimum (m).
    search_radius
        Only candidates within this distance (m) are compared.
    **graph_params
        :func:`segment_trees` graph settings (``k``, ``voxel_size``,
        ``voxel_origin``, ...).

    Returns
    -------
    trees : list of Tree
        The surviving candidates.
    merged_into : numpy.ndarray
        For each input tree, the id it now belongs to (its own if kept).
    """
    h = np.ascontiguousarray(cloud.heights(height_attr))
    if graph_params.get("voxel_origin") is not None:
        graph_params["voxel_origin"] = tuple(float(v) for v in graph_params["voxel_origin"])
    kept, merged = _core.merge_branches(cloud.xyz, h, [t._to_core() for t in trees],
                                        ground_height=ground_height, trunk_scale=trunk_scale,
                                        trunk_min=trunk_min, search_radius=search_radius,
                                        **graph_params)
    extras = {t.tree_id: t.extra for t in trees}
    out = [Tree._from_core(t) for t in kept]
    for t in out:
        # A kept candidate keeps its id, and with it what was recorded for it.
        t.extra = {**extras.get(t.tree_id, {}), **t.extra}
    return out, merged


def tree_heights(cloud: PointCloud, labels: np.ndarray, trees: list[Tree],
                 height_attr: str = "height", percentile: float = 100.0) -> list[Tree]:
    """Set each tree's height and point count from the segmentation.

    Parameters
    ----------
    cloud
        The cloud that was segmented.
    labels
        Point labels from :func:`segment_trees`.
    trees
        Trees to update; modified in place and returned.
    height_attr
        Attribute holding heights.
    percentile
        Height percentile of the tree's points; 100 is the top point, 99
        is more robust to stray points above the crown.

    Returns
    -------
    list of Tree
        The same objects, with ``height`` (NaN if a tree has no points) and
        ``n_points`` set.
    """
    h = np.ascontiguousarray(cloud.heights(height_attr))
    out = _core.tree_heights(h, np.ascontiguousarray(labels, dtype=np.int64),
                             [t._to_core() for t in trees], percentile)
    for t, d in zip(trees, out, strict=True):
        t.height = d["height"]
        t.n_points = d["n_points"]
    return trees


def crown_metrics(cloud: PointCloud, labels: np.ndarray, tree_id: int,
                  height_attr: str = "height", crown_base_fraction: float = 0.1) -> dict:
    """Crown size of one segmented tree.

    Crown base is found from a height histogram of the tree's points in
    0.5 m bins: the first bin, from a quarter of the tree height upwards,
    holding at least ``crown_base_fraction`` of the fullest bin.

    Parameters
    ----------
    cloud
        The cloud that was segmented.
    labels
        Point labels from :func:`segment_trees`.
    tree_id
        Tree to measure.
    height_attr
        Attribute holding heights.
    crown_base_fraction
        Density threshold for the crown base (0-1).

    Returns
    -------
    dict
        ``crown_area`` (convex hull of the points above crown base, m²),
        ``crown_base_height`` (m), ``crown_depth`` (top minus base, m) and
        ``crown_diameter`` (diameter of a circle of the same area, m). Empty
        if the tree has fewer than 4 points.

    See Also
    --------
    crown_shape : volume, surface and asymmetry.
    """
    h = np.ascontiguousarray(cloud.heights(height_attr))
    m = _core.crown_metrics(cloud.xyz, h, np.ascontiguousarray(labels, dtype=np.int64), tree_id,
                            crown_base_fraction)
    return m or {}


def crown_metrics_all(cloud: PointCloud, labels: np.ndarray, height_attr: str = "height",
                      crown_base_fraction: float = 0.1) -> dict[int, dict]:
    """:func:`crown_metrics` for every tree in one pass (parallel).

    Parameters
    ----------
    cloud
        The cloud that was segmented.
    labels
        Point labels from :func:`segment_trees`; -1 is ignored.
    height_attr
        Attribute holding heights.
    crown_base_fraction
        Density threshold for the crown base.

    Returns
    -------
    dict
        ``{tree_id: metrics}``; trees with fewer than 4 points are missing.
    """
    h = np.ascontiguousarray(cloud.heights(height_attr))
    return _core.crown_metrics_all(cloud.xyz, h, np.ascontiguousarray(labels, dtype=np.int64),
                                   crown_base_fraction)


def _count_ridges(persistence: np.ndarray, level: float = 0.6, dip: float = 0.2) -> int:
    """Flanges around the stem: runs of angle where protrusions persist, split
    where persistence dips by ``dip`` between two peaks (neighbouring flanges)."""
    return _core.count_ridges(np.ascontiguousarray(persistence, dtype=float), float(level), float(dip))


def detect_buttress(cloud: PointCloud, base_xy=None, height_attr: str = "height",
                    max_radius: float = 4.0, slice_height: float = 0.1, max_height: float = 6.0,
                    low: float = 1.0, bins: int = 36, max_circle_fit: float = 0.55,
                    min_ridges: int = 2, surface_only: bool = True, voxel: float = 0.02,
                    bark_only: bool | None = None) -> dict:
    """Does a stem have buttresses, and how high do they reach?

    Flanges are thin walls radiating from the stem, continuous from the
    ground up to where they merge into the trunk. Two signals capture that:

    - **A circle stops explaining the base.** A RANSAC circle is fitted to
      every ``slice_height`` slice; on a round stem it explains most of the
      surface points at every height, on a buttressed one only a small share
      near the ground.
    - **Protrusions persist at the same angle.** Around the stem centre,
      angular bins holding points well outside the stem radius
      (``1.4 r + 0.1 m``) in at least 60 % of the slices below ``low`` are
      ridges; neighbouring ridges are split where persistence dips. Clutter
      (grass, shrubs, litter) does not line up from slice to slice.

    With ``surface_only`` (the default), only surface-like points take part: locally
    planar (planarity >= 0.4 over 20 neighbours) with a normal within 60
    degrees of horizontal. Flanges and round stems are both vertical surfaces;
    grass, shrubs and resprouts clumped around a stem in plot data are not,
    and without this filter they read as flanges.

    The top is the lowest height, from ``low`` up, from which a circle
    explains the stem again for three slices running, with next to no stem surface
    left beyond it (under 2 % of a slice's points further than
    ``1.4 r + 0.1 m`` from the circle's centre): thin flanges leave most of
    a slice on the circle while they still stand out from it. A trunk that is fluted
    or flanged as far up as ``max_height`` has no round stem to compare with;
    its top is then the lowest height from which the stem surface reaches no further
    from the centre than it does over the highest metre (within an eighth),
    for half a metre running: where the base stops narrowing.

    A tree is buttressed when the median circle fit below ``low`` is under
    ``max_circle_fit`` and there are at least ``min_ridges`` ridges. On 97
    visually labelled harvest trees (Cameroon, Peru, Guyana, Indonesia,
    Wytham) this rule gets 94.8 % right in leave-one-out (26 of 29
    buttressed trees found, 2 false alarms in 68).

    Parameters
    ----------
    cloud
        One tree's points (or a plot's; only points within ``max_radius`` of
        the stem are used), with height above ground.
    base_xy
        Stem centre; the median of the points 2.5-3.5 m up (1.2-1.8 m if
        those are too few) if None.
    height_attr
        Attribute holding height above ground.
    max_radius
        Horizontal reach from the stem centre (m).
    slice_height
        Slice thickness (m).
    max_height
        Highest slice (m); also the highest possible top.
    low
        Top of the base zone the decision looks at (m).
    bins
        Angular bins for the ridges.
    max_circle_fit, min_ridges
        Decision thresholds.
    surface_only
        Use only locally planar, near-vertical surface points.
    voxel
        The points are thinned to this spacing first (m), so the result does
        not depend on the density they come at; 0 keeps every point.
    bark_only
        Deprecated name of ``surface_only``, as it was up to version 3.0.

    Returns
    -------
    dict
        ``buttressed`` (bool); ``base_circle_fit`` and ``stem_circle_fit``
        (median share of surface points a circle explains below ``low`` and
        above 2 m); ``stem_radius`` (m, from the round slices above 2 m);
        ``ridges`` and ``ridge_share`` (share of the angle with persistent
        protrusions); ``spread`` (95th percentile distance of the base points
        from the centre, in stem radii); ``top`` (m above ground, where a
        circle explains the stem again, NaN if not buttressed); ``centre``.

    See Also
    --------
    sylva.qsm.buttress_mesh : rebuild the base once it is known to be buttressed.
    """
    if bark_only is not None:
        warnings.warn("bark_only is now surface_only", DeprecationWarning, stacklevel=2)
        surface_only = bark_only
    h = np.ascontiguousarray(cloud.heights(height_attr), dtype=float)
    base = None if base_xy is None else tuple(float(v) for v in np.asarray(base_xy, dtype=float)[:2])
    return _core.detect_buttress(np.ascontiguousarray(cloud.xyz, dtype=float), h, base, float(max_radius),
                                 float(slice_height), float(max_height), float(low), int(bins),
                                 float(max_circle_fit), int(min_ridges), bool(surface_only), float(voxel))


def convex_hull_area(xy: np.ndarray) -> float:
    """Area of the convex hull of 2D points.

    Parameters
    ----------
    xy
        ``(N, 2)`` points; non-finite rows are ignored.

    Returns
    -------
    float
        Area in squared input units (NaN for fewer than 3 distinct points).
    """
    return _core.convex_hull_area(np.ascontiguousarray(xy, dtype=float))


def crown_shape(points, base_xy=None, crown_base: float | None = None, slice_height: float = 0.5) -> dict:
    """Crown shape from a tree's points (or any 3-D outline of the crown).

    Points below ``crown_base`` (an absolute z) are ignored. Returns the
    vertical projection (convex hull ``projected_area``, equivalent
    ``diameter``, ``max_width``), ``volume`` and ``surface`` of convex hulls
    stacked every ``slice_height`` metres (they follow the crown's taper,
    unlike one 3-D hull), ``base_height`` and ``top_height`` (z of the lowest
    and highest crown point), and the horizontal ``offset`` of the crown's
    centroid from ``base_xy`` (the stem; the lowest point when ``None``),
    its ``offset_direction`` (deg, counter-clockwise from +x) and
    ``asymmetry`` (offset over the equivalent crown radius).

    Parameters
    ----------
    points
        A :class:`~sylva.PointCloud` or ``(N, 3)`` array of one tree, e.g.
        ``cloud[labels == tree_id]`` or points sampled from a QSM's leaves.
    base_xy
        Stem position the offset is measured from.
    crown_base
        Absolute z of the crown base; everything is crown if None.
    slice_height
        Thickness (m) of the stacked hull slices.

    Returns
    -------
    dict
        The keys above, lengths in m, area m², volume m³.
    """
    xyz = np.ascontiguousarray(points.xyz if isinstance(points, PointCloud) else points, dtype=float)
    base = None if base_xy is None else (float(base_xy[0]), float(base_xy[1]))
    return _core.crown_shape(xyz, base, float("-inf") if crown_base is None else float(crown_base), float(slice_height))
