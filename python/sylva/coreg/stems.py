# Sylva: LiDAR processing for forest ecology and remote sensing research.
# Copyright (C) 2026 Tim Devereux, The University of Queensland.
# Free software under the GNU General Public License v3.0 or later;
# see the LICENSE file. There is no warranty, to the extent permitted by law.
"""Stem maps: the features a coarse alignment is found from.

Forests defeat the usual registration cues: there are almost no large planes,
and keypoint descriptors are unstable because foliage changes between
viewpoints and with wind. Stems are stable, sparse, roughly vertical and
described by three numbers (x, y, diameter), so reducing each scan to a stem
map turns registration into a small 2-D pattern-matching problem that can be
solved with no initial guess.

The detector is the Rust one behind :func:`sylva.trees.detect_stems`, run in
its coregistration mode (0.4 m slice spacing, no prefilter, over-wide
clusters skipped, RANSAC (Fischler & Bolles 1981) in blocks of 32), so the
stem maps are deterministic.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

import numpy as np

from .. import _core
from .geometry import KdTree
from .ground import GroundModel, fit_ground
from .transforms import transform_points, transform_vectors

__all__ = ["Stem", "StemDetectionConfig", "StemMap", "detect_stems", "stem_map_from_arrays",
           "stem_bark_heights", "stem_top_heights"]


@dataclass
class Stem:
    """A detected stem.

    ``x``, ``y``, ``z`` are the axis at ``reference_height`` above the ground,
    in the scan's own frame (``z`` is an elevation in that frame, not a
    height). ``axis`` points up. ``top_height`` is the height above ground (m)
    up to which returns follow the stem's axis without a break
    (:func:`stem_top_heights`), and ``bark_height`` the height up to which
    the stem's own surface is followed, slab by slab, as circles that are
    empty inside (:func:`stem_bark_heights`); both NaN where they were not
    measured. A trunk is followed into its crown; a circle fitted to a shrub
    ends where the shrub does, and usually shows no bark at all.
    """

    x: float
    y: float
    z: float
    dbh: float
    axis: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.0, 1.0]))
    reference_height: float = 1.3
    n_slices: int = 0
    n_points: int = 0
    rmse: float = 0.0
    coverage: float = 0.0
    lean_deg: float = 0.0
    top_height: float = float("nan")
    bark_height: float = float("nan")

    @property
    def position(self) -> np.ndarray:
        """``(3,)`` stem axis point at the reference height, m."""
        return np.array([self.x, self.y, self.z])

    @property
    def radius(self) -> float:
        """Half the DBH, m."""
        return 0.5 * self.dbh

    @property
    def trunk_height(self) -> float:
        """Height (m above ground) up to which the stem is known to be a
        trunk: :attr:`bark_height` where it was measured, else
        :attr:`top_height`, else NaN."""
        return float(self.bark_height if np.isfinite(self.bark_height) else self.top_height)

    @property
    def quality(self) -> float:
        """0-1 confidence from the fit residual, the arc seen and the slices linked."""
        residual_term = 1.0 / (1.0 + self.rmse / 0.01)
        slice_term = min(self.n_slices / 6.0, 1.0)
        return float(np.clip(residual_term * self.coverage * slice_term, 0.0, 1.0))

    def trunk_weight(self, min_top_height: float | None = None,
                     max_lean_deg: float = 20.0) -> float:
        """How much the stem should count as a stable feature, 0 to 1.

        :attr:`quality` times ``1 - lean / max_lean_deg`` (a trunk stands
        nearly upright; a circle chained through foliage leans any way), and
        0 for a stem that is not followed up to ``min_top_height``
        (:attr:`trunk_height`).

        Parameters
        ----------
        min_top_height
            Least :attr:`trunk_height` (m) of a trunk; None, or a stem whose
            height was not measured, skips the test.
        max_lean_deg
            Lean (degrees) at which the weight reaches 0.

        Returns
        -------
        float
        """
        height = self.trunk_height
        if min_top_height is not None and np.isfinite(height) and height < min_top_height:
            return 0.0
        upright = max(0.0, 1.0 - abs(self.lean_deg) / max_lean_deg)
        return float(self.quality * upright)

    def to_dict(self) -> dict:
        """The stem as a plain dict (the axis as a list), for JSON output."""
        d = asdict(self)
        d["axis"] = [float(v) for v in self.axis]
        return d

    @classmethod
    def from_dict(cls, d: dict) -> Stem:
        """A stem from the dict written by :meth:`to_dict`; unknown keys are
        ignored and a missing axis defaults to vertical.

        Parameters
        ----------
        d
            Field names to values; ``x``, ``y``, ``z`` (m, scan frame) and ``dbh`` (m) are
            required.

        Returns
        -------
        Stem
        """
        names = {f.name for f in fields(cls)}
        d = {k: v for k, v in d.items() if k in names}
        d["axis"] = np.asarray(d.get("axis", [0.0, 0.0, 1.0]), dtype=float)
        return cls(**d)


@dataclass
class StemMap:
    """The stems of one scan."""

    stems: list[Stem]
    name: str = ""
    ground: GroundModel | None = None

    def __len__(self) -> int:
        return len(self.stems)

    def __iter__(self):
        return iter(self.stems)

    def __getitem__(self, i):
        return self.stems[i]

    def __repr__(self) -> str:
        return f"StemMap(name={self.name!r}, n_stems={len(self.stems)})"

    def clutter(self, min_top_height: float = 6.0) -> dict:
        """How much of the map looks like understorey rather than trunks.

        Parameters
        ----------
        min_top_height
            Height (m) the returns along a trunk are expected to reach.

        Returns
        -------
        dict
            ``n`` stems; the shares ``marginal`` (chained over no more slices
            than the fewest in the map, when that is at most 3), ``leaning``
            (more than 10 degrees), ``short`` (:attr:`Stem.trunk_height` below
            ``min_top_height``; NaN when not measured) and ``crowded``
            (another stem within 0.5 m); and ``cluttered``, True when the map
            has at least 20 stems and most are marginal and leaning, or most
            are short. Such a map is mostly circles fitted to shrubs and
            foliage, and its stems do not recur between surveys.
        """
        n = len(self.stems)
        if n == 0:
            return {"n": 0, "marginal": float("nan"), "leaning": float("nan"),
                    "short": float("nan"), "crowded": float("nan"), "cluttered": False}
        slices = np.array([s.n_slices for s in self.stems])
        lean = np.array([abs(s.lean_deg) for s in self.stems])
        top = np.array([s.trunk_height for s in self.stems], dtype=float)
        marginal = float(np.mean(slices <= slices.min())) if slices.min() <= 3 else 0.0
        leaning = float(np.mean(lean > 10.0))
        known = np.isfinite(top)
        short = float(np.mean(top[known] < min_top_height)) if known.any() else float("nan")
        xy = self.xy
        crowded = 0.0
        if n > 1:
            order = np.argsort(xy[:, 0])
            x, y = xy[order, 0], xy[order, 1]
            near = np.zeros(n, dtype=bool)
            for k in range(n):
                hi = np.searchsorted(x, x[k] + 0.5, side="right")
                d = np.hypot(x[k + 1:hi] - x[k], y[k + 1:hi] - y[k]) < 0.5
                if d.any():
                    near[k] = True
                    near[k + 1:hi][d] = True
            crowded = float(near.mean())
        mostly_short = short == short and short > 0.5
        cluttered = n >= 20 and ((marginal > 0.6 and leaning > 0.5) or mostly_short)
        return {"n": n, "marginal": marginal, "leaning": leaning, "short": short,
                "crowded": crowded, "cluttered": bool(cluttered)}

    @property
    def positions(self) -> np.ndarray:
        """``(n, 3)`` stem positions at the reference height."""
        return np.array([s.position for s in self.stems]) if self.stems else np.zeros((0, 3))

    @property
    def xy(self) -> np.ndarray:
        """``(n, 2)`` horizontal stem positions, m (the 2-D map that is matched)."""
        return self.positions[:, :2]

    @property
    def diameters(self) -> np.ndarray:
        """``(n,)`` DBH of every stem, m."""
        return np.array([s.dbh for s in self.stems]) if self.stems else np.zeros(0)

    @property
    def qualities(self) -> np.ndarray:
        """``(n,)`` 0-1 fit quality of every stem (:attr:`Stem.quality`)."""
        return np.array([s.quality for s in self.stems]) if self.stems else np.zeros(0)

    @property
    def axes(self) -> np.ndarray:
        """``(n, 3)`` unit axis direction of every stem."""
        return np.array([s.axis for s in self.stems]) if self.stems else np.zeros((0, 3))

    def sorted_by_quality(self) -> StemMap:
        """Best first (numpy's default sort, so ties always fall the same way)."""
        order = np.argsort(-self.qualities)
        return StemMap([self.stems[i] for i in order], name=self.name, ground=self.ground)

    def top(self, n: int) -> StemMap:
        """The ``n`` best stems; matching cost is quadratic in the count.

        Parameters
        ----------
        n
            Stems to keep, in descending :attr:`Stem.quality`; all if ``n`` exceeds the count.

        Returns
        -------
        StemMap
            A new map with this one's name and ground model.
        """
        return StemMap(self.sorted_by_quality().stems[:n], name=self.name, ground=self.ground)

    def transformed(self, T: np.ndarray) -> StemMap:
        """Every stem position and axis moved by a rigid transform.

        Parameters
        ----------
        T
            ``(4, 4)`` transform from this map's frame into the new one.

        Returns
        -------
        StemMap
            A new map in the new frame with this one's name but no ground model (the
            terrain is not transformed).
        """
        if not self.stems:
            return StemMap([], name=self.name)
        pos = transform_points(T, self.positions)
        ax = transform_vectors(T, self.axes)
        out = []
        for stem, p, a in zip(self.stems, pos, ax, strict=True):
            new = Stem(**{**asdict(stem), "axis": a})
            new.x, new.y, new.z = (float(v) for v in p)
            out.append(new)
        return StemMap(out, name=self.name)

    def save(self, path: str | Path) -> Path:
        """Write the stems as JSON.

        Parameters
        ----------
        path
            Output file; missing parent directories are created. The ground model is not
            written.

        Returns
        -------
        pathlib.Path
            The path written.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps({"name": self.name, "stems": [s.to_dict() for s in self.stems]}, indent=2)
        )
        return path

    @classmethod
    def load(cls, path: str | Path) -> StemMap:
        """Read stems written by :meth:`save`.

        Parameters
        ----------
        path
            A JSON file from :meth:`save`.

        Returns
        -------
        StemMap
            With ``ground`` None.
        """
        payload = json.loads(Path(path).read_text())
        return cls([Stem.from_dict(s) for s in payload["stems"]], name=payload.get("name", ""))


@dataclass
class StemDetectionConfig:
    """Settings of :func:`detect_stems`.

    They suit plot-scale TLS (10-30 m range, stems 5-120 cm). In dense
    understorey raise ``min_slices`` and ``min_coverage``; for buttressed
    stems raise ``slice_min_height`` above the buttresses.
    """

    slice_min_height: float = 1.0
    slice_max_height: float = 5.0
    slice_thickness: float = 0.3
    slice_step: float = 0.4
    reference_height: float = 1.3
    min_radius: float = 0.025
    max_radius: float = 0.60
    cluster_cell: float = 0.06
    min_cluster_points: int = 12
    max_cluster_extent: float = 2.0
    """Clusters wider than this (m) are too big to be one stem and are skipped."""
    ransac_iterations: int = 120
    ransac_tolerance: float = 0.02
    max_circles_per_cluster: int = 3
    min_circle_inliers: int = 10
    min_coverage: float = 0.12
    max_circle_rmse: float = 0.02
    link_radius: float = 0.20
    link_radius_ratio: float = 0.45
    min_slices: int = 3
    max_lean_deg: float = 25.0
    seed: int = 0


def _detector_kwargs(cfg: StemDetectionConfig) -> dict:
    """The Rust detector's arguments for this config, in coregistration mode."""
    kw = dict(_core.stems_coreg_defaults())
    kw.update(
        slice_min=cfg.slice_min_height,
        slice_max=cfg.slice_max_height,
        slice_thickness=cfg.slice_thickness,
        slice_step=cfg.slice_step,
        reference_height=cfg.reference_height,
        min_radius=cfg.min_radius,
        max_radius=cfg.max_radius,
        cluster_cell=cfg.cluster_cell,
        min_cluster_points=cfg.min_cluster_points,
        max_cluster_extent=cfg.max_cluster_extent,
        ransac_iterations=cfg.ransac_iterations,
        ransac_tolerance=cfg.ransac_tolerance,
        max_circles_per_cluster=cfg.max_circles_per_cluster,
        min_circle_inliers=cfg.min_circle_inliers,
        min_coverage=cfg.min_coverage,
        max_circle_rmse=cfg.max_circle_rmse,
        link_radius=cfg.link_radius,
        link_radius_ratio=cfg.link_radius_ratio,
        min_slices=cfg.min_slices,
        max_lean_deg=cfg.max_lean_deg,
        seed=cfg.seed,
    )
    return kw


def detect_stems(
    points: np.ndarray,
    ground: GroundModel | None = None,
    config: StemDetectionConfig | None = None,
    *,
    name: str = "",
    heights: np.ndarray | None = None,
) -> StemMap:
    """Detect the stems of one scan.

    Horizontal slices through the stem band are clustered and fitted with
    RANSAC circles, the circles are linked up the stem, and each chain gives
    an axis, a diameter at breast height and a quality.

    Parameters
    ----------
    points
        ``(n, 3)`` points in the scan's own (levelled) frame.
    ground
        Terrain model; fitted if None.
    config
        Detector settings.
    name
        Name of the stem map.
    heights
        Heights above ground (m) of ``points``, one per point, if already
        known. Without ``ground``, the terrain under each stem is taken from
        them: the elevation minus the height of the point nearest the stem
        (horizontally) among those within 0.5 m of the reference height.

    Returns
    -------
    StemMap
        Stems, best first, with ``z`` on the scan's own terrain: the
        elevation, in the frame of ``points``, of the stem axis at the
        reference height.

    Raises
    ------
    ValueError
        If ``heights`` does not have one value per point.
    """
    cfg = config or StemDetectionConfig()
    points = np.ascontiguousarray(np.asarray(points, dtype=np.float64).reshape(-1, 3))
    if len(points) < 100:
        return StemMap([], name=name, ground=ground)
    if heights is None:
        if ground is None:
            ground = fit_ground(points)
        heights = ground.normalise(points)
    heights = np.ascontiguousarray(heights, dtype=np.float64).reshape(-1)
    if len(heights) != len(points):
        raise ValueError(f"{len(heights)} heights for {len(points)} points")
    found = _core.detect_stems(points, heights, **_detector_kwargs(cfg))
    stems = []
    for t in found:
        axis = np.asarray(t.get("axis", (0.0, 0.0, 1.0)), dtype=float)
        stems.append(
            Stem(
                x=float(t["x"]),
                y=float(t["y"]),
                z=float(t.get("z", cfg.reference_height)),
                dbh=float(t["dbh"]),
                axis=axis,
                reference_height=cfg.reference_height,
                n_slices=int(t["n_slices"]),
                n_points=int(t["n_points"]),
                rmse=float(t["rmse"]),
                coverage=float(t.get("coverage", 0.0)),
                lean_deg=float(t["lean_deg"]),
            )
        )
    # Circles are fitted in height-above-ground, so z comes back as the
    # reference height; lift it into the scan's own datum, or the vertical
    # offset between two scans could never be estimated.
    if stems:
        xy = np.array([[s.x, s.y] for s in stems])
        if ground is not None:
            terrain = ground.height_at(xy)
        else:
            # Only heights were given: a point's elevation minus its height is
            # the terrain under it, and the points at the reference height
            # nearest a stem are the stem's own.
            band = np.isfinite(heights) & (np.abs(heights - cfg.reference_height) <= 0.5)
            if not band.any():
                band = np.isfinite(heights)
            near = points[band]
            _, idx = KdTree(near[:, :2]).query(xy)
            terrain = (near[:, 2] - heights[band])[idx]
        for stem, z0 in zip(stems, terrain, strict=True):
            stem.z = float(z0 + cfg.reference_height)
    return StemMap(stems, name=name, ground=ground).sorted_by_quality()


def stem_map_from_arrays(xy: np.ndarray, dbh=None, z=None, name: str = "") -> StemMap:
    """A stem map from plain arrays (tests and external stem lists).

    Parameters
    ----------
    xy
        ``(n, 2)`` positions.
    dbh
        Diameters (m); 0.3 if None.
    z
        Elevations; 0 if None.
    name
        Name of the map.

    Returns
    -------
    StemMap
    """
    xy = np.asarray(xy, dtype=float).reshape(-1, 2)
    dbh = np.full(len(xy), 0.3) if dbh is None else np.asarray(list(dbh), dtype=float)
    z = np.zeros(len(xy)) if z is None else np.asarray(list(z), dtype=float)
    return StemMap(
        [
            Stem(
                float(p[0]),
                float(p[1]),
                float(zz),
                float(d),
                n_slices=5,
                n_points=200,
                rmse=0.005,
                coverage=0.5,
            )
            for p, d, zz in zip(xy, dbh, z, strict=True)
        ],
        name=name,
    )


def stem_top_heights(points: np.ndarray, ground: GroundModel, stems, *, radius: float = 0.5,
                     bin_size: float = 0.5, max_gap: float = 2.0, min_points: int = 3,
                     max_height: float = 60.0) -> np.ndarray:
    """Height up to which returns follow each stem's axis without a break.

    A trunk carries returns from its base into its crown. A circle fitted to
    a shrub, a fern or a clump of foliage has returns over the few slices it
    was fitted to and nothing above, or nothing until the canopy of another
    tree far overhead. For every stem the returns within ``radius`` plus the
    stem's own radius of its axis are binned by height above ground, and the
    column is followed upwards from the reference height until ``max_gap``
    metres hold fewer than ``min_points`` returns.

    Parameters
    ----------
    points
        ``(n, 3)`` points of the cloud the stems were detected in.
    ground
        Its terrain model.
    stems
        A :class:`StemMap` or stems of it.
    radius
        Reach (m) around the stem surface.
    bin_size
        Height of the bins (m).
    max_gap
        Longest run of empty bins (m) the column may bridge.
    min_points
        Fewest returns of an occupied bin.
    max_height
        Returns higher above ground (m) are left out.

    Returns
    -------
    numpy.ndarray
        ``(len(stems),)`` top of each column (m above ground); the reference
        height for a stem with no returns above it.
    """
    stems = list(stems)
    if not stems:
        return np.zeros(0)
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    base = np.array([[s.x, s.y, s.reference_height, 0.5 * s.dbh] for s in stems])
    axis = np.array([np.asarray(s.axis, dtype=float).reshape(3) for s in stems])
    slope = axis[:, :2] / np.maximum(np.abs(axis[:, 2:3]), 0.2)       # lateral run per metre up
    reach = radius + base[:, 3]
    # Only points near some stem's column matter: a coarse mask first.
    cell = 1.0
    span = max_height - base[:, 2]
    lo = np.minimum(base[:, :2], base[:, :2] + slope * span[:, None]) - reach[:, None]
    hi = np.maximum(base[:, :2], base[:, :2] + slope * span[:, None]) + reach[:, None]
    x0, y0 = lo.min(axis=0)
    nx = int((hi[:, 0].max() - x0) / cell) + 2
    ny = int((hi[:, 1].max() - y0) / cell) + 2
    wanted = np.zeros((ny, nx), dtype=bool)
    box = np.column_stack([((lo[:, 0] - x0) / cell).astype(int),
                           ((hi[:, 0] - x0) / cell).astype(int),
                           ((lo[:, 1] - y0) / cell).astype(int),
                           ((hi[:, 1] - y0) / cell).astype(int)])
    for a, b, c, d in box:
        wanted[c:d + 1, a:b + 1] = True
    ix = np.floor((pts[:, 0] - x0) / cell).astype(np.int64)
    iy = np.floor((pts[:, 1] - y0) / cell).astype(np.int64)
    inside = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
    inside[inside] = wanted[iy[inside], ix[inside]]
    pts, ix, iy = pts[inside], ix[inside], iy[inside]
    h = pts[:, 2] - ground.height_at(pts[:, :2])
    keep = (h >= base[:, 2].min()) & (h <= max_height)
    pts, h, key = pts[keep], h[keep], (iy[keep] * nx + ix[keep])
    order = np.argsort(key, kind="stable")
    pts, h, key = pts[order], h[order], key[order]
    starts = np.searchsorted(key, np.arange(nx * ny + 1))
    n_bins = int(np.ceil(max_height / bin_size)) + 1
    gap_bins = max(1, int(round(max_gap / bin_size)))
    out = np.empty(len(stems))
    for k in range(len(stems)):
        a, b, c, d = box[k]
        rows = [np.arange(starts[r * nx + a], starts[r * nx + b + 1]) for r in range(c, d + 1)]
        idx = np.concatenate(rows) if rows else np.zeros(0, dtype=np.int64)
        up = h[idx] - base[k, 2]
        cx = base[k, 0] + slope[k, 0] * up
        cy = base[k, 1] + slope[k, 1] * up
        near = (up >= 0.0) & (np.hypot(pts[idx, 0] - cx, pts[idx, 1] - cy) <= reach[k])
        counts = np.bincount((h[idx][near] / bin_size).astype(np.int64), minlength=n_bins)[:n_bins]
        occupied = counts >= min_points
        top, empty = int(base[k, 2] / bin_size), 0
        for b_ in range(top, n_bins):
            if occupied[b_]:
                top, empty = b_, 0
            else:
                empty += 1
                if empty > gap_bins:
                    break
        seen = occupied[int(base[k, 2] / bin_size):top + 1].any()
        out[k] = (top + 1) * bin_size if seen else base[k, 2]
    return out


def stem_bark_heights(points: np.ndarray, ground: GroundModel, stems, *, step: float = 0.5,
                      thickness: float = 0.3, max_height: float = 12.0, max_misses: int = 2,
                      centre_tolerance: float = 0.15,
                      radius_ratio: tuple[float, float] = (0.5, 1.3),
                      max_interior: float = 0.3, min_coverage: float = 0.2, reach: float = 0.4,
                      max_drift: float = 0.15, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """How far up each stem its own surface is followed.

    :func:`stem_top_heights` asks whether there are returns above a stem; a
    shrub under a tree's crown passes. This asks whether the returns are a
    stem. From the reference height upwards, every ``step``, the points of a
    slab around the expected axis are clustered and fitted with circles as a
    layer of the detector is. The slab shows the stem when one of the
    circles lies within ``centre_tolerance`` of where the stem is expected,
    has a radius within ``radius_ratio`` of the last one seen, is seen over
    ``min_coverage`` of its circumference and is empty inside (at most
    ``max_interior`` of the points at it lie within it: a laser does not see
    into a stem, whereas foliage lies all the way across a circle fitted
    through it). The stem is then expected where that circle is, moving on
    as the last two circles lean, and has ended after more than
    ``max_misses`` slabs in a row without one.

    Parameters
    ----------
    points
        ``(n, 3)`` points of the cloud the stems were detected in.
    ground
        Its terrain model.
    stems
        A :class:`StemMap` or stems of it.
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
        Least share of the circumference a slab's circle must show; a stem
        seen from one scan position shows about half.
    reach
        Points farther than this from the expected stem surface are left out (m).
    max_drift
        Largest lean followed (m sideways per m up).
    seed
        Seed of the circle fits' random draws.

    Returns
    -------
    height : numpy.ndarray
        ``(len(stems),)`` top of the highest slab that showed each stem's
        surface (m above ground); the reference height when none did.
    slabs : numpy.ndarray
        ``(len(stems),)`` number of slabs that showed it.
    """
    stems = list(stems)
    if not stems:
        return np.zeros(0), np.zeros(0, dtype=np.int64)
    pts = np.ascontiguousarray(np.asarray(points, dtype=np.float64).reshape(-1, 3))
    rows = np.empty((len(stems), 6))
    for k, s in enumerate(stems):
        axis = np.asarray(s.axis, dtype=float).reshape(3)
        rows[k] = (s.x, s.y, 0.5 * s.dbh, *(axis[:2] / max(abs(axis[2]), 0.2)), s.reference_height)
    # Heights only where they can matter: within the widest reach of a stem.
    widest = float(rows[:, 2].max() * radius_ratio[1] + reach + centre_tolerance
                   + max_drift * max(max_height - rows[:, 5].min(), 0.0))
    lo, hi = rows[:, :2].min(axis=0) - widest, rows[:, :2].max(axis=0) + widest
    box = np.all((pts[:, :2] >= lo) & (pts[:, :2] <= hi), axis=1)
    pts = pts[box]
    heights = pts[:, 2] - ground.height_at(pts[:, :2])
    top, seen = _core.stem_bark_heights(
        pts, np.ascontiguousarray(heights), np.ascontiguousarray(rows), float(step),
        float(thickness), float(max_height), int(max_misses), float(centre_tolerance),
        (float(radius_ratio[0]), float(radius_ratio[1])), float(max_interior),
        float(min_coverage), float(reach), float(max_drift), int(seed))
    return np.asarray(top), np.asarray(seen)
