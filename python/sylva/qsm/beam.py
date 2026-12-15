"""Precision of a QSM from the beam that measured its points.

A return is uncertain across the beam by the width of the footprint and along
it by the ranging noise plus the footprint's reach along a tilted surface
(Verhoeven et al. 2026). :func:`beam_sigma` gives both for every point of a
tree, :func:`radius_sigma` carries them to the radius of each cylinder, and
:func:`uncertainty` refits the model to clouds redrawn from those
uncertainties and reports how far the volumes, lengths and radii move.

These are measures of precision under the beam model. They do not say how
close a model is to the tree, and they leave out bark roughness, wind,
occlusion and anything else the beam model does not hold.

References
----------
Verhoeven, V. B., Casella, E., Akerblom, M. and Raumonen, P. (2026). A method
for propagating uncertainty of LiDAR measurements to QSM-derived tree
metrics. Remote Sensing 18(12), 2005. doi:10.3390/rs18122005
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .. import _core
from ..pointcloud import PointCloud
from .model import QSM, build_qsm

__all__ = ["QSMUncertainty", "beam_sigma", "radius_sigma", "uncertainty"]

#: Metrics followed over the refits.
METRICS = ("total_volume", "stem_volume", "branch_volume", "total_length", "dbh", "height")


def _xyz(cloud) -> np.ndarray:
    xyz = cloud.xyz if isinstance(cloud, PointCloud) else np.asarray(cloud, dtype=float)
    if xyz.ndim != 2 or xyz.shape[1] != 3:
        raise ValueError(f"points must be a PointCloud or an (n, 3) array, got shape {xyz.shape}")
    return np.ascontiguousarray(xyz, dtype=float)


def _origins(cloud, origins, scan_attr: str) -> tuple[np.ndarray, np.ndarray]:
    """Scanner position of every point, and the index of its scan."""
    n = len(_xyz(cloud))
    o = np.asarray(origins, dtype=float)
    if not np.isfinite(o).all():
        raise ValueError("origins must be finite")
    if o.shape == (3,):
        return np.broadcast_to(o, (n, 3)).copy(), np.zeros(n, dtype=np.int64)
    if o.ndim != 2 or o.shape[1] != 3:
        raise ValueError(f"origins must be one position, (n_points, 3) or (n_scans, 3), got shape {o.shape}")
    attrs = cloud.attrs if isinstance(cloud, PointCloud) else {}
    if len(o) == n:
        # A row per point, whether or not the cloud also names its scans.
        _, scan = np.unique(o, axis=0, return_inverse=True)
        return np.ascontiguousarray(o), np.asarray(scan, dtype=np.int64).reshape(-1)
    if scan_attr in attrs:
        scan = np.asarray(attrs[scan_attr])
        if scan.dtype.kind not in "iu":
            raise ValueError(f"{scan_attr!r} must hold whole numbers")
        scan = scan.astype(np.int64)
        if len(scan) and (scan.min() < 0 or scan.max() >= len(o)):
            raise ValueError(f"{scan_attr!r} runs from {scan.min()} to {scan.max()} but origins has {len(o)} rows")
        return np.ascontiguousarray(o[scan]), scan
    raise ValueError(f"origins has {len(o)} rows for {n} points and the cloud has no {scan_attr!r} attribute to "
                     "say which scan each point came from")


def _cylinders(qsm) -> np.ndarray:
    c = qsm.cylinders if isinstance(qsm, QSM) else np.asarray(qsm, dtype=float)
    if c.ndim != 2 or c.shape[1] != 12:
        raise ValueError("qsm must be a QSM or an (n, 12) cylinder array")
    return np.ascontiguousarray(c, dtype=float)


def beam_sigma(cloud, origins, qsm, *, scan_attr: str = "scan_id", beam_diameter: float = 0.0035,
               beam_divergence: float = 0.000175, range_sigma: float = 0.003, max_incidence: float = 80.0,
               max_distance: float = 0.05) -> dict:
    """Uncertainty of every point from the beam that measured it.

    Across the beam a return is uncertain by half the footprint,
    ``(beam_diameter + range * tan(beam_divergence)) / 2``; along it by
    ``range_sigma`` plus that width times the tangent of the incidence angle,
    since a footprint on a tilted surface spans a range of distances. The
    incidence angle is taken from the cylinder the point lies on.

    Parameters
    ----------
    cloud
        The tree's points (:class:`sylva.PointCloud` or ``(n, 3)`` array).
    origins
        Scanner positions in the cloud's frame: one position for a single
        scan, ``(n_points, 3)`` with the position each point was measured
        from, or ``(n_scans, 3)`` when the cloud has a ``scan_attr``
        attribute holding each point's row. An array with one row per point
        is read as per-point positions whatever attributes the cloud has.
    qsm
        The model fitted to the points (:class:`QSM` or cylinder array).
    scan_attr
        Attribute naming each point's scan (as
        :func:`sylva.registration.merge_scans` adds).
    beam_diameter, beam_divergence
        Beam diameter at the exit (m) and full divergence angle (rad), both
        as the width holding one standard deviation either side of the axis.
        A specification given at 1/e2 of peak intensity is twice that width,
        so halve it. The defaults are near a RIEGL VZ-400i (7 mm and
        0.35 mrad at 1/e2).
    range_sigma
        Ranging noise on a surface square to the beam (m).
    max_incidence
        Greatest incidence angle (deg). Steeper angles take this one, and so
        do points off the model.
    max_distance
        Farthest a point may be from a cylinder's surface (m) to be read as
        lying on it.

    Returns
    -------
    dict
        Per point: ``cylinder`` (row of the cylinder it lies on, -1 off the
        model), ``radial`` and ``range`` (standard deviations across and
        along the beam, m), ``incidence`` (deg), ``normal`` (standard
        deviation along the surface normal, m) and ``mean`` (the geometric
        mean of ``radial`` and ``range``, m). Per cylinder: ``radius_sigma``
        (see :func:`radius_sigma`).

    Raises
    ------
    ValueError
        For origins that do not match the points, or a setting out of range.
    """
    xyz = _xyz(cloud)
    o, _ = _origins(cloud, origins, scan_attr)
    d = _core.qsm_beam_sigmas(xyz, o, _cylinders(qsm), beam_diameter, beam_divergence, range_sigma,
                              max_incidence, max_distance)
    d["mean"] = np.sqrt(d["radial"] * d["range"])
    return d


def radius_sigma(cloud, origins, qsm, **beam) -> np.ndarray:
    """Measurement uncertainty of each cylinder's radius (m).

    A circle fitted to the points of a cylinder is moved by each point's
    error along its surface normal. With the points weighted by the inverse of
    their normal variance from :func:`beam_sigma`, the covariance of the circle follows,
    and the radius uncertainty is the root of its radius term. Points all
    round the cylinder give about ``sigma / sqrt(n)``; points on one side
    give far more, because a wider circle further back fits a partial arc
    nearly as well.

    Parameters
    ----------
    cloud, origins, qsm
        As :func:`beam_sigma`.
    **beam
        Beam settings of :func:`beam_sigma`.

    Returns
    -------
    numpy.ndarray
        One value per cylinder; NaN for a cylinder with fewer than five
        points, one whose radius came from a prior (``n_points`` of 0), or
        one whose points are too close in angle to tell.

    Notes
    -----
    The value is the uncertainty of a circle fitted to these points, which
    is not exactly how the model's radius was reached (sections are fitted
    over a length of stem, and radii are smoothed along it). It holds the
    point noise only and treats the points as independent. On synthetic
    trees with known cylinders the true radius was within two of these
    values for 4 to 65 % of the fitted cylinders, not 95 %, while the
    values did order the cylinders by their error (rank correlation +0.42
    to +0.66): use it to rank cylinders, not as an error bar. Pass it to
    :func:`sylva.change.compare_qsms` as ``radius_sigma_a`` or
    ``radius_sigma_b``.
    """
    return beam_sigma(cloud, origins, qsm, **beam)["radius_sigma"]


def _metrics(qsm: QSM) -> dict:
    s = _core.qsm_summary(qsm.cylinders)
    out = {k: float(s[k]) for k in METRICS if k != "height"}
    c = qsm.cylinders
    if len(c):
        ends = c[:, 2] + c[:, 5] * c[:, 6]
        base = c[c[:, 8] < 0, 2]
        out["height"] = float(max(c[:, 2].max(), ends.max()) - (base.min() if len(base) else c[:, 2].min()))
    else:
        out["height"] = float("nan")
    return out


@dataclass
class QSMUncertainty:
    """How far a model moves when its points are redrawn (:func:`uncertainty`).

    Attributes
    ----------
    qsm
        The model of the points as measured.
    reference
        Its metrics: ``total_volume``, ``stem_volume``, ``branch_volume``
        (m3), ``total_length`` (m), ``dbh`` (m) and ``height`` (m).
    samples
        The same metrics over the refits, ``{name: (n,) array}``.
    radius_sd
        Standard deviation of each cylinder's radius over the refits that
        had a cylinder in its place (m); NaN with fewer than two. It ranks
        cylinders by how well their radius is pinned down and is not an
        error bar on the radius.
    found
        Share of the refits that had a cylinder in each cylinder's place.
        A cylinder found in few of them is not a stable part of the model.
    radius_sigma
        Uncertainty of each cylinder's radius worked out from its points
        without refitting (:func:`radius_sigma`).
    point_sigma
        Geometric mean of each point's uncertainty across and along the
        beam (m).
    """

    qsm: QSM
    reference: dict
    samples: dict
    radius_sd: np.ndarray
    found: np.ndarray
    radius_sigma: np.ndarray
    point_sigma: np.ndarray

    @property
    def n(self) -> int:
        """Number of refits."""
        return len(next(iter(self.samples.values())))

    @property
    def sd(self) -> dict:
        """Standard deviation of each metric over the refits."""
        return {k: float(np.std(v, ddof=1)) if len(v) > 1 else float("nan") for k, v in self.samples.items()}

    @property
    def relative_sd(self) -> dict:
        """Each standard deviation over the reference value."""
        return {k: (v / self.reference[k] if self.reference[k] else float("nan")) for k, v in self.sd.items()}

    @property
    def shift(self) -> dict:
        """Mean of each metric over the refits less the reference value.

        The redrawn clouds carry the measurement noise twice, so a shift
        shows which way noise pushes the metric.
        """
        return {k: float(np.mean(v)) - self.reference[k] for k, v in self.samples.items()}

    @property
    def sd_error(self) -> float:
        """Relative standard error of the standard deviations, ``1 / sqrt(2 (n - 1))``."""
        return float(1.0 / np.sqrt(2.0 * (self.n - 1))) if self.n > 1 else float("nan")

    def table(self) -> dict:
        """One row per metric, ready for ``pandas.DataFrame``.

        Returns
        -------
        dict
            ``metric``, ``reference``, ``mean``, ``sd``, ``relative_sd``.
        """
        names = list(self.samples)
        sd, rel = self.sd, self.relative_sd
        return {"metric": names, "reference": [self.reference[k] for k in names],
                "mean": [float(np.mean(self.samples[k])) for k in names], "sd": [sd[k] for k in names],
                "relative_sd": [rel[k] for k in names]}


def _basis(d: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Two unit vectors square to each unit vector of ``d`` and to each other."""
    seed = np.zeros_like(d)
    upright = np.abs(d[:, 2]) > 0.9
    seed[~upright, 2] = 1.0
    seed[upright, 0] = 1.0
    e1 = np.cross(d, seed)
    e1 /= np.linalg.norm(e1, axis=1, keepdims=True)
    return e1, np.cross(d, e1)


def uncertainty(cloud, origins, *, n: int = 25, qsm: QSM | None = None, scan_attr: str = "scan_id",
                beam_diameter: float = 0.0035, beam_divergence: float = 0.000175, range_sigma: float = 0.003,
                max_incidence: float = 80.0, max_distance: float = 0.05, registration_sigma: float = 0.0,
                tolerance: float = 0.05, max_angle: float = 45.0, seed: int = 0, weights=None,
                **build) -> QSMUncertainty:
    """Precision of a QSM by refitting it to redrawn clouds.

    Every point is moved by a draw from its own uncertainty
    (:func:`beam_sigma`, with incidence angles from the model of the points
    as measured), the model is built again, and this is repeated ``n``
    times. The spread of a metric over the refits is its uncertainty under
    the beam model (Verhoeven et al. 2026). Each cylinder of the first model
    is also looked for in every refit, which gives the spread of its radius
    and the share of refits that have it at all.

    Parameters
    ----------
    cloud
        The tree's points (wood only for a tree in leaf).
    origins
        Scanner positions, as :func:`beam_sigma`.
    n
        Number of refits. The standard deviations have a relative standard
        error of ``1 / sqrt(2 (n - 1))``: 14 % for 25 refits, 7 % for 100.
    qsm
        The model of ``cloud``, when it is already built with the same
        settings; built here otherwise.
    scan_attr
        Attribute naming each point's scan.
    beam_diameter, beam_divergence, range_sigma, max_incidence, max_distance
        Beam settings, as :func:`beam_sigma`.
    registration_sigma
        Standard deviation of each scan's registration (m, per axis). Each
        refit shifts every scan as a whole by a draw from it. Zero leaves
        registration out.
    tolerance, max_angle
        A refit has a cylinder in the place of one of the first model when
        an axis of it passes within ``tolerance`` (m) or the cylinder's
        radius, whichever is larger, of the cylinder's middle, at no more
        than ``max_angle`` (deg) to its axis.
    seed
        Seed of the draws.
    weights
        Per-point wood weights, passed to every :func:`build_qsm`.
    **build
        Settings of :func:`build_qsm`, the same for every fit.

    Returns
    -------
    QSMUncertainty

    Raises
    ------
    ValueError
        For fewer than two refits, origins that do not match the points, or
        a setting out of range.

    Notes
    -----
    This is precision, not accuracy: a model can be repeatable and wrong.
    The redrawn clouds add noise to points that already carry it, so the
    spread is somewhat too wide, and their mean is shifted from the model of
    the points as measured (:attr:`QSMUncertainty.shift`). Points are moved
    independently of each other. The cost is ``n`` model fits.

    Examples
    --------
    >>> u = qsm.uncertainty(tree, scanner_positions, n=25, registration_sigma=0.005)
    >>> u.sd["total_volume"], u.relative_sd["dbh"]
    >>> unstable = u.found < 0.5
    """
    if isinstance(n, bool) or int(n) != n or n < 2:
        raise ValueError(f"n must be a whole number of at least 2, got {n!r}")
    if not (registration_sigma >= 0.0 and np.isfinite(registration_sigma)):
        raise ValueError(f"registration_sigma must be zero or positive, got {registration_sigma}")
    xyz = _xyz(cloud)
    o, scan = _origins(cloud, origins, scan_attr)
    base = cloud if isinstance(cloud, PointCloud) else PointCloud(xyz)
    reference = qsm if qsm is not None else build_qsm(base, weights=weights, **build)
    sig = beam_sigma(xyz, o, reference, beam_diameter=beam_diameter, beam_divergence=beam_divergence,
                     range_sigma=range_sigma, max_incidence=max_incidence, max_distance=max_distance)
    beam = xyz - o
    reach = np.linalg.norm(beam, axis=1, keepdims=True)
    d = np.divide(beam, reach, out=np.tile([0.0, 0.0, 1.0], (len(xyz), 1)), where=reach > 0)
    e1, e2 = _basis(d)
    n_scans = int(scan.max()) + 1 if len(scan) else 0

    rng = np.random.default_rng(seed)
    ref_rows = np.ascontiguousarray(reference.cylinders, dtype=float)
    samples = {k: np.empty(int(n)) for k in METRICS}
    radii = np.full((int(n), len(ref_rows)), np.nan)
    for i in range(int(n)):
        moved = (xyz + d * (rng.standard_normal(len(xyz)) * sig["range"])[:, None]
                 + e1 * (rng.standard_normal(len(xyz)) * sig["radial"])[:, None]
                 + e2 * (rng.standard_normal(len(xyz)) * sig["radial"])[:, None])
        if registration_sigma > 0.0:
            moved += (rng.standard_normal((n_scans, 3)) * registration_sigma)[scan]
        model = build_qsm(PointCloud(moved), weights=weights, **build)
        for k, v in _metrics(model).items():
            samples[k][i] = v
        if len(ref_rows) and len(model):
            radii[i] = _core.qsm_matched_radii(ref_rows, np.ascontiguousarray(model.cylinders, dtype=float),
                                               tolerance, max_angle)
    have = np.isfinite(radii)
    count = have.sum(axis=0)
    mean = np.where(have, radii, 0.0).sum(axis=0) / np.maximum(count, 1)
    var = (np.where(have, radii - mean, 0.0) ** 2).sum(axis=0) / np.maximum(count - 1, 1)
    radius_sd = np.where(count >= 2, np.sqrt(var), np.nan)
    return QSMUncertainty(qsm=reference, reference=_metrics(reference), samples=samples, radius_sd=radius_sd,
                          found=count / float(n), radius_sigma=sig["radius_sigma"], point_sigma=sig["mean"])
