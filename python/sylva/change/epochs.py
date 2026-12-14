# Sylva: LiDAR processing for forest ecology and remote sensing research.
# Copyright (C) 2026 Tim Devereux, The University of Queensland.
# Free software under the GNU General Public License v3.0 or later;
# see the LICENSE file. There is no warranty, to the extent permitted by law.
"""Two epochs in one frame, and a record of how each was processed."""

from __future__ import annotations

import dataclasses
import datetime
import json
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .. import _core
from ..coreg.pipeline import CoregConfig, PairResult, ScanFeatures, prepare_scan, register_pair
from ..coreg.pipeline.scan import _read_scan
from ..coreg.transforms import transform_points
from ..pointcloud import PointCloud

__all__ = ["EpochAlignment", "align_epochs", "StemMapWarning", "Provenance", "ProvenanceWarning",
           "provenance"]

_STABLE = {"stems+ground": (True, True), "stems": (True, False), "ground": (False, True)}


class StemMapWarning(UserWarning):
    """An epoch's stems are mostly not trunks, or too few of them matched."""


@dataclass
class EpochAlignment:
    """Result of :func:`align_epochs`: the later epoch in the frame of the
    earlier one, and how well that is known.

    Attributes
    ----------
    transform
        ``(4, 4)`` transform taking the new epoch onto the reference.
    registration_sigma
        One-sigma uncertainty (m) of where a point of the new epoch lands,
        as the RMS over the reference stems (or ``evaluate``) of the 3-D
        displacement uncertainty that the covariance implies; NaN if a
        direction is not constrained (stems alone leave z free).
    sigma_horizontal, sigma_vertical
        Its horizontal and vertical parts. The vertical part is what moves
        stem slices along the stem when increments are measured.
    sigma_xyz
        One-sigma uncertainty of x, y, z at ``centre``.
    covariance
        ``(6, 6)`` covariance of a small rotation (rad, about x, y, z through
        ``centre``) and a translation (m).
    centre
        Point the parameters are expressed about.
    stem_pairs
        ``(n, 2)`` indices of the matched stems in the two stem maps
        (``reference.stem_map``, ``new.stem_map``).
    stem_residuals
        ``(n, 2)`` horizontal residual (m) of each matched stem after
        alignment.
    ground_residuals
        Height (m) of each terrain sample of the new epoch above the
        reference terrain after alignment.
    stem_sigma, ground_sigma
        Robust spread (m) of one stem residual component and of one terrain
        residual: the precision of a single stable feature.
    coarse
        The coregistration pair that gave the starting transform (``None``
        when ``initial`` was given).
    reference, new
        The prepared epochs (:class:`sylva.coreg.ScanFeatures`).
    stable
        The features used.
    settings
        The settings of the call, for :func:`provenance`.
    stems_held
        Stems were asked for but fewer than ``min_stems`` matched, so x, y
        and the rotation about z were left at the starting transform
        (``sigma_horizontal`` is then NaN).
    n_trunks
        Stems of the reference and of the new epoch that were offered for
        matching, after those that are not trunks were left out.
    """

    transform: np.ndarray
    registration_sigma: float
    sigma_horizontal: float
    sigma_vertical: float
    sigma_xyz: np.ndarray
    covariance: np.ndarray
    centre: np.ndarray
    stem_pairs: np.ndarray
    stem_residuals: np.ndarray
    ground_residuals: np.ndarray
    stem_sigma: float
    ground_sigma: float
    coarse: PairResult | None = None
    reference: ScanFeatures | None = None
    new: ScanFeatures | None = None
    stable: str = "stems+ground"
    settings: dict = field(default_factory=dict)
    stems_held: bool = False
    n_trunks: tuple[int, int] = (0, 0)

    @property
    def n_stems(self) -> int:
        """Stems matched between the epochs."""
        return len(self.stem_pairs)

    def apply(self, cloud: PointCloud) -> PointCloud:
        """The new epoch's cloud moved into the reference frame.

        Parameters
        ----------
        cloud
            A cloud in the new epoch's frame.

        Returns
        -------
        PointCloud
        """
        return cloud.transform(self.transform)

    def report(self) -> str:
        """Plain-text summary for a log or a QC record."""
        lines = [
            f"Epoch alignment on {self.stable}",
            f"  stems matched     {self.n_stems}  (residual sigma {1000 * self.stem_sigma:.1f} mm per axis)"
            + ("; too few: x, y and heading held at the start" if self.stems_held else ""),
            f"  terrain samples   {len(self.ground_residuals)}  (residual sigma {1000 * self.ground_sigma:.1f} mm)",
            f"  registration sigma {1000 * self.registration_sigma:.1f} mm "
            f"(horizontal {1000 * self.sigma_horizontal:.1f}, vertical {1000 * self.sigma_vertical:.1f})",
        ]
        if self.coarse is not None:
            lines.append(f"  coarse: {self.coarse.summary()}")
        return "\n".join(lines)


def _features(epoch, config: CoregConfig, name: str) -> ScanFeatures:
    if isinstance(epoch, ScanFeatures):
        return epoch
    if isinstance(epoch, (str, Path)):
        # Read here, not in the core, so the points of each terrain cell can
        # be counted; the scanner at the origin, as for any scan file.
        points, _ = _read_scan(Path(epoch), config)
        scan = prepare_scan(points, config, name=Path(epoch).stem, origin=(0.0, 0.0, 0.0))
        scan.source = Path(epoch)
        return scan
    return prepare_scan(epoch, config, name=name)


def _cell_centres(g) -> tuple[np.ndarray, np.ndarray]:
    """x of every column and y of every row, as the terrain is sampled."""
    ny, nx = g.elevation.shape
    return g.origin[0] + np.arange(nx) * g.cell_size, g.origin[1] + np.arange(ny) * g.cell_size


def _plot_centre(scan: ScanFeatures) -> np.ndarray:
    """Median horizontal position of an epoch's points: of all of them where
    its terrain model counted them, else of its ICP subsample."""
    g = scan.ground
    if g is not None and g.counts is not None and g.counts.sum() > 0:
        x, y = _cell_centres(g)

        def median(values, weights):
            c = np.cumsum(weights)
            return float(values[np.searchsorted(c, 0.5 * c[-1])])

        return np.array([median(x, g.counts.sum(axis=0)), median(y, g.counts.sum(axis=1))])
    return np.median(np.asarray(scan.icp_points, dtype=float).reshape(-1, 3)[:, :2], axis=0)


def _well_sampled(scan: ScanFeatures, min_points: int, centre=None,
                  radius: float | None = None) -> np.ndarray | None:
    """Observed terrain cells holding at least ``min_points`` points and, if
    asked, within ``radius`` of ``centre``."""
    g = scan.ground
    if g is None:
        return None
    mask = np.array(g.observed, dtype=bool)
    if min_points > 1 and g.counts is not None:
        mask &= g.counts >= min_points
    if radius is not None:
        x, y = _cell_centres(g)
        mask &= np.hypot(x[None, :] - centre[0], y[:, None] - centre[1]) <= radius
    return mask


def _ground(scan: ScanFeatures, mask: np.ndarray | None = None):
    g = scan.ground
    if g is None:
        return None
    observed = g.observed if mask is None else mask
    return (np.ascontiguousarray(g.elevation, dtype=float), float(g.origin[0]), float(g.origin[1]),
            float(g.cell_size), np.ascontiguousarray(observed, dtype=bool))


def _stems(scan: ScanFeatures, min_height: float | None = None, weighted: bool = False):
    """The stems offered for matching: ``(n, 4)`` rows of x, y, z and DBH,
    their weights and their indices in the stem map. Stems whose returns stop
    below ``min_height`` (and, when weighted, those of weight 0) are left
    out, so that they cannot take a trunk's match."""
    stems = list(scan.stem_map)
    top = np.array([s.trunk_height for s in stems], dtype=float)
    ok = np.ones(len(stems), dtype=bool)
    if min_height is not None:
        ok &= ~(np.isfinite(top) & (top < min_height))
    w = np.ones(len(stems))
    if weighted:
        w = np.array([s.trunk_weight(None) for s in stems], dtype=float)
        ok &= w > 0
    keep = np.flatnonzero(ok)
    rows = np.array([[stems[k].x, stems[k].y, stems[k].z, stems[k].dbh] for k in keep], dtype=float)
    # Relative weights, mean 1: they say which stems to believe, not how
    # well the stems as a whole are known.
    weights = w[keep] / w[keep].mean() if weighted and len(keep) else np.ones(len(keep))
    return rows.reshape(-1, 4), weights, keep


def _warn_if_cluttered(scan: ScanFeatures, label: str, min_height: float | None) -> None:
    c = scan.stem_map.clutter(6.0 if min_height is None else min_height)
    if not c["cluttered"]:
        return
    short = ""
    if c["short"] == c["short"]:
        short = f", {100 * c['short']:.0f} % with no returns above them"
    warnings.warn(
        f"the stem map of the {label} epoch looks like understorey, not trunks: of {c['n']} "
        f"stems {100 * c['marginal']:.0f} % span the fewest slices allowed and "
        f"{100 * c['leaning']:.0f} % lean over 10 degrees{short}. Raise min_slices and "
        "min_coverage of "
        "CoregConfig.stems, or align on the ground alone", StemMapWarning, stacklevel=3)


def align_epochs(ref, new, stable: str = "stems+ground", config: CoregConfig | None = None,
                 initial: np.ndarray | None = None, stem_tolerance: float = 0.3,
                 dbh_tolerance: float = 0.35, ground_spacing: float = 1.0, ground_block: float = 5.0,
                 stem_floor: float = 0.002, ground_floor: float = 0.005, huber: float = 2.0,
                 iterations: int = 30, evaluate=None, ground_radius: float | None = 30.0,
                 ground_centre=None, ground_min_points: int = 10, min_stems: int = 3,
                 min_stem_height: float | None = 6.0,
                 stem_weights: bool = False) -> EpochAlignment:
    """Align a later epoch onto an earlier one on features that do not change.

    Between surveys crowns grow, lose limbs and move in the wind, so a
    registration over all points is pulled by the change it should reveal.
    Here a coarse transform comes from :func:`sylva.coreg.register_pair`
    (a global stem-map match refined by ICP), and is then refined on the
    stable features only: the horizontal position of every stem matched in
    both epochs (a stem thickens, its axis stays put) and the height of the
    new terrain above the reference terrain. Robust Gauss-Newton with Huber
    (1964) weights, each feature type weighted by its own spread, gives the
    transform and the covariance of its six parameters, from which
    ``registration_sigma`` follows.

    Parameters
    ----------
    ref, new
        The two epochs: :class:`~sylva.PointCloud`, ``(n, 3)`` arrays, file
        paths, or scans already prepared with :func:`sylva.coreg.prepare_scan`.
        For a multi-scan project, pass its registered, merged cloud
        (:func:`sylva.coreg.merge_clouds`).
    stable
        ``"stems+ground"`` (default), ``"stems"`` (x, y and rotation about
        z only; z and the tilts stay at the coarse transform's) or
        ``"ground"`` (z and the tilts only).
    config
        Settings of the coarse coregistration and of the stem maps and
        terrain models.
    initial
        ``(4, 4)`` starting transform (new onto reference); skips the coarse
        coregistration.
    stem_tolerance
        Farthest (m) a stem may lie from its match under the current
        transform to count as stable.
    dbh_tolerance
        Largest relative DBH difference of a stable stem pair.
    ground_spacing
        Spacing (m) of the terrain samples.
    ground_block
        Terrain errors are taken as correlated within blocks of this side
        (m): all terrain samples together weigh as much as one independent
        sample per block, so the smooth, spatially coherent errors of a
        terrain model do not pass for precision.
    stem_floor, ground_floor
        Smallest error (m) assumed for one stem position (per axis) and one
        terrain sample. No bark surface or terrain model is known better,
        whatever the residuals of an unusually clean plot suggest; on
        synthetic plots without these floors the alignment error exceeded
        its sigma.
    huber
        Residuals beyond this many robust standard deviations are
        down-weighted.
    iterations
        Most Gauss-Newton iterations.
    evaluate
        ``(n, 3)`` points (reference frame) over which
        ``registration_sigma`` is summarised; the reference stems if None.
    ground_radius
        Terrain further than this (m) from ``ground_centre`` is left out.
        Beyond the scan positions a cloud still has returns, but ever fewer
        of them reach the ground, and what the terrain model follows there
        is the understorey: on a plot scanned from 14 positions in one epoch
        and 7 in the other, the two terrain models agreed to 1 cm within
        30 m of the centre and differed by 15 cm at 45 to 60 m and by 0.5 m
        at 60 to 80 m, which lowered the later epoch by 18 cm. None for no
        limit.
    ground_centre
        ``(x, y)`` in the reference frame that ``ground_radius`` is measured
        from; the median horizontal position of the reference epoch's points
        if None, which lies near the middle of a plot scanned from within.
    ground_min_points
        Fewest points a terrain cell must hold, in either epoch, to be
        compared. Counted over the whole cloud, so it depends on how the
        cloud was thinned: a 0.5 m cell of bare ground in a cloud thinned
        to 2 cm holds about 600. Applied where the points were counted
        (:attr:`sylva.coreg.GroundModel.counts`): epochs given as clouds,
        arrays or paths, and scans prepared from points.
    min_stems
        Fewest matched stems that may move the epoch horizontally. With
        fewer, x, y and the rotation about z stay at the starting transform,
        the terrain alone is refined, and a :class:`StemMapWarning` says so:
        one or two stems fix neither a position nor a heading, and left
        free the terrain's slope slides the epoch sideways (by 0.3 m on a
        plot where no stem matched).
    min_stem_height
        A stem counts as a trunk only when its surface is followed up to
        at least this height above ground (m): slab by slab above the
        reference height, a circle of about its radius, empty inside, where
        the stem is expected (:func:`sylva.coreg.stem_bark_heights`,
        :attr:`sylva.coreg.Stem.trunk_height`). Circles fitted to shrubs and
        clumps of foliage show no such surface; they are left out before
        matching, so they cannot take a trunk's partner. Applied where the
        height was measured (as for ``ground_min_points``); None keeps every
        stem.
    stem_weights
        Weight each matched pair by its two stems' quality and uprightness
        (:meth:`sylva.coreg.Stem.trunk_weight`, scaled to a mean of 1), so
        that a trunk followed over many slices counts for more than a
        marginal fit. Off by default: on a plot of clean trunks it changed
        the alignment by under a millimetre, and where most stems were
        understorey it concentrated the fit on a handful of them and did
        worse than equal weights.

    Returns
    -------
    EpochAlignment

    Raises
    ------
    ValueError
        If ``stable`` is unknown, or the features do not constrain the
        alignment (fewer than ``min_stems`` stems matched and no shared
        terrain), or no terrain cell passes ``ground_radius`` and
        ``ground_min_points``.

    Warns
    -----
    StemMapWarning
        When an epoch's stem map looks like understorey rather than trunks
        (:meth:`sylva.coreg.StemMap.clutter`), and when fewer than
        ``min_stems`` stems matched and the horizontal was held.

    Notes
    -----
    ``registration_sigma`` is the uncertainty of the transform, not the
    residual of one feature: a stem-map residual of 5 mm over 15 stems
    constrains the translation to about 5 / sqrt(15) mm. Stem errors are
    taken as independent, terrain errors as shared within ``ground_block``.
    A bias common to all stems or to the whole terrain of one epoch (a
    different terrain filter, say) is not visible in the residuals and not
    included.

    Examples
    --------
    >>> ep = synthetic.forest_epochs(seed=1)
    >>> al = change.align_epochs(*ep.clouds)
    >>> new_in_ref = al.apply(ep.clouds[1])
    >>> al.registration_sigma
    """
    if stable not in _STABLE:
        raise ValueError(f"stable must be one of {sorted(_STABLE)}, got {stable!r}")
    use_stems, use_ground = _STABLE[stable]
    if ground_radius is not None and not ground_radius > 0:
        raise ValueError(f"ground_radius must be positive or None, got {ground_radius!r}")
    if ground_min_points < 1:
        raise ValueError(f"ground_min_points must be at least 1, got {ground_min_points!r}")
    if min_stems < 1:
        raise ValueError(f"min_stems must be at least 1, got {min_stems!r}")
    if min_stem_height is not None and not min_stem_height >= 0:
        raise ValueError(f"min_stem_height must be >= 0 or None, got {min_stem_height!r}")
    cfg = config or CoregConfig(verbose=False)
    fa = _features(ref, cfg, "reference")
    fb = _features(new, cfg, "new")
    if not fa.usable or not fb.usable:
        raise ValueError(f"an epoch is unusable: {fa.error or fb.error}")
    coarse = None
    if initial is None:
        coarse = register_pair(fb, fa, cfg, i=1, j=0)
        if not coarse.success:
            warnings.warn(f"the coarse coregistration was not accepted ({coarse.reason}); "
                          "refining its transform anyway", stacklevel=2)
        start = coarse.transform
    else:
        start = np.asarray(initial, dtype=float)
        if start.shape != (4, 4):
            raise ValueError(f"initial must be a (4, 4) matrix, got shape {start.shape}")
    ev = np.zeros((0, 3)) if evaluate is None else np.asarray(evaluate, dtype=float).reshape(-1, 3)
    # Terrain is compared where both epochs sampled it well: the reference
    # cells within the radius (a sample of the new epoch needs one under it),
    # and in both epochs the cells holding enough points.
    if ground_centre is None:
        centre_xy = _plot_centre(fa)
    else:
        centre_xy = np.asarray(ground_centre, dtype=float).reshape(-1)
        if centre_xy.shape != (2,):
            raise ValueError(f"ground_centre must be (x, y), got {ground_centre!r}")
    min_points = int(ground_min_points)
    mask_a = _well_sampled(fa, min_points, centre_xy, ground_radius)
    mask_b = _well_sampled(fb, min_points)
    if use_ground and mask_a is not None and mask_b is not None:
        if min_points > 1 and (fa.ground.counts is None or fb.ground.counts is None):
            warnings.warn("ground_min_points is not applied to an epoch whose terrain model has "
                          "no point counts (a scan prepared from a file); pass the cloud, or "
                          "its path", stacklevel=2)
        if not mask_a.any() or not mask_b.any():
            raise ValueError("no terrain cell passes ground_radius and ground_min_points "
                             f"(reference {int(mask_a.sum())} cells, new {int(mask_b.sum())}); "
                             "raise ground_radius, lower ground_min_points or set ground_centre")
    if use_stems:
        _warn_if_cluttered(fa, "reference", min_stem_height)
        _warn_if_cluttered(fb, "new", min_stem_height)
    stems_a, weights_a, index_a = _stems(fa, min_stem_height, stem_weights)
    stems_b, weights_b, index_b = _stems(fb, min_stem_height, stem_weights)
    d = _core.change_align_on_stable(stems_a, stems_b,
                                     _ground(fa, mask_a), _ground(fb, mask_b),
                                     np.ascontiguousarray(start, dtype=float), np.ascontiguousarray(ev),
                                     use_stems, use_ground, float(stem_tolerance), float(dbh_tolerance),
                                     float(ground_spacing), float(ground_block), float(stem_floor),
                                     float(ground_floor), float(huber), int(iterations),
                                     int(min_stems), [float(v) for v in weights_a],
                                     [float(v) for v in weights_b])
    pairs = np.asarray(d["stem_pairs"], dtype=np.int64).reshape(-1, 2)
    pairs = np.column_stack([index_a[pairs[:, 0]], index_b[pairs[:, 1]]]).astype(np.int64)
    if d["stems_held"]:
        warnings.warn(f"only {len(pairs)} stems matched (of {len(stems_a)} and {len(stems_b)} "
                      f"trunks; min_stems is {min_stems}): x, y and the rotation about z were left "
                      "at the starting transform and only the terrain was refined",
                      StemMapWarning, stacklevel=2)
    settings = {"stable": stable, "stem_tolerance": stem_tolerance, "dbh_tolerance": dbh_tolerance,
                "ground_spacing": ground_spacing, "ground_block": ground_block, "stem_floor": stem_floor, "ground_floor": ground_floor,
                "huber": huber, "iterations": iterations,
                "ground_radius": ground_radius, "ground_centre": [float(v) for v in centre_xy],
                "ground_min_points": min_points, "min_stems": min_stems,
                "min_stem_height": min_stem_height, "stem_weights": stem_weights,
                "coreg": dataclasses.asdict(cfg)}
    return EpochAlignment(
        transform=d["transform"], registration_sigma=d["registration_sigma"],
        sigma_horizontal=d["sigma_horizontal"], sigma_vertical=d["sigma_vertical"],
        sigma_xyz=np.asarray(d["sigma_xyz"]), covariance=d["covariance"], centre=np.asarray(d["centre"]),
        stem_pairs=pairs, stem_residuals=d["stem_residuals"],
        ground_residuals=d["ground_residuals"], stem_sigma=d["stem_sigma"], ground_sigma=d["ground_sigma"],
        coarse=coarse, reference=fa, new=fb, stable=stable, settings=settings,
        stems_held=bool(d["stems_held"]), n_trunks=(len(stems_a), len(stems_b)))


def _transform_xy(transform, xy, z=0.0) -> np.ndarray:
    """``(n, 2)`` horizontal positions moved by a rigid transform.

    ``z`` is the elevation (m) of each position in its own frame, one value
    or one per position. A transform with a tilt moves a point sideways by
    the tilt times its elevation, so the elevation matters wherever the
    frame's origin is far below or above the points."""
    xy = np.asarray(xy, dtype=float).reshape(-1, 2)
    if len(xy) == 0:
        return xy.copy()
    pts = np.column_stack([xy, np.broadcast_to(np.asarray(z, dtype=float), (len(xy),))])
    return transform_points(np.asarray(transform, dtype=float), pts)[:, :2]


# ------------------------------------------------------------------ provenance


class ProvenanceWarning(UserWarning):
    """Two epochs were processed with different software or settings."""


def _plain(value):
    """A JSON-ready copy of ``value`` (dataclasses, NumPy, paths)."""
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return _plain(dataclasses.asdict(value))
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, np.ndarray):
        return _plain(value.tolist())
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    return repr(value)


@dataclass
class Provenance:
    """Result of :func:`provenance`.

    Attributes
    ----------
    records
        One per epoch: ``sylva_version``, ``settings`` and whatever else was
        recorded (``created``, ``info``).
    differences
        ``(setting, value in the first epoch, value in the other)`` for every
        setting that differs, with dotted keys (``settings.detect_stems.min_slices``)
        and values as text (None where an epoch lacks the setting). With more
        than two epochs, each is compared with the first and the key is
        prefixed ``epoch <k>:``.
    """

    records: list[dict]
    differences: list[tuple]

    @property
    def consistent(self) -> bool:
        """Were all epochs processed with the same version and settings?"""
        return not self.differences

    def to_json(self) -> str:
        """The records as JSON text, to store beside each epoch's products."""
        return json.dumps(self.records, indent=2)


def _record(epoch) -> dict:
    if isinstance(epoch, dict) and "sylva_version" in epoch and "settings" in epoch:
        return _plain(epoch)
    from .. import __version__

    return {"sylva_version": __version__,
            "created": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
            "settings": _plain(epoch if epoch is not None else {})}


def provenance(*epochs, warn: bool = True, rtol: float = 1e-9, ignore=("created", "info")) -> Provenance:
    """Record how each epoch was processed, and compare the epochs.

    A difference between two epochs is change only if both were measured the
    same way: another stem-detection setting, voxel size or Sylva version can
    move a DBH or a profile by more than a year's growth. Record each epoch
    when it is processed (``provenance(settings).records[0]``, stored with
    its products), then compare the records of the epochs to be compared.

    Parameters
    ----------
    *epochs
        Per epoch, the settings it was processed with (a dict, possibly
        nested, or a dataclass such as :class:`sylva.coreg.CoregConfig`; the
        ``settings`` of this module's results can be included), or a record
        made earlier by this function.
    warn
        Emit a :class:`ProvenanceWarning` when the epochs differ.
    rtol
        Numbers within this relative tolerance count as equal.
    ignore
        Top-level record keys left out of the comparison.

    Returns
    -------
    Provenance

    Examples
    --------
    >>> rec_a = change.provenance({"detect_stems": {"min_slices": 3}}).records[0]
    >>> rec_b = change.provenance({"detect_stems": {"min_slices": 4}}).records[0]
    >>> change.provenance(rec_a, rec_b).differences   # warns
    [('settings.detect_stems.min_slices', '3', '4')]
    """
    if not epochs:
        raise ValueError("provenance needs at least one epoch")
    records = [_record(e) for e in epochs]

    def compared(r):
        return json.dumps({k: v for k, v in r.items() if k not in ignore})

    diffs: list[tuple] = []
    for k, r in enumerate(records[1:], start=1):
        found = _core.change_provenance_differences(compared(records[0]), compared(r), float(rtol))
        prefix = "" if len(records) == 2 else f"epoch {k}: "
        diffs.extend((prefix + key, a, b) for key, a, b in found)
    if warn and diffs:
        shown = "; ".join(f"{k}: {a} vs {b}" for k, a, b in diffs[:5])
        more = f" (and {len(diffs) - 5} more)" if len(diffs) > 5 else ""
        warnings.warn(f"the epochs were processed differently: {shown}{more}", ProvenanceWarning, stacklevel=2)
    return Provenance(records, diffs)
