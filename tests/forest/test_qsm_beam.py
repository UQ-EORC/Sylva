"""sylva.qsm.beam: precision of a QSM from the beam that measured its points.

The tree is a tapered stem with two limbs, seen by each scanner on the side
that faces it, so the scanner of every point is known."""

import numpy as np
import pytest

from sylva import PointCloud, change, qsm

THREE = [(6 * np.cos(a), 6 * np.sin(a), 1.5) for a in np.radians([30, 150, 270])]


def _tube(rng, start, axis, length, r0, r1, rho=20000):
    a = np.asarray(axis, float)
    a /= np.linalg.norm(a)
    u = np.cross(a, [0, 0, 1.0] if abs(a[2]) < 0.9 else [1.0, 0, 0])
    u /= np.linalg.norm(u)
    v = np.cross(a, u)
    n = int(rho * np.pi * (r0 + r1) * length)
    s, t = rng.uniform(0, length, n), rng.uniform(0, 2 * np.pi, n)
    normal = np.cos(t)[:, None] * u + np.sin(t)[:, None] * v
    return np.asarray(start) + s[:, None] * a + (r0 + (r1 - r0) * s / length)[:, None] * normal, normal


def _tree(scanners, seed=0, noise=0.003, dr=0.0):
    """Points and the scanner position of each, with ranging noise along the beam."""
    rng = np.random.default_rng(seed)
    parts = [_tube(rng, (0, 0, 0), (0, 0, 1), 8.0, 0.12 + dr, 0.04 + dr),
             _tube(rng, (0, 0, 4), (1, 0, 0.6), 2.5, 0.04, 0.015),
             _tube(rng, (0, 0, 5.5), (-0.5, 1, 0.7), 2.0, 0.035, 0.012)]
    p, normal = np.vstack([x[0] for x in parts]), np.vstack([x[1] for x in parts])
    xyz, origins, scan = [], [], []
    for k, o in enumerate(np.asarray(scanners, float)):
        seen = (((o - p) * normal).sum(1) > 0) & (rng.uniform(size=len(p)) < 1.0 / len(scanners))
        q = p[seen]
        d = (q - o) / np.linalg.norm(q - o, axis=1, keepdims=True)
        xyz.append(q + d * rng.normal(0, noise, len(q))[:, None])
        origins.append(np.tile(o, (len(q), 1)))
        scan.append(np.full(len(q), k, np.int32))
    return np.vstack(xyz), np.vstack(origins), np.concatenate(scan)


@pytest.fixture(scope="module")
def scanned():
    xyz, origins, scan = _tree(THREE)
    return xyz, origins, scan, qsm.build_qsm(PointCloud(xyz), base_xy=(0, 0))


def test_point_sigmas_follow_the_beam_model(scanned):
    xyz, origins, _, model = scanned
    s = qsm.beam_sigma(xyz, origins, model)
    rng_ = np.linalg.norm(xyz - origins, axis=1)
    assert np.allclose(s["radial"], 0.5 * (0.0035 + rng_ * np.tan(0.000175)))
    assert np.allclose(s["range"], 0.003 + s["radial"] * np.tan(np.radians(s["incidence"])))
    assert np.allclose(s["mean"], np.sqrt(s["radial"] * s["range"]))
    assert s["incidence"].max() <= 80.0 + 1e-9 and s["incidence"].min() >= 0.0
    assert (s["cylinder"] >= 0).mean() > 0.99
    # A wider beam is a wider uncertainty, everywhere.
    wide = qsm.beam_sigma(xyz, origins, model, beam_divergence=0.001)
    assert (wide["radial"] > s["radial"]).all() and (wide["normal"] > s["normal"]).all()
    # Points off the model take the greatest angle.
    off = qsm.beam_sigma(xyz + [3.0, 0, 0], origins, model, max_incidence=70.0)
    assert (off["cylinder"] == -1).all() and np.allclose(off["incidence"], 70.0)
    assert np.isnan(off["radius_sigma"]).all()


def test_origins_per_point_per_scan_or_single(scanned):
    xyz, origins, scan, model = scanned
    per_point = qsm.radius_sigma(xyz, origins, model)
    per_scan = qsm.radius_sigma(PointCloud(xyz, {"scan_id": scan}), np.array(THREE), model)
    named = qsm.radius_sigma(PointCloud(xyz, {"position": scan}), np.array(THREE), model, scan_attr="position")
    assert np.array_equal(per_point, per_scan, equal_nan=True) and np.array_equal(per_point, named, equal_nan=True)
    # A row per point is per-point positions, even on a cloud that names its scans.
    both = qsm.radius_sigma(PointCloud(xyz, {"scan_id": scan}), origins, model)
    assert np.array_equal(per_point, both, equal_nan=True)
    one = qsm.beam_sigma(xyz, THREE[0], model)
    assert np.allclose(one["radial"], 0.5 * (0.0035 + np.linalg.norm(xyz - THREE[0], axis=1) * np.tan(0.000175)))
    with pytest.raises(ValueError, match="no 'scan_id' attribute"):
        qsm.beam_sigma(xyz, np.array(THREE), model)
    with pytest.raises(ValueError, match="origins has 3 rows"):
        qsm.beam_sigma(PointCloud(xyz, {"scan_id": scan + 1}), np.array(THREE), model)
    with pytest.raises(ValueError, match="max_incidence"):
        qsm.beam_sigma(xyz, origins, model, max_incidence=95.0)
    with pytest.raises(ValueError, match="beam_diameter"):
        qsm.beam_sigma(xyz, origins, model, beam_diameter=-1.0)
    with pytest.raises(ValueError, match=r"\(n, 12\)"):
        qsm.beam_sigma(xyz, origins, np.zeros((2, 5)))


def test_radius_sigma_is_wider_from_one_side_and_for_prior_radii(scanned):
    xyz, origins, _, model = scanned
    stem = model.cylinders[:, 9] == 0
    all_round = qsm.radius_sigma(xyz, origins, model)
    assert np.isfinite(all_round[stem]).mean() > 0.9
    assert 0.00005 < np.nanmedian(all_round[stem]) < 0.0005
    assert np.nanmedian(all_round[~stem]) > np.nanmedian(all_round[stem])
    x1, o1, _ = _tree(THREE[:1])
    m1 = qsm.build_qsm(PointCloud(x1), base_xy=(0, 0))
    one_side = qsm.radius_sigma(x1, o1, m1)
    assert np.nanmedian(one_side[m1.cylinders[:, 9] == 0]) > 1.5 * np.nanmedian(all_round[stem])
    # A radius that came from a prior has no measurement uncertainty to give.
    prior = model.cylinders.copy()
    prior[:10, 11] = 0
    assert np.isnan(qsm.radius_sigma(xyz, origins, prior)[:10]).all()


def test_refits_give_the_spread_and_agree_with_the_radius_sigma(scanned):
    xyz, origins, _, model = scanned
    u = qsm.uncertainty(PointCloud(xyz), origins, n=12, qsm=model, base_xy=(0, 0))
    assert u.n == 12 and set(u.samples) == {"total_volume", "stem_volume", "branch_volume", "total_length", "dbh", "height"}
    assert u.reference["total_volume"] == pytest.approx(model.total_volume)
    assert u.reference["dbh"] == pytest.approx(model.dbh)
    assert u.reference["height"] == pytest.approx(8.0, abs=0.2)
    # Three scans all round at 6 m: the beam moves the volume by well under 1 %.
    assert 0.0 < u.relative_sd["total_volume"] < 0.01
    assert u.relative_sd["branch_volume"] > u.relative_sd["stem_volume"]
    assert u.sd_error == pytest.approx(1 / np.sqrt(22))
    stem = model.cylinders[:, 9] == 0
    assert (u.found[stem] == 1).mean() > 0.9
    # The spread of the stem radii over the refits is the radius uncertainty
    # worked out from the points, to within the scatter of 12 draws.
    ratio = np.nanmedian(u.radius_sd[stem]) / np.nanmedian(u.radius_sigma[stem])
    assert 0.5 < ratio < 2.0, ratio
    t = u.table()
    assert t["metric"] == list(u.samples) and len(t["sd"]) == 6
    assert t["mean"][0] - t["reference"][0] == pytest.approx(u.shift["total_volume"])
    # Same seed, same draws; the model is built here when none is given.
    again = qsm.uncertainty(xyz, origins, n=3, base_xy=(0, 0), seed=5)
    twice = qsm.uncertainty(xyz, origins, n=3, base_xy=(0, 0), seed=5)
    assert np.array_equal(again.samples["total_volume"], twice.samples["total_volume"])
    assert np.array_equal(again.qsm.cylinders, model.cylinders)


def test_registration_error_widens_the_spread(scanned):
    xyz, origins, scan, model = scanned
    cloud = PointCloud(xyz, {"scan_id": scan})
    beam = qsm.uncertainty(cloud, np.array(THREE), n=10, qsm=model, base_xy=(0, 0))
    both = qsm.uncertainty(cloud, np.array(THREE), n=10, qsm=model, base_xy=(0, 0), registration_sigma=0.005)
    assert both.sd["total_volume"] > 3 * beam.sd["total_volume"]
    assert both.sd["dbh"] > 3 * beam.sd["dbh"]
    with pytest.raises(ValueError, match="registration_sigma"):
        qsm.uncertainty(cloud, np.array(THREE), n=3, qsm=model, registration_sigma=-0.001)
    for bad in (1, 2.5, True):
        with pytest.raises(ValueError, match="n must be"):
            qsm.uncertainty(cloud, np.array(THREE), n=bad, qsm=model)


def test_compare_qsms_takes_cylinder_uncertainties(scanned):
    xyz, origins, _, model = scanned
    xb, ob, _ = _tree(THREE, seed=1, dr=0.005)
    later = qsm.build_qsm(PointCloud(xb), base_xy=(0, 0))
    plain = change.compare_qsms(model, later)
    sa, sb = qsm.radius_sigma(xyz, origins, model), qsm.radius_sigma(xb, ob, later)
    c = change.compare_qsms(model, later, radius_sigma_a=sa, radius_sigma_b=sb)
    assert c.taper_increment == pytest.approx(plain.taper_increment, abs=0.0005)
    assert (np.asarray(c.taper["sigma"]) >= np.asarray(plain.taper["sigma"])).all()
    assert c.trusted_sigma >= plain.trusted_sigma
    # A part known to 5 mm only says less about the change than one known to 1 mm.
    wide = change.compare_qsms(model, later, radius_sigma_b=np.full(len(later), 0.005))
    assert np.allclose(np.asarray(wide.taper["sigma"]) ** 2, np.asarray(plain.taper["sigma"]) ** 2 + 0.005**2)
    assert wide.taper_sigma > 2 * plain.taper_sigma and wide.trusted_sigma > 2 * plain.trusted_sigma
    assert change.compare_qsms(model, later, radius_sigma_a=np.full(len(model), np.nan)).taper_sigma == plain.taper_sigma
    with pytest.raises(ValueError, match="one value per cylinder"):
        change.compare_qsms(model, later, radius_sigma_a=sa[1:])
    with pytest.raises(ValueError, match="must not be negative"):
        change.compare_qsms(model, later, radius_sigma_b=-np.ones(len(later)))


def test_public_api_is_documented():
    import sylva.qsm.beam as mod
    from test_docs import _public, test_public_api_is_documented as check

    names = [name for name, _ in _public(mod)]
    assert {"beam_sigma", "radius_sigma", "uncertainty", "QSMUncertainty"} <= set(names)
    for _, obj in _public(mod):
        check(obj)
