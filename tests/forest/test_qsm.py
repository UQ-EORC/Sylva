import warnings
from collections import Counter

import numpy as np
import pytest

from sylva import PointCloud, filters, qsm, synthetic, trees


def test_fit_cylinder(rng):
    n = 500
    theta = rng.uniform(0, 2 * np.pi, n)
    t = rng.uniform(0, 3, n)
    axis = np.array([0.3, 0.1, 1.0])
    axis /= np.linalg.norm(axis)
    u = np.cross(axis, [1, 0, 0])
    u /= np.linalg.norm(u)
    v = np.cross(axis, u)
    pts = [1, 2, 3] + np.outer(t, axis)
    pts = pts + 0.2 * (np.outer(np.cos(theta), u) + np.outer(np.sin(theta), v))
    pts += rng.normal(0, 0.002, pts.shape)
    fit = qsm.fit_cylinder(pts)
    assert abs(fit["axis"] @ axis) > 0.999
    assert fit["radius"] == pytest.approx(0.2, abs=0.005)
    assert fit["rmse"] < 0.01
    noisy = np.vstack([pts, rng.uniform(0, 4, (100, 3))])
    r = qsm.fit_cylinder_ransac(noisy, threshold=0.01)
    assert r["radius"] == pytest.approx(0.2, abs=0.01)
    assert r["inliers"][:n].mean() > 0.9


def test_build_qsm(single_tree):
    model = qsm.build_qsm(single_tree, bin_length=0.5)
    assert len(model) > 5
    s = model.summary()
    true_stem = np.pi * 0.15**2 * 6
    assert s["stem_volume_m3"] == pytest.approx(true_stem, rel=0.25)
    assert s["max_branch_order"] >= 1
    assert model.branch_volume > 0
    assert s["dbh_m"] == pytest.approx(0.3, abs=0.02)


def test_qsm_io(single_tree, tmp_path):
    model = qsm.build_qsm(single_tree, bin_length=0.5)
    model.to_csv(tmp_path / "q.csv")
    back = qsm.QSM.from_csv(tmp_path / "q.csv")
    assert back.cylinders.shape == (len(model), 12)
    model.to_treefile(tmp_path / "q_trees.txt")
    text = (tmp_path / "q_trees.txt").read_text()
    assert "x,y,z,radius" in text


def test_mesh_export(single_tree, tmp_path):
    model = qsm.build_qsm(single_tree, bin_length=0.5)
    v, f, owner = model.mesh(sides=8)
    assert v.shape[1] == 3 and f.shape[1] == 3
    assert len(v) == len(model) * (2 * 8 + 2) and len(f) == len(model) * 4 * 8
    assert f.max() < len(v) and len(owner) == len(f) and owner.max() == len(model) - 1
    model.to_obj(tmp_path / "t.obj", sides=8)
    text = (tmp_path / "t.obj").read_text()
    assert text.count("\nv ") == len(v) and text.count("\nf ") == len(f)
    model.to_ply(tmp_path / "t.ply", sides=8)
    raw = (tmp_path / "t.ply").read_bytes()
    head, body = raw.split(b"end_header\n", 1)
    assert f"element face {len(f)}".encode() in head
    assert len(body) == len(v) * 24 + len(f) * (1 + 12 + 3)      # float64 vertices


def test_taper_clamp(rng):
    # A cylinder with a foliage blob attached must not grow a metre-wide branch.
    theta = rng.uniform(0, 2 * np.pi, 3000)
    z = rng.uniform(0, 4, 3000)
    stem = np.column_stack([0.1 * np.cos(theta), 0.1 * np.sin(theta), z])
    blob = rng.normal([0.5, 0, 3.0], 0.4, (1500, 3))
    pc = __import__("sylva").PointCloud(np.vstack([stem, blob]))
    model = qsm.build_qsm(pc, bin_length=0.4, max_radius=0.15)
    assert model.column("radius").max() <= 0.15 + 1e-9
    assert model.total_volume < 0.5


def test_skeletonize(single_tree):
    sk = qsm.skeletonize(single_tree, bin_length=0.5)
    assert sk["segment_id"].max() >= 10
    assert (sk["segment_id"] >= 0).mean() > 0.95
    assert sk["edges"].shape[1] == 2


def test_build_qsm_defaults(single_tree):
    # The default path: 10 cm shells, greedy chaining, pipe-model branches.
    model = qsm.build_qsm(single_tree)
    s = model.summary()
    assert s["stem_volume_m3"] == pytest.approx(np.pi * 0.15**2 * 6, rel=0.2)
    assert s["dbh_m"] == pytest.approx(0.3, abs=0.02)
    order = model.column("branch_order")
    stem_length = model.column("length")[order == 0].sum()
    assert 5.5 < stem_length < 7.0  # a zigzagging chain would be much longer
    radius, z = model.column("radius"), model.start[:, 2]
    assert radius[(order == 0) & (z < 5.0)].max() < 0.16  # no inflated butt
    assert radius.max() < 0.21
    # The branch (r = 0.05) is reconstructed, thinner than the stem.
    assert s["max_branch_order"] >= 1
    assert 0 < model.column("radius")[order >= 1].max() < 0.15
    # Nothing is prolonged below the cloud.
    assert model.start[:, 2].min() > single_tree.z.min() - 0.05


def test_root_in_main_component(single_tree, rng):
    # A stray clump nearest the given stem position, out of reach of the tree
    # (edges are capped at 1 m), must not become the root.
    clump = rng.normal([1.6, 0.0, 0.05], 0.02, (40, 3))
    pc = __import__("sylva").PointCloud(np.vstack([single_tree.xyz, clump]))
    model = qsm.build_qsm(pc, base_xy=(1.6, 0.0))
    assert model.stem_volume == pytest.approx(np.pi * 0.15**2 * 6, rel=0.2)
    root = model.start[model.column("parent") < 0][0]
    assert np.hypot(root[0], root[1]) < 0.3


def _rough_trunk_tree(rng):
    """A rough-surfaced trunk (5 cm radial noise), a clean branch and a foliage blob."""
    n = 3000
    theta, z = rng.uniform(0, 2 * np.pi, n), rng.uniform(0, 8, n)
    r = 0.25 + rng.normal(0, 0.05, n)
    trunk = np.column_stack([r * np.cos(theta), r * np.sin(theta), z])
    m = 4000
    t, phi = rng.uniform(0, 3, m), rng.uniform(0, 2 * np.pi, m)
    branch = np.column_stack([0.25 + t, 0.03 * np.cos(phi), 7.5 + 0.2 * t + 0.03 * np.sin(phi)])
    leaves = rng.normal([3.3, 0.0, 8.2], 0.25, (3000, 3))
    return trunk, branch, leaves


def test_wood_points_paths_recover_rough_trunk(rng):
    sylva = __import__("sylva")
    trunk, branch, leaves = _rough_trunk_tree(rng)
    pc = sylva.PointCloud(np.vstack([trunk, branch, leaves]))

    def kept(cloud, part):
        tree = __import__("scipy.spatial", fromlist=["cKDTree"]).cKDTree(cloud.xyz)
        return (tree.query(part)[0] < 1e-9).mean()

    aniso = qsm.wood_points(pc, voxel_size=None, paths=False)
    default = qsm.wood_points(pc, voxel_size=None)
    wide = qsm.wood_points(pc, voxel_size=None, reach_scale=0.03)
    # Rough stem surface is neither planar nor linear: anisotropy alone drops it. The
    # paths to the crown run through it, and a scaled reach takes the section.
    assert kept(aniso, trunk) < 0.3
    assert kept(default, trunk) > kept(aniso, trunk) + 0.1
    assert kept(wide, trunk) > 0.65
    for wood in (default, wide):
        assert kept(wood, branch) > 0.95
        assert kept(wood, leaves) < 0.6
    # The anisotropy-only result is what paths=False returns.
    assert kept(aniso, leaves) < 0.1


def test_wood_points_thins(single_tree):
    wood = qsm.wood_points(single_tree, voxel_size=0.05)
    assert 0 < len(wood) < len(single_tree)
    d = __import__("scipy.spatial", fromlist=["cKDTree"]).cKDTree(wood.xyz).query(wood.xyz, k=2)[0][:, 1]
    assert np.median(d) > 0.02


def test_tree_metrics(single_tree):
    model = qsm.build_qsm(single_tree)
    m = model.metrics()
    assert m["height"] == pytest.approx(6.0, abs=0.2)
    assert m["dbh"] == pytest.approx(0.3, abs=0.02)
    assert m["total_volume"] == pytest.approx(m["stem_volume"] + m["branch_volume"])
    assert m["n_branches_by_order"][0] == 1 and sum(m["n_branches_by_order"][1:]) >= 1
    assert sum(m["length_by_order"]) == pytest.approx(m["total_length"])
    assert m["lean"] < 3 and m["sweep"] < 0.05  # a straight vertical stem
    assert m["crown_base_height"] == pytest.approx(4.0, abs=0.3)  # the branch leaves at 4 m
    # Cylinders whose circle was replaced by the allometric prior do not count.
    assert 0.8 < m["measured_volume_fraction"] <= 1.0
    assert 0 < m["path_fraction"] <= 1
    assert len(m["taper_heights"]) == len(m["taper_radii"]) > 10
    b = model.branches()
    stem = b["order"] == 0
    assert stem.sum() == 1 and b["parent"][stem][0] == -1 and np.isnan(b["insertion_angle"][stem][0])
    first = np.flatnonzero(b["order"] == 1)[np.argmax(b["length"][b["order"] == 1])]
    # The branch runs along +x rising 0.3 per metre: 73 deg from the vertical stem.
    assert b["zenith"][first] == pytest.approx(73.3, abs=6)
    assert b["insertion_angle"][first] == pytest.approx(73.3, abs=10)
    assert b["length"][first] == pytest.approx(2.0, abs=0.3)
    assert b["tortuosity"][first] < 1.1


def test_crown_shape(rng):
    from sylva import trees

    # A cone of radius 2 m from 5 to 11 m, offset 1 m east of the stem at (0, 0).
    n = 20000
    z = rng.uniform(5, 11, n)
    r = 2.0 * (11 - z) / 6 * np.sqrt(rng.uniform(0, 1, n))
    a = rng.uniform(0, 2 * np.pi, n)
    pts = np.c_[1.0 + r * np.cos(a), r * np.sin(a), z]
    c = trees.crown_shape(pts, base_xy=(0.0, 0.0), crown_base=5.0, slice_height=0.25)
    assert c["projected_area"] == pytest.approx(np.pi * 4, rel=0.1)  # few samples reach the rim
    assert c["volume"] == pytest.approx(np.pi * 4 * 6 / 3, rel=0.1)
    assert c["offset"] == pytest.approx(1.0, abs=0.05) and abs(c["offset_direction"]) < 5
    assert c["asymmetry"] == pytest.approx(0.5, abs=0.05)
    assert c["top_height"] == pytest.approx(11, abs=0.05)


def test_build_plot_models_every_tree(rng, tmp_path):
    from conftest import make_stem

    # Three stems of different size, plus a clump too small to model.
    parts, labels = [], []
    for tid, (x, r, h) in enumerate([(0.0, 0.15, 6.0), (6.0, 0.10, 4.0), (12.0, 0.2, 7.0)], start=1):
        pts = make_stem(rng, x, 0.0, r, h, density=3000)
        parts.append(pts)
        labels.append(np.full(len(pts), tid))
    clump = make_stem(rng, 20.0, 0.0, 0.05, 0.4, density=300)
    parts.append(clump)
    labels.append(np.full(len(clump), 4))
    xyz = np.vstack(parts)
    labels = np.concatenate(labels)
    cloud = PointCloud(xyz, {"height": xyz[:, 2].copy()})

    plot = qsm.build_plot(cloud, labels, wood=False, min_points=2000)
    assert set(plot.models) == {1, 2, 3} and set(plot.skipped) == {4}
    assert "points" in plot.skipped[4]
    assert plot.total_volume == pytest.approx(sum(m.total_volume for m in plot.models.values()))
    # The same as fitting that tree on its own.
    alone = qsm.build_qsm(filters.voxel_downsample(cloud[labels == 1], 0.01),
                          base_xy=tuple(np.median(cloud.xyz[labels == 1][:, :2], axis=0)))
    assert plot.models[1].total_volume == pytest.approx(alone.total_volume, rel=1e-9)
    # Volume rises with stem size, as the stems were built.
    assert plot.volume(3) > plot.volume(1) > plot.volume(2)

    rows = plot.table()
    assert len(rows) == 3 and rows[0]["tree_id"] == 1
    assert rows[0]["points"] > 0 and rows[0]["height_m"] == pytest.approx(6.0, abs=0.2)
    plot.to_csv(tmp_path / "trees.csv")
    assert (tmp_path / "trees.csv").read_text().startswith("tree_id,points,volume_m3")
    plot.write_cylinders(tmp_path / "qsms")
    assert sorted(p.name for p in (tmp_path / "qsms").glob("*.csv")) == ["tree1.csv", "tree2.csv", "tree3.csv"]
    # Surface meshes, one file per tree, in either format.
    written = plot.write_meshes(tmp_path / "meshes")
    assert [p.name for p in written] == ["tree1.ply", "tree2.ply", "tree3.ply"]
    assert (tmp_path / "meshes" / "tree1.ply").read_bytes()[:3] == b"ply"
    plot.write_meshes(tmp_path / "obj", fmt="obj", sides=8)
    text = (tmp_path / "obj" / "tree2.obj").read_text()
    assert text.startswith("#") or text.startswith("o ") or text.startswith("v ")
    assert text.count("\nv ") > 50
    with pytest.raises(ValueError):
        plot.write_meshes(tmp_path / "nope", fmt="stl")

    with pytest.raises(ValueError):
        qsm.build_plot(cloud, labels[:-1])


def test_stem_radius_cap_sees_through_foliage_around_the_bole():
    # Epicormic regrowth: leafy clumps 0.2-0.55 m out from a 0.15 m stem,
    # up to 7 m. The points of the foliage count in a section's scatter, so
    # its circles are not measurements and the model follows the stem. With
    # that test off the QSM fits the foliage; capped at 1.5 x the field DBH
    # it follows the stem again, while the stem above keeps its own circles.
    from conftest import make_stem

    rng = np.random.default_rng(5)
    stem = make_stem(rng, 0.0, 0.0, 0.15, 12.0, density=3000)
    n = 60000
    r, th, z = rng.uniform(0.2, 0.55, n), rng.uniform(0, 2 * np.pi, n), rng.uniform(0.3, 7.0, n)
    pts = np.vstack([stem, np.column_stack([r * np.cos(th), r * np.sin(th), z])])
    cloud = PointCloud(pts, {"height": pts[:, 2].copy()})
    labels = np.ones(len(pts), np.int64)
    stems = [trees.Tree(1, 0.0, 0.0, 0.30, height=12.0)]
    true_volume = np.pi * 0.15**2 * 12.0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        plain = qsm.build_plot(cloud, labels, stems, wood=False, voxel_size=0.01)
        # The limit on every radius by the field DBH is put aside here: it would hold the model by itself.
        free = qsm.build_plot(cloud, labels, stems, wood=False, voxel_size=0.01, min_snr=0.0, max_radius_dbh=0.0)
        capped = qsm.build_plot(cloud, labels, stems, wood=False, voxel_size=0.01, min_snr=0.0, max_radius_dbh=0.0, stem_radius_cap=1.5)
        limited = qsm.build_plot(cloud, labels, stems, wood=False, voxel_size=0.01, min_snr=0.0)
    assert plain.models[1].dbh == pytest.approx(0.30, abs=0.02)
    assert plain.volume(1) == pytest.approx(true_volume, rel=0.1)
    assert free.models[1].dbh > 0.35 and free.volume(1) > 1.15 * true_volume
    assert limited.models[1].dbh < 0.35
    assert capped.models[1].dbh == pytest.approx(0.30, abs=0.03)
    assert capped.volume(1) == pytest.approx(true_volume, rel=0.1)
    with pytest.raises(TypeError):
        qsm.build_plot(cloud, labels, stems, stem_radius_kap=1.5)


def test_a_limb_seen_from_one_side_is_measured_and_centred():
    """130 degrees of a 20 cm limb: a radius from the arc, an axis on its centre."""
    rng = np.random.default_rng(3)
    n = 30000
    t = np.radians(rng.uniform(-65, 65, n))
    d = 0.2 + rng.normal(0, 0.002, n)
    cloud = PointCloud(np.column_stack([d * np.cos(t), d * np.sin(t), rng.uniform(0, 6, n)]))

    model = qsm.build_qsm(cloud, base_xy=(0.2, 0.0))
    measured = model.column("n_points") > 0
    assert measured.sum() > 20
    assert np.abs(model.column("radius")[measured] - 0.2).max() < 0.03
    mid = (model.start[:, 2] > 1) & (model.start[:, 2] < 5)
    assert np.hypot(model.start[mid, 0], model.start[mid, 1]).max() < 0.03

    # Held to half a circle and left at the mean of its points, the limb is
    # not measured and its axis runs along the stem surface.
    old = qsm.build_qsm(cloud, base_xy=(0.2, 0.0), min_arc_deg=180.0, place_axes=False)
    assert (old.column("n_points") == 0).all()
    mid = (old.start[:, 2] > 1) & (old.start[:, 2] < 5)
    assert np.hypot(old.start[mid, 0], old.start[mid, 1]).min() > 0.1


def test_a_thinned_cloud_is_fitted_at_its_own_spacing():
    """Shells and the circle band follow the spacing, or nothing gets fitted."""

    rng = np.random.default_rng(11)
    from conftest import make_stem

    pts = make_stem(rng, 0.0, 0.0, 0.15, 6.0, density=3000)
    cloud = PointCloud(pts, {"height": pts[:, 2].copy()})
    sparse = filters.voxel_downsample(cloud, 0.06)
    labels = np.ones(len(sparse), int)

    # Held to the settings of a centimetre cloud and to half a circle of
    # points no more than 15 degrees apart, the 6 cm points make no section
    # and the model is the priors talking, which build_plot says.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        held = qsm.build_plot(sparse, labels, wood=False, voxel_size=0.0, min_points=500,
                              spacing_scale=0.0, min_arc_deg=180.0)
        assert any("too sparse" in str(c.message) for c in caught), [str(c.message) for c in caught]
    assert held.table()[0]["measured_length"] < 0.2
    # With the arc left to the noise the same shells are measured where their
    # points do lie on a ring, and the stem comes out at its width.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        by_noise = qsm.build_plot(sparse, labels, wood=False, voxel_size=0.0, min_points=500, spacing_scale=0.0)
    assert by_noise.table()[0]["measured_length"] > 0.25
    assert by_noise.table()[0]["dbh_m"] == pytest.approx(0.30, abs=0.03)

    # Scaled to the cloud's own spacing (the default) it is measured again:
    # most of the volume, and far more of the length than when held.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        scaled = qsm.build_plot(sparse, labels, wood=False, voxel_size=0.0, min_points=500)
        assert not [c for c in caught if "too sparse" in str(c.message)]
    assert scaled.table()[0]["measured_volume"] > 0.5
    assert scaled.table()[0]["measured_length"] > 10 * held.table()[0]["measured_length"]
    assert scaled.table()[0]["dbh_m"] == pytest.approx(0.30, abs=0.06)   # the stem is 0.15 m


def test_the_power_mean_radius_survives_foliage():
    """A section that caught leaves: the circle is dragged out, the mean is not."""
    rng = np.random.default_rng(3)
    from conftest import make_stem

    stem = make_stem(rng, 0.0, 0.0, 0.15, 6.0, density=3000)
    # A shell of leaf points around the stem between 2 and 3 m.
    n = 4000
    a = rng.uniform(0, 2 * np.pi, n)
    d = rng.uniform(0.35, 0.6, n)
    leaves = np.column_stack([d * np.cos(a), d * np.sin(a), rng.uniform(2.0, 3.0, n)])
    cloud = PointCloud(np.vstack([stem, leaves]))
    band = lambda m: m.column("radius")[(m.start[:, 2] > 2.0) & (m.start[:, 2] < 3.0)
                                        & (m.column("branch_order") == 0)]
    circle = band(qsm.build_qsm(cloud, base_xy=(0.0, 0.0)))
    power = band(qsm.build_qsm(cloud, base_xy=(0.0, 0.0), radius_power=0.25))
    assert len(circle) and len(power)
    assert np.median(power) < np.median(circle)          # leaves pull it down, not up
    assert np.median(power) == pytest.approx(0.15, abs=0.06)


def test_build_plot_takes_stem_centres(rng):
    from conftest import make_stem

    pts = make_stem(rng, 3.0, -2.0, 0.12, 5.0, density=3000)
    cloud = PointCloud(pts, {"height": pts[:, 2].copy()})
    labels = np.ones(len(pts), int)
    stem = trees.Tree(tree_id=1, x=3.0, y=-2.0, dbh=0.24)
    plot = qsm.build_plot(cloud, labels, [stem], wood=False)
    assert len(plot) == 1
    base = plot.models[1].start[0]
    assert np.hypot(base[0] - 3.0, base[1] + 2.0) < 0.2


def test_buttress_mesh_of_a_flanged_base():
    # Five flanges fading out by 2 m on a 0.3 m stem, seen all round; area known per slice.
    t = np.linspace(0, 2 * np.pi, 720, endpoint=False)
    pts, truth = [], 0.0
    for k in range(100):
        h = (k + 0.5) * 0.04
        r = 0.3 * (1 + 3 * max(1 - h / 2, 0) * np.cos(2.5 * t) ** 8)
        pts.append(np.column_stack([r * np.cos(t), r * np.sin(t), np.full(len(t), h)]))
        if h < 2.0:
            truth += 0.5 * np.sum(r**2) * (2 * np.pi / len(t)) * 0.04
    xyz = np.vstack(pts)
    cloud = PointCloud(xyz, {"height": xyz[:, 2].copy()})
    b = qsm.buttress_mesh(cloud, (0.0, 0.0), ground_z=0.0, top=2.0)
    assert abs(b.volume - truth) / truth < 0.05
    assert len(b.faces) and b.solidities[0] < 0.7
    # Joined to a QSM: cylinders above the top plane count, those below do not.
    model = qsm.QSM(np.array([[0, 0, 0, 0, 0, 1, 4.0, 0.3, -1, 0, 0, 10]], float))
    assert model.volume_above(2.0) == pytest.approx(model.total_volume / 2)
    assert b.total_volume(model) == pytest.approx(b.volume + model.total_volume / 2)
    # The mesh closes on the ground, so it holds the volume it reports.
    edges = Counter()
    for t in b.faces:
        for k in range(3):
            e = (min(int(t[k]), int(t[(k + 1) % 3])), max(int(t[k]), int(t[(k + 1) % 3])))
            edges[e] += 1
    assert all(n % 2 == 0 for n in edges.values())  # 4 where voxels touch corner to corner
    v, f = b.vertices, b.faces
    enclosed = float(np.einsum("ij,ij->i", v[f[:, 0]], np.cross(v[f[:, 1]], v[f[:, 2]])).sum() / 6)
    assert enclosed == pytest.approx(b.volume, rel=0.1)


def test_ground_around_the_base_is_not_closed_into_the_buttress():
    # A plain 0.3 m stem, with one scan line on the ground ringing it at 1.5 m.
    t = np.linspace(0, 2 * np.pi, 400, endpoint=False)
    stem = [np.column_stack([0.3 * np.cos(t), 0.3 * np.sin(t), np.full(len(t), h)])
            for h in np.arange(0.02, 1.5, 0.02)]
    ring = np.column_stack([1.5 * np.cos(t), 1.5 * np.sin(t), np.full(len(t), 0.01)])
    xyz = np.vstack(stem + [ring])
    cloud = PointCloud(xyz, {"height": xyz[:, 2].copy()})
    truth = np.pi * 0.3**2 * 1.4
    # The ring encloses the stem, so a flood fill would take the whole disc.
    loose = qsm.buttress_mesh(cloud, (0.0, 0.0), ground_z=0.0, top=1.4, max_flare=0.0)
    assert loose.areas[0] > 6.0 and loose.volume > 1.6 * truth
    b = qsm.buttress_mesh(cloud, (0.0, 0.0), ground_z=0.0, top=1.4)
    assert b.areas[0] < 0.6 and b.volume == pytest.approx(truth, rel=0.1)


def test_above_cuts_the_model_at_a_plane():
    # A stem of four 1 m cylinders with a branch off the second.
    rows = [[0, 0, float(k), 0, 0, 1, 1.0, 0.2, k - 1, 0, 0, 10] for k in range(4)]
    rows.append([0, 0, 1.5, 1, 0, 0, 1.0, 0.1, 1, 1, 1, 10])   # horizontal, below the plane
    model = qsm.QSM(np.array(rows, float))
    cut = model.above(2.0)
    assert len(cut) == 2 and cut.total_volume == pytest.approx(model.volume_above(2.0))
    assert cut.start[:, 2].min() == pytest.approx(2.0)
    np.testing.assert_array_equal(cut.column("parent"), [-1, 0])  # the base cylinder is gone
    # A cylinder crossing the plane keeps only its upper part.
    lean = qsm.QSM(np.array([[0, 0, 0, 0, 0.6, 0.8, 5.0, 0.2, -1, 0, 0, 10]], float))
    kept = lean.above(2.0)
    assert kept.column("length")[0] == pytest.approx(5.0 - 2.0 / 0.8)
    assert lean.above(100.0).cylinders.shape == (0, 12) and model.above(-1.0).total_volume == pytest.approx(model.total_volume)


def test_fuse_joins_a_buttress_to_the_model():
    t = np.linspace(0, 2 * np.pi, 360, endpoint=False)
    pts = []
    for k in range(50):
        h = (k + 0.5) * 0.04
        r = 0.3 * (1 + 3 * max(1 - h / 2, 0) * np.cos(2.5 * t) ** 8)
        pts.append(np.column_stack([r * np.cos(t), r * np.sin(t), np.full(len(t), h)]))
    xyz = np.vstack(pts)
    cloud = PointCloud(xyz, {"height": xyz[:, 2].copy()})
    b = qsm.buttress_mesh(cloud, (0.0, 0.0), ground_z=0.0, top=1.0)
    model = qsm.QSM(np.array([[0, 0, 0, 0, 0, 1, 4.0, 0.3, -1, 0, 0, 10],
                              [0, 0, 4, 0, 0, 1, 2.0, 0.2, 0, 0, 0, 10]], float))
    fused = b.fuse(model)
    assert fused.buttress_volume == pytest.approx(b.volume)
    assert fused.wood_volume == pytest.approx(model.volume_above(b.top_z))
    assert fused.volume == pytest.approx(b.total_volume(model))
    assert len(fused.faces) == len(fused.part) and set(np.unique(fused.part)) == {0, 1}
    assert len(fused.faces) > len(b.faces)  # the wood is in there too
    # The wood reaches down inside the base by `overlap`, and volumes ignore it.
    def wood_bottom(m):
        return m.vertices[m.faces[m.part == 1]].reshape(-1, 3)[:, 2].min()
    assert wood_bottom(fused) == pytest.approx(b.top_z - 0.1)
    assert wood_bottom(b.fuse(model, overlap=0.0)) == pytest.approx(b.top_z)
    assert b.fuse(model, overlap=0.5).volume == pytest.approx(fused.volume)
    # The stem sits over its base, so the join is nearly concentric.
    assert fused.offset < 0.05 and fused.overhang < 0.05
    # Shift the stem half a metre sideways and the join reports it.
    off = qsm.QSM(np.array([[0.5, 0, 0, 0, 0, 1, 4.0, 0.3, -1, 0, 0, 10]], float))
    assert b.fuse(off).offset > 0.3 and b.fuse(off).overhang > 0.3


def test_a_section_in_patches_is_measured_from_the_points_on_its_ring():
    """Where the scan left a stem in patches, most pieces of a shell are not a
    section; the ring the neighbours give still holds the points, and they
    measure it."""
    rng = np.random.default_rng(11)
    n = 60000
    t, z = rng.uniform(0, 2 * np.pi, n), rng.uniform(0, 8, n)
    # Over two stretches of half a metre the stem is seen in strips of 30
    # degrees, 14 degrees (5 cm) apart: too far for the graph to hold them
    # together, near enough to be one ring.
    strips = (np.degrees(t) % 44) < 30
    patchy = ((z > 3.0) & (z < 3.5)) | ((z > 5.0) & (z < 5.5))
    r = 0.2 + rng.normal(0, 0.003, n)
    xyz = np.c_[r * np.cos(t), r * np.sin(t), z]
    cloud = PointCloud(xyz[~patchy | strips])

    def measured(model):
        z0 = model.start[:, 2]
        mid = (((z0 > 3.0) & (z0 < 3.5)) | ((z0 > 5.0) & (z0 < 5.5))) & (model.column("branch_order") == 0)
        return (model.column("n_points")[mid] > 0).mean(), model.column("radius")[mid]

    plain = qsm.build_qsm(cloud, base_xy=(0.0, 0.0), spacing_scale=0.0, ring_sections=False)
    model = qsm.build_qsm(cloud, base_xy=(0.0, 0.0), spacing_scale=0.0)
    share_plain, _ = measured(plain)
    share, radii = measured(model)
    assert share_plain < 0.6
    assert share == 1.0
    assert np.abs(radii - 0.2).max() < 0.005
    # A stem that is whole has nothing to find: the fit is the same.
    whole = PointCloud(xyz)
    a = qsm.build_qsm(whole, base_xy=(0.0, 0.0), spacing_scale=0.0, ring_sections=False)
    b = qsm.build_qsm(whole, base_xy=(0.0, 0.0), spacing_scale=0.0)
    assert np.array_equal(np.asarray(a.cylinders), np.asarray(b.cylinders))


def test_a_fluted_trunk_is_measured_by_the_area_inside_its_outline():
    """A three-lobed trunk has no circle; where it is seen all round, its
    sections take the radius of the circle with the area inside their outline."""
    truth = synthetic.tree_model("broadleaf", dbh=0.8, height=30.0, seed=7, flutes=3, flute_depth=0.3,
                                 flute_height=12.0, leaf_area=0.0, point_density=4000)
    wood = PointCloud(truth.points.xyz)
    z0 = truth.base[2]

    def stem_below(model, top=9.0):
        z = model.start[:, 2] - z0
        k = (model.column("branch_order") == 0) & (z > 1.0) & (z < top)
        return float((np.pi * model.column("radius")[k] ** 2 * model.column("length")[k]).sum()), float((model.column("n_points")[k] > 0).mean())

    true_volume, _ = stem_below(truth.qsm)
    volume, measured = stem_below(qsm.build_qsm(wood, base_xy=tuple(truth.base[:2])))
    plain, measured_plain = stem_below(qsm.build_qsm(wood, base_xy=tuple(truth.base[:2]), outline_sections=False))
    assert measured > 0.9 and measured_plain < 0.5
    assert abs(volume / true_volume - 1) < 0.04
    assert abs(plain / true_volume - 1) > 2 * abs(volume / true_volume - 1)


def test_build_plot_starts_the_cylinders_at_the_buttress_top():
    """Under a buttress the base is the mesh's: the cylinders of a flagged
    tree begin at the top of the buttress, and its volume is the two together."""
    truth = synthetic.tree_model("broadleaf", dbh=0.8, height=30.0, seed=41, buttresses=4,
                                 buttress_height=2.0, buttress_extent=1.0)
    tree = truth.points.with_attrs(height=truth.points.z - truth.base[2])
    labels = np.zeros(len(tree), int)
    with pytest.warns(UserWarning, match="fitted to points"):
        plain = qsm.build_plot(tree, labels)
        plot = qsm.build_plot(tree, labels, buttress=True)
    base, model = plot.buttresses[0], plot.models[0]
    assert plain.models[0].start[:, 2].min() < truth.base[2] + 0.2      # cylinders from the ground
    assert model.start[:, 2].min() == pytest.approx(base.top_z)         # cylinders from the top
    assert plot.volume(0) == pytest.approx(base.volume + model.total_volume)
    # The cut model is the whole one above the plane.
    np.testing.assert_allclose(model.cylinders, plain.models[0].above(base.top_z).cylinders)
    # The flanges hold what the cylinders miss: the tree is nearer its true volume.
    assert abs(plot.volume(0) / truth.wood_volume - 1) < abs(plain.volume(0) / truth.wood_volume - 1)
    assert plot.table()[0]["buttress_top_m"] == pytest.approx(base.top)


def test_fused_mesh_writes_both_parts(tmp_path):
    b = qsm.Buttress(np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1.0]]),
                     np.array([[0, 2, 1], [0, 1, 3], [1, 2, 3], [0, 3, 2]], np.uint32),
                     0.16, 1.0, 1.0, np.array([0.0]), np.array([0.5]), np.array([0.9]), np.array([False]))
    model = qsm.QSM(np.array([[0, 0, 0, 0, 0, 1, 3.0, 0.2, -1, 0, 0, 10]], float))
    fused = b.fuse(model, sides=8)
    fused.to_obj(tmp_path / "tree.obj")
    text = (tmp_path / "tree.obj").read_text()
    assert "o buttress" in text and "o wood" in text
    fused.to_ply(tmp_path / "tree.ply")
    assert (tmp_path / "tree.ply").read_bytes()[:3] == b"ply"


def test_contiguous_mesh_is_closed_and_smaller():
    model = qsm.build_qsm(qsm.wood_points(synthetic.tree(seed=2)))

    def closed(f):
        edges = {}
        for t in f:
            for k in range(3):
                e = (min(t[k], t[(k + 1) % 3]), max(t[k], t[(k + 1) % 3]))
                edges[e] = edges.get(e, 0) + 1
        return all(c == 2 for c in edges.values())

    def enclosed(v, f):
        """Signed volume: positive when the triangles face outwards."""
        return float(np.einsum("ij,ij->i", v[f[:, 0]],
                               np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])).sum() / 6)

    def oriented(f):
        """Every edge is walked once each way, so the winding is consistent."""
        seen = set()
        for t in f:
            for k in range(3):
                e = (int(t[k]), int(t[(k + 1) % 3]))
                if e in seen:
                    return False
                seen.add(e)
        return all((b, a) in seen for a, b in seen)

    v0, f0, o0 = model.mesh(12)
    v1, f1, o1 = model.mesh(12, contiguous=True)
    assert closed(f0) and closed(f1)
    assert len(f1) < 0.7 * len(f0) and len(v1) < 0.7 * len(v0)
    assert len(o1) == len(f1) and o1.max() < len(model)
    # Both meshes are wound outwards, so the volume they enclose is positive
    # and near the cylinders' own: the tube mitres the joints slightly away,
    # the per-cylinder mesh keeps every drum whole.
    assert oriented(f0) and oriented(f1)
    assert enclosed(v1, f1) == pytest.approx(model.total_volume, rel=0.1)
    assert enclosed(v0, f0) == pytest.approx(model.total_volume, rel=0.1)


def test_a_parent_past_the_last_cylinder_is_refused():
    rows = np.zeros((2, 12))
    rows[:, 5] = 1.0          # axis up
    rows[:, 6] = 1.0          # length
    rows[:, 7] = 0.1          # radius
    rows[0, 8] = -1
    rows[1, 8] = 5            # names a cylinder that does not exist
    with pytest.raises(ValueError, match="parent 5"):
        qsm.QSM(rows).metrics()
    with pytest.raises(ValueError, match="parent 5"):
        qsm.QSM(rows).branches()


def test_build_plot_anchors_each_model_on_its_stem_dbh():
    """build_plot passes each detected stem's DBH / 2 as base_radius, so a
    model equals build_qsm on the same points with that anchor."""
    tree = synthetic.tree(seed=5)
    labels = np.zeros(len(tree), np.int64)
    stem = trees.Tree(tree_id=0, x=0.0, y=0.0, dbh=0.24, height=float(tree.xyz[:, 2].max()))
    plot = qsm.build_plot(tree, labels, [stem], voxel_size=0.0, wood=False, max_radius_dbh=0.0)
    alone = qsm.build_qsm(tree, base_xy=(0.0, 0.0), base_radius=0.12)
    np.testing.assert_allclose(plot.models[0].cylinders, alone.cylinders)


def test_foliage_on_a_branch_is_not_measured():
    """A circle counts only when its points lie on it as the stem's do: a
    clump with no surface is left to the priors (``min_snr``, ``noise_ratio``)."""
    rng = np.random.default_rng(4)
    n = 20000
    t, r = rng.uniform(0, 2 * np.pi, n), 0.1 + rng.uniform(-0.004, 0.004, n)
    stem = np.c_[r * np.cos(t), r * np.sin(t), rng.uniform(0, 6, n)]
    m = 6000
    t, r = rng.uniform(0, 2 * np.pi, m), 0.08 * np.sqrt(rng.uniform(0, 1, m))
    clump = np.c_[0.1 + rng.uniform(0, 1.5, m), r * np.cos(t), 3.0 + r * np.sin(t)]
    cloud = PointCloud(np.vstack([stem, clump]))

    def measured(model, branch):
        on = (model.column("branch_order") > 0) == branch
        return int(((model.column("n_points") > 0) & on).sum())

    model = qsm.build_qsm(cloud, base_xy=(0.0, 0.0), spacing_scale=0.0)
    assert measured(model, branch=False) > 30
    assert measured(model, branch=True) == 0
    assert abs(model.dbh - 0.2) < 0.01
    # Without the two tests the clump's circles count and the branch is as
    # thick as the clump; with them it has what its length gives it.
    loose = qsm.build_qsm(cloud, base_xy=(0.0, 0.0), spacing_scale=0.0, min_snr=0.0, noise_ratio=0.0)
    assert measured(loose, branch=True) > 0
    assert loose.branch_volume > 2 * model.branch_volume
    # build_plot hands the two settings on.
    labels = np.zeros(len(cloud), int)
    plot = qsm.build_plot(cloud, labels, wood=False, voxel_size=0.0, spacing_scale=0.0, min_snr=0.0, noise_ratio=0.0)
    assert np.isclose(plot.models[0].total_volume, loose.total_volume)


def test_merchantable_volume_runs_to_the_small_end_diameter():
    # A 10 m stem in 1 m cylinders, 40 cm at the base to 22 cm at the top,
    # and a branch of two 1 m cylinders (10 cm, then 8 cm) from 6 m up.
    rows = [[0, 0, k, 0, 0, 1, 1.0, 0.2 - 0.01 * k, k - 1, 0, 0, 10] for k in range(10)]
    rows += [[0, 0, 6, 1, 0, 0, 1.0, 0.05, 5, 1, 1, 10], [1, 0, 6, 1, 0, 0, 1.0, 0.04, 10, 1, 1, 10]]
    model = qsm.QSM(np.array(rows, dtype=float))
    stem = sum(np.pi * (0.2 - 0.01 * k) ** 2 for k in range(10))
    m = model.merchantable_volume(0.09)
    assert m["stem_volume"] == pytest.approx(stem) and m["branch_volume"] == pytest.approx(np.pi * 0.05**2)
    assert m["total_volume"] == pytest.approx(m["stem_volume"] + m["branch_volume"])
    assert (m["total_length"], m["stem_length"]) == pytest.approx((11.0, 10.0))
    # A piece under 1.5 m is not a log; a 0.5 m stump takes half a cylinder.
    assert model.merchantable_volume(0.09, min_length=1.5)["branch_volume"] == pytest.approx(0.0)
    assert model.merchantable_volume(0.09, stump_height=0.5)["stem_volume"] == pytest.approx(stem - 0.5 * np.pi * 0.2**2)
    # To 25 cm the stem ends 8 m up, and a thin section lower down does not end it sooner.
    assert model.merchantable_volume(0.25)["stem_length"] == pytest.approx(8.0)
    thin = np.array(rows, dtype=float)
    thin[3, 7] = 0.05
    assert qsm.QSM(thin).merchantable_volume(0.25)["stem_length"] == pytest.approx(8.0)
    # No limit: the whole model. A limit nothing reaches: nothing.
    assert model.merchantable_volume(0.0)["total_volume"] == pytest.approx(model.total_volume)
    assert model.merchantable_volume(1.0)["total_volume"] == 0.0
    with pytest.raises(ValueError, match="zero or more"):
        model.merchantable_volume(-0.1)
