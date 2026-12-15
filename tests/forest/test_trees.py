import numpy as np
import pytest

from sylva import PointCloud, ground, trees


@pytest.fixture(scope="module")
def normalized(forest):
    c = ground.classify_ground_csf(forest)
    dtm = ground.make_dtm(c, resolution=0.5)
    return ground.normalize_height(c, dtm)


def test_circle_fits(rng):
    theta = rng.uniform(0, np.pi, 200)  # half circle (occluded stem)
    xy = np.column_stack([3 + 0.2 * np.cos(theta), -1 + 0.2 * np.sin(theta)])
    xy += rng.normal(0, 0.002, xy.shape)
    cx, cy, r, rmse = trees.fit_circle(xy)
    assert (cx, cy, r) == pytest.approx((3, -1, 0.2), abs=0.005)
    noisy = np.vstack([xy, rng.uniform(2.5, 3.5, (60, 2))])
    cx, cy, r, inl = trees.fit_circle_ransac(noisy, threshold=0.01)
    assert (cx, cy, r) == pytest.approx((3, -1, 0.2), abs=0.01)
    assert inl[:200].mean() > 0.9


def test_detect_stems(normalized, tree_specs):
    found = trees.detect_stems(normalized)
    assert len(found) == len(tree_specs)
    for t in found:
        spec = min(tree_specs, key=lambda s: np.hypot(s[0] - t.x, s[1] - t.y))
        assert np.hypot(spec[0] - t.x, spec[1] - t.y) < 0.03
        assert t.dbh == pytest.approx(spec[2], abs=0.01)


def test_segment_and_height(normalized, tree_specs):
    found = trees.detect_stems(normalized)
    labels = trees.segment_trees(normalized, found)
    assert labels.shape == (len(normalized),)
    trees.tree_heights(normalized, labels, found)
    for t in found:
        spec = min(tree_specs, key=lambda s: np.hypot(s[0] - t.x, s[1] - t.y))
        assert t.height == pytest.approx(spec[3], abs=0.3)
        m = trees.crown_metrics(normalized, labels, t.tree_id)
        assert 0 < m["crown_area"] < 40


def test_prune_and_crowns(normalized, tree_specs):
    found = trees.detect_stems(normalized)
    # Inject a duplicate next to tree 1 and a short bogus candidate.
    fake_dup = trees.Tree(len(found) + 1, found[0].x + 0.2, found[0].y, 0.1)
    fake_short = trees.Tree(len(found) + 2, 2.0, 2.0, 0.08)
    cands = found + [fake_dup, fake_short]
    labels = trees.segment_trees(normalized, cands)
    trees.tree_heights(normalized, labels, cands)
    pruned, new_labels = trees.prune_trees(cands, labels, min_height=3.0, merge_radius=0.5)
    assert len(pruned) == len(tree_specs)
    # A weak, thinly supported candidate is dropped by the quality gate.
    weak = trees.Tree(99, 15.0, 15.0, 0.1, height=10.0, n_points=5, n_slices=3, quality=0.05)
    strong = trees.Tree(98, 16.0, 16.0, 0.1, height=10.0, n_points=5, n_slices=3, quality=0.5)
    lab2 = np.concatenate([labels, [99, 98]])
    kept, _ = trees.prune_trees(cands + [weak, strong], lab2, min_quality_short=0.15)
    assert {(t.x, t.y) for t in kept} >= {(16.0, 16.0)} and (15.0, 15.0) not in {(t.x, t.y) for t in kept}
    # A shrub fitted as a wide, short stem goes with min_slenderness, not by default.
    shrub = trees.Tree(97, 17.0, 17.0, 1.2, height=3.5, n_points=5, n_slices=3, quality=0.3)
    lab3 = np.concatenate([labels, [97]])
    assert (17.0, 17.0) in {(t.x, t.y) for t in trees.prune_trees(cands + [shrub], lab3)[0]}
    slim, _ = trees.prune_trees(cands + [shrub], lab3, min_slenderness=10)
    assert (17.0, 17.0) not in {(t.x, t.y) for t in slim} and len(slim) == len(pruned)
    assert [t.tree_id for t in pruned] == list(range(1, len(pruned) + 1))
    assert set(np.unique(new_labels)) <= set(range(-1, len(pruned) + 1))
    assert sum(t.n_points for t in pruned) == int((new_labels >= 0).sum())
    allm = trees.crown_metrics_all(normalized, new_labels)
    assert set(allm) == {t.tree_id for t in pruned}
    one = trees.crown_metrics(normalized, new_labels, pruned[0].tree_id)
    assert allm[pruned[0].tree_id]["crown_area"] == pytest.approx(one["crown_area"])


def test_dbh_profile(normalized, tree_specs):
    x, y, dbh, h = tree_specs[0]
    prof = trees.dbh_profile(normalized, (x, y), heights=np.array([1.0, 2.0, 5.0]))
    assert np.allclose(prof[:, 1], dbh, atol=0.01)


def test_bend_settings(normalized, tree_specs):
    stems = trees.detect_stems(normalized)
    base = trees.segment_trees(normalized, stems)
    # The defaults are the ones named in the signature.
    assert np.array_equal(base, trees.segment_trees(normalized, stems, bend_power=4.0, bend_floor=0.4, path_weight=0.3))
    # A floor of 1 leaves no bend factor, as switching the penalty off does.
    assert np.array_equal(trees.segment_trees(normalized, stems, bend_floor=1.0),
                          trees.segment_trees(normalized, stems, bend_cost=False))
    # A gentler factor, and one that follows the path alone, still label the trees.
    for kw in ({"bend_power": 2.0, "bend_floor": 0.3}, {"path_weight": 1.0}):
        other = trees.segment_trees(normalized, stems, **kw)
        assert (other > 0).sum() > 0.9 * (base > 0).sum()


def test_merge_touching_joins_a_piece_to_its_tree():
    # Three vertical sheets of points 6 cm apart, 1 to 3.3 m above ground:
    # tree 1, four more columns of the same sheet labelled as tree 2 (a
    # second stem that took a piece of tree 1), and tree 3, as large as
    # tree 1, whose edge column stands next to tree 1's other edge.
    s = 0.06
    z = 1.0 + s * np.arange(40)

    def sheet(x0, columns, label):
        x = x0 + s * np.arange(columns)
        xx, zz = np.meshgrid(x, z, indexing="ij")
        return np.column_stack([xx.ravel(), np.zeros(xx.size), zz.ravel()]), np.full(xx.size, label)

    parts = [sheet(0.0, 34, 1), sheet(34 * s, 4, 2), sheet(-34 * s, 34, 3)]
    xyz = np.vstack([p[0] for p in parts])
    labels = np.concatenate([p[1] for p in parts])
    cloud = PointCloud(xyz, {"height": xyz[:, 2].copy()})
    stems = [trees.Tree(i, x, 0.0, 0.2) for i, x in [(1, 1.0), (2, 2.1), (3, -1.0)]]
    stems[1].extra["note"] = "piece"
    stems[2].extra["note"] = "neighbour"
    # A quarter of the piece's points touch tree 1; one column in 34 of tree 3's.
    kept, out, into = trees.merge_touching(cloud, labels, stems)
    assert [t.tree_id for t in kept] == [1, 3]
    assert kept[1] is stems[2] and kept[1].extra == {"note": "neighbour"}
    assert into.tolist() == [1, 1, 3]
    assert np.array_equal(out, np.where(labels == 2, 1, labels))
    # The input is not changed, and a threshold of 0 or above every share merges nothing.
    assert set(labels) == {1, 2, 3}
    for threshold in (0.0, 0.9):
        kept, out, into = trees.merge_touching(cloud, labels, stems, threshold=threshold)
        assert len(kept) == 3 and np.array_equal(out, labels) and into.tolist() == [1, 2, 3]
    # A piece that does not reach min_top is left for prune_trees.
    kept, out, _ = trees.merge_touching(cloud, labels, stems, min_top=4.0)
    assert len(kept) == 3 and np.array_equal(out, labels)
    # Thinning makes the share independent of the point density.
    dense = PointCloud(np.vstack([xyz, xyz + [0.0, 0.005, 0.0]]), {"height": np.tile(xyz[:, 2], 2)})
    kept, _, _ = trees.merge_touching(dense, np.tile(labels, 2), stems)
    assert [t.tree_id for t in kept] == [1, 3]
    with pytest.raises(ValueError, match="one value per point"):
        trees.merge_touching(cloud, labels[:10], stems)


def test_merge_touching_leaves_separate_trees_alone(normalized, tree_specs):
    # The well-separated trees of the test forest stay as they are.
    stems = trees.detect_stems(normalized)
    labels = trees.segment_trees(normalized, stems)
    kept, out, into = trees.merge_touching(normalized, labels, stems)
    assert len(kept) == len(stems) == len(tree_specs)
    assert np.array_equal(out, labels)
    assert into.tolist() == [t.tree_id for t in stems]


def test_segment_leaves_low_vegetation(rng):
    # A litter / understorey layer reachable along the surface stays
    # unassigned beyond low_radius of the base; the stem base keeps its label.
    from conftest import make_crown, make_stem

    import sylva

    stem = make_stem(rng, 0, 0, 0.15, 8.0)
    crown = make_crown(rng, 0, 0, 7.0, 2.0)
    n = 6000
    rad, ang = 3.0 * np.sqrt(rng.uniform(0, 1, n)), rng.uniform(0, 2 * np.pi, n)
    litter = np.column_stack([rad * np.cos(ang), rad * np.sin(ang), rng.uniform(0.27, 0.45, n)])
    xyz = np.vstack([stem, crown, litter])
    pc = sylva.PointCloud(xyz, {"height": xyz[:, 2].copy()})
    tree = [trees.Tree(1, 0.0, 0.0, 0.30)]
    is_litter = np.arange(len(xyz)) >= len(stem) + len(crown)
    far = is_litter & (np.hypot(xyz[:, 0], xyz[:, 1]) > 1.2)
    labels = trees.segment_trees(pc, tree)
    assert (labels[far] == -1).all()
    assert (labels[: len(stem)][stem[:, 2] > 0.5] == 1).mean() > 0.99
    # Without the rule (and the understorey sources) the layer is swallowed by the tree.
    loose = trees.segment_trees(pc, tree, low_height=0.0, understorey_height=0.0)
    assert (loose[far] == 1).mean() > 0.5


def test_understorey_keeps_its_own_points(rng):
    # A 2.5 m shrub 2 m from the stem, joined to it by a grass layer: without a
    # competing source it goes to the tree, with one it stays unassigned, and
    # the tree keeps its stem and crown.
    from conftest import make_crown, make_stem

    import sylva

    stem = make_stem(rng, 0, 0, 0.15, 8.0)
    crown = make_crown(rng, 0, 0, 7.0, 2.0)
    n = 6000
    rad, ang = 3.0 * np.sqrt(rng.uniform(0, 1, n)), rng.uniform(0, 2 * np.pi, n)
    grass = np.column_stack([rad * np.cos(ang), rad * np.sin(ang), rng.uniform(0.27, 0.6, n)])
    shrub = make_crown(rng, 2.0, 0.0, 1.5, 0.9, n=3000)
    shrub = shrub[shrub[:, 2] > 0.3]
    xyz = np.vstack([stem, crown, grass, shrub])
    pc = sylva.PointCloud(xyz, {"height": xyz[:, 2].copy()})
    tree = [trees.Tree(1, 0.0, 0.0, 0.30)]
    is_shrub = np.arange(len(xyz)) >= len(xyz) - len(shrub)
    upper = is_shrub & (xyz[:, 2] > 1.0)
    on = trees.segment_trees(pc, tree, understorey_height=10.0)
    off = trees.segment_trees(pc, tree)
    assert (off[upper] == 1).mean() > 0.9
    assert (on[upper] == -1).mean() > 0.9
    tree_pts = np.arange(len(xyz)) < len(stem) + len(crown)
    assert (on[tree_pts & (xyz[:, 2] > 1.0)] == 1).mean() > 0.99


def _base(rng, flanges: bool, clutter: bool):
    """A 0.25 m stem to 6 m, optionally with five flanges fading out by 2 m and a grass clump."""
    t = rng.uniform(0, 2 * np.pi, 400_000)
    h = rng.uniform(0, 6, len(t))
    r = 0.25 * (1 + (3 * np.clip(1 - h / 2, 0, None) * np.cos(2.5 * t) ** 8 if flanges else 0))
    pts = np.column_stack([r * np.cos(t), r * np.sin(t), h])
    pts[:, :2] += rng.normal(0, 0.003, (len(t), 2))
    if clutter:
        g = rng.normal(0, 1, (60_000, 3)) * [0.35, 0.35, 0.25] + [0.7, 0.2, 0.5]
        pts = np.vstack([pts, g[g[:, 2] > 0.05]])
    return PointCloud(pts, {"height": pts[:, 2].copy()})


def test_detect_buttress(rng):
    flanged = trees.detect_buttress(_base(rng, True, False), base_xy=(0, 0))
    assert flanged["buttressed"] and flanged["ridges"] >= 2
    assert 1.0 <= flanged["top"] <= 2.6, flanged["top"]
    round_ = trees.detect_buttress(_base(rng, False, True), base_xy=(0, 0))
    assert not round_["buttressed"], round_
    assert abs(round_["stem_radius"] - 0.25) < 0.03


def test_basal_area():
    stems = [trees.Tree(1, 0, 0, dbh=0.2), trees.Tree(2, 1, 0, dbh=0.4),
             trees.Tree(3, 2, 0, dbh=0.05), trees.Tree(4, 3, 0)]  # NaN DBH is left out
    area = 1000.0
    expected = np.pi * (0.1**2 + 0.2**2 + 0.025**2) / area * 1e4
    assert trees.basal_area(stems, area) == pytest.approx(expected)
    assert trees.basal_area(stems, area, min_dbh=0.1) == pytest.approx(
        np.pi * (0.1**2 + 0.2**2) / area * 1e4)
    assert trees.basal_area(np.array([0.2, 0.4, 0.05]), area) == pytest.approx(expected)
    assert trees.basal_area([], area) == 0.0
    with pytest.raises(ValueError):
        trees.basal_area(stems, 0.0)


def test_segment_with_classified_ground_labels_the_base(rng):
    # By default a stem is labelled down to the terrain model's noise band;
    # with the ground taken from a classification the cut sits at the ground
    # and the stem is labelled to its lowest points; the ground stays -1.
    from conftest import make_crown, make_stem

    import sylva

    stem = make_stem(rng, 0, 0, 0.15, 8.0)
    crown = make_crown(rng, 0, 0, 7.0, 2.0)
    n = 6000
    rad, ang = 3.0 * np.sqrt(rng.uniform(0, 1, n)), rng.uniform(0, 2 * np.pi, n)
    soil = np.column_stack([rad * np.cos(ang), rad * np.sin(ang), rng.uniform(-0.03, 0.03, n)])
    xyz = np.vstack([stem, crown, soil])
    cls = np.full(len(xyz), 1, dtype=np.uint8)
    cls[len(stem) + len(crown):] = 2
    pc = sylva.PointCloud(xyz, {"height": xyz[:, 2].copy(), "classification": cls})
    tree = [trees.Tree(1, 0.0, 0.0, 0.30)]
    is_stem = np.arange(len(xyz)) < len(stem)
    base, foot = is_stem & (xyz[:, 2] < 0.25), is_stem & (xyz[:, 2] < 0.1)
    assert foot.sum() > 20
    default = trees.segment_trees(pc, tree)
    assert (default[base & ~foot] == 1).mean() > 0.95       # labelled down to the 0.1 m band
    assert (default[foot] == -1).all()                      # not within it
    assert (default[cls == 2] == -1).all()
    masked = trees.segment_trees(pc, tree, ground="classification")
    assert (masked[base] == 1).mean() > 0.95                # the whole base belongs to the tree
    assert (masked[cls == 2] == -1).all()                   # the ground does not
    assert (masked[: len(stem)][stem[:, 2] > 0.5] == 1).mean() > 0.99
    # An explicit mask is the same thing; a wrong one is refused.
    np.testing.assert_array_equal(trees.segment_trees(pc, tree, ground=cls == 2), masked)
    with pytest.raises(ValueError):
        trees.segment_trees(pc, tree, ground=np.zeros(3, bool))
    with pytest.raises(ValueError):
        trees.segment_trees(pc.without("classification"), tree, ground="classification")


def test_max_interior_drops_a_circle_that_is_full_of_points():
    from conftest import make_stem, make_terrain

    # Its own generator: the session's stream feeds the tests that follow.
    rng = np.random.default_rng(12)
    # A stem seen all round, and beside it a bush: a ring of surface-like points
    # of the same size with foliage all the way across it.
    stem = make_stem(rng, 0.0, 0.0, 0.15, 6.0, density=6000)
    ring = make_stem(rng, 3.0, 0.0, 0.15, 6.0, density=6000)
    n = 60000
    r, th, z = 0.11 * np.sqrt(rng.uniform(0, 1, n)), rng.uniform(0, 2 * np.pi, n), rng.uniform(0, 6.0, n)
    fill = np.column_stack([3.0 + r * np.cos(th), r * np.sin(th), z])
    pts = np.vstack([make_terrain(rng, n=4000, size=10.0, slope=0.0), stem, ring, fill])
    cloud = PointCloud(pts, {"height": pts[:, 2].copy()})

    def near(found, x):
        return [t for t in found if np.hypot(t.x - x, t.y) < 0.1]

    # Off (the default): both are stems, and the share inside is not counted.
    plain = trees.detect_stems(cloud)
    assert near(plain, 0.0) and near(plain, 3.0)
    assert "interior" not in plain[0].extra
    # A limit just under one counts the share and drops nothing.
    seen = trees.detect_stems(cloud, max_interior=0.999)
    assert [(t.x, t.y, t.dbh) for t in seen] == [(t.x, t.y, t.dbh) for t in plain]
    assert near(seen, 0.0)[0].extra["interior"] < 0.05
    full = [t for t in near(seen, 3.0) if t.extra["interior"] > 0.5]
    assert full and "interior" in seen[0].as_dict()
    # With a limit the circles that are full of points go, the ring of the
    # bush with them, and the stem stays as it was.
    kept = trees.detect_stems(cloud, max_interior=0.5)
    assert len(kept) == len(seen) - len([t for t in seen if t.extra["interior"] > 0.5])
    assert all(t.extra["interior"] <= 0.5 for t in kept)
    assert not [t for t in near(kept, 3.0) if abs(t.dbh - 0.30) < 0.03]
    assert near(kept, 0.0)[0].dbh == near(plain, 0.0)[0].dbh
    with pytest.raises(ValueError, match="max_interior"):
        trees.detect_stems(cloud, max_interior=1.5)


def test_names_from_before_the_stem_surface_rename_still_work():
    # bark_only and bark_depth shipped in 3.0.0: they are taken, with a warning.
    from sylva import synthetic
    tree = synthetic.tree_model("broadleaf", dbh=0.4, height=10.0, seed=3)
    cloud = PointCloud(tree.points.xyz, {"height": tree.points.xyz[:, 2].copy()})
    new = trees.detect_buttress(cloud, base_xy=(0.0, 0.0), surface_only=False)
    with pytest.warns(DeprecationWarning, match="surface_only"):
        old = trees.detect_buttress(cloud, base_xy=(0.0, 0.0), bark_only=False)
    assert old["buttressed"] == new["buttressed"] and old["base_circle_fit"] == new["base_circle_fit"]
    rough = synthetic.tree_model("broadleaf", dbh=0.4, height=10.0, seed=3, fissure_depth=0.02)
    with pytest.warns(DeprecationWarning, match="fissure_depth"):
        same = synthetic.tree_model("broadleaf", dbh=0.4, height=10.0, seed=3, bark_depth=0.02)
    assert np.array_equal(same.points.xyz, rough.points.xyz) and not np.array_equal(rough.points.xyz, tree.points.xyz)
