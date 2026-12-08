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


# --------------------------------------------------------------------------- #
# corrections to a segmentation
# --------------------------------------------------------------------------- #


def _two_stems():
    """Two upright stems 3 m apart, rings of 0.15 m radius up to 12 m, and a
    clump beside the second that carries the first one's label."""
    k = np.arange(400)
    ring = np.column_stack([0.15 * np.cos(0.7 * k), 0.15 * np.sin(0.7 * k), 12.0 * k / 399])
    clump = np.column_stack([3.5 + 0.01 * np.arange(30), np.zeros(30), np.full(30, 4.0)])
    xyz = np.vstack([ring, ring + [3.0, 0.0, 0.0], clump])
    labels = np.r_[np.full(400, 1), np.full(400, 2), np.full(30, 1)]
    return PointCloud(xyz, {"height": xyz[:, 2].copy()}), labels


def test_edits_merge_delete_split_and_reassign():
    cloud, labels = _two_stems()
    stems = [trees.Tree(1, 0.0, 0.0, dbh=0.31, n_slices=8, extra={"species": "E. tetrodonta"})]
    out, found, log = trees.apply_edits(cloud, labels, [
        {"op": "reassign", "region": {"shape": "cluster", "seed": [3.6, 0.0, 4.0], "gap": 0.05},
         "to": 2, "note": "the clump belongs to the nearer stem"},
        {"op": "split_height", "tree": 2, "height": 8.0},
        {"op": "delete", "tree": 3, "to": "noise"},
    ], trees=stems)
    assert out.dtype == np.int64 and (labels[:400] == 1).all(), "the input labels are left alone"
    assert (out[800:] == 2).all() and (out[:400] == 1).all()
    assert [e["result"]["changed"] for e in log] == [30, 133, 133]
    assert log[1]["result"]["new_trees"] == [3] and log[2]["result"]["emptied"] == [3]
    assert (out == -1).sum() == 133
    # The tree that was known keeps its stem record; the other gets one from its points.
    assert [t.tree_id for t in found] == [1, 2]
    assert found[0].dbh == 0.31 and found[0].n_points == 400
    assert found[0].extra == {"species": "E. tetrodonta"}
    assert found[1].dbh == pytest.approx(0.30, abs=0.01)
    assert found[1].x == pytest.approx(3.0, abs=0.01)
    assert found[1].height == pytest.approx(8.0, abs=0.05)

    merge = '{"edits": [{"op": "merge", "trees": [1, 2], "into": 1}]}'
    merged, found, _ = trees.apply_edits(cloud, labels, merge)
    assert (merged == 1).all() and len(found) == 1


def test_edits_apply_all_or_none_and_name_the_mistake():
    cloud, labels = _two_stems()
    with pytest.raises(ValueError, match=r"edit 2 \(delete\): there is no tree 9"):
        trees.apply_edits(cloud, labels, [{"op": "merge", "trees": [2], "into": 1},
                                          {"op": "delete", "tree": 9}])
    with pytest.raises(ValueError, match="unknown field `tre`"):
        trees.apply_edits(cloud, labels, [{"op": "delete", "tree": 1, "tre": 1}])
    with pytest.raises(ValueError, match="one value per point"):
        trees.apply_edits(cloud, labels[:5], [])
    bare = PointCloud(cloud.xyz)
    with pytest.raises(ValueError, match="no heights above ground"):
        trees.apply_edits(bare, labels, [{"op": "split_height", "tree": 1, "height": 3.0}])


def test_edits_split_two_stems_under_one_label():
    k = np.arange(300)
    stem = np.column_stack([np.zeros(300), np.zeros(300), 6.0 * k / 299])
    bridge = np.column_stack([np.linspace(0.02, 0.98, 49), np.zeros(49), np.full(49, 6.0)])
    cloud = PointCloud(np.vstack([stem, stem + [1.0, 0.0, 0.0], bridge]))
    out, found, log = trees.apply_edits(cloud, np.ones(len(cloud), dtype=int), [
        {"op": "split_seeds", "tree": 1, "seeds": [[0, 0, 1.3], [1, 0, 1.3]], "voxel": 0.02,
         "max_gap": 0.2}])
    assert log[0]["result"]["new_trees"] == [2] and len(found) == 2
    assert (out[:300] == 1).all() and (out[300:600] == 2).all()
    x = cloud.xyz[600:, 0]
    assert (out[600:][x < 0.4] == 1).all() and (out[600:][x > 0.6] == 2).all()


def test_segmentation_report_lists_trees_and_contacts():
    cloud, labels = _two_stems()
    report = trees.segmentation_report(cloud, labels)
    assert [t["tree_id"] for t in report["trees"]] == [1, 2]
    one, two = report["trees"]
    assert one["n_points"] == 430 and two["n_points"] == 400
    assert two["highest"] == pytest.approx(12.0) and two["crown_radius"] < 0.31
    # The clump stands 3.5 m from the first stem and is part of it: its extent shows it.
    assert one["max"][0] == pytest.approx(3.79) and two["offset"] < 0.2
    assert report["contacts"] == [] and report["unassigned"] == 0 and report["heights_above_ground"]
    # Hand the clump to a tree that stands in the same place as the second and the two touch.
    labels = labels.copy()
    labels[400:800:2] = 3
    touching = trees.segmentation_report(cloud, labels, contact=0.5)["contacts"]
    assert [(c["a"], c["b"]) for c in touching] == [(2, 3)] and touching[0]["shared_cells"] >= 1
