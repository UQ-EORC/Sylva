import numpy as np

from sylva import PointCloud, filters


def test_voxel_downsample(forest):
    thin = filters.voxel_downsample(forest, 0.5)
    assert 0 < len(thin) < len(forest)
    assert "intensity" in thin.attrs
    cen = filters.voxel_downsample(forest, 0.5, method="centroid")
    assert len(cen) == len(thin)


def test_random_subsample(forest):
    assert len(filters.random_subsample(forest, n=100, seed=1)) == 100
    assert len(filters.random_subsample(forest, fraction=0.1, seed=1)) == round(len(forest) * 0.1)
    a = filters.random_subsample(forest, n=50, seed=3)
    b = filters.random_subsample(forest, n=50, seed=3)
    np.testing.assert_array_equal(a.xyz, b.xyz)


def test_min_distance(rng):
    pc = PointCloud(rng.uniform(0, 1, (2000, 3)))
    out = filters.min_distance_subsample(pc, 0.1)
    d, _ = filters.knn(out.xyz, out.xyz, 2)
    assert d[:, 1].min() >= 0.1 - 1e-9


def test_crop(forest):
    box = filters.crop_box(forest, (0, 0, None), (10, 10, None))
    assert box.x.max() <= 10 and box.y.max() <= 10
    cyl = filters.crop_cylinder(forest, (5, 5), 3)
    assert np.hypot(cyl.x - 5, cyl.y - 5).max() <= 3
    rf = filters.range_filter(forest, (5, 5, 0), max_range=3)
    assert len(rf) > 0


def test_outlier_removal():
    # Own generator: with the shared one the draws depend on which tests ran first.
    rng = np.random.default_rng(0)
    dense = rng.normal(0, 0.1, (1000, 3))
    far = np.array([[5, 5, 5], [-5, -5, -5]], dtype=float)
    pc = PointCloud(np.vstack([dense, far]))
    sor = filters.statistical_outlier_removal(pc, k=8, std_ratio=2.0)
    # Both far points go; a Gaussian cluster may lose the odd tail point.
    assert 990 <= len(sor) <= 1000 and np.abs(sor.xyz).max() < 1.0
    ror = filters.radius_outlier_removal(pc, radius=0.3, min_neighbors=3)
    assert 990 <= len(ror) <= 1000 and np.abs(ror.xyz).max() < 1.0
    mask = filters.radius_outlier_removal(pc, radius=0.3, min_neighbors=3, return_mask=True)
    assert not mask[-2:].any()


def test_sor_is_cloudcompare_sor():
    # CloudCompare's sorFilter: mean distance to the k nearest neighbours (the
    # point itself excluded), population mean and std, keep d <= mean + n * std.
    from scipy.spatial import cKDTree

    rng = np.random.default_rng(3)
    xyz = np.vstack([rng.normal(0, 0.2, (3000, 3)), rng.uniform(-3, 3, (60, 3))])
    for k, n_sigma in ((6, 1.0), (10, 0.5), (4, 2.5)):
        d, _ = cKDTree(xyz).query(xyz, k + 1)
        mean_d = d[:, 1:].mean(axis=1)
        expected = mean_d <= mean_d.mean() + n_sigma * mean_d.std()
        got = filters.statistical_outlier_removal(PointCloud(xyz), k=k, std_ratio=n_sigma, return_mask=True)
        assert np.array_equal(got, expected), (k, n_sigma)


def test_normals_and_planarity(rng):
    xy = rng.uniform(0, 5, (3000, 2))
    plane = PointCloud(np.column_stack([xy, 0.3 * xy[:, 0] + rng.normal(0, 0.001, 3000)]))
    n = filters.estimate_normals(plane, k=12)
    expected = np.array([-0.3, 0, 1]) / np.linalg.norm([-0.3, 0, 1])
    assert np.abs(n @ expected).mean() > 0.99
    planarity, linearity = filters.planarity_linearity(plane, k=20)
    line = PointCloud(np.column_stack([np.linspace(0, 5, 3000), np.zeros(3000), np.zeros(3000)])
                      + rng.normal(0, 0.001, (3000, 3)))
    planarity_l, linearity_l = filters.planarity_linearity(line, k=20)
    assert planarity.mean() > linearity.mean()
    assert linearity_l.mean() > 0.9 and planarity_l.mean() < 0.1


def test_clusters(rng):
    a = rng.normal(0, 0.05, (200, 3))
    b = rng.normal(0, 0.05, (100, 3)) + [3, 0, 0]
    c = np.array([[10.0, 10, 10]])
    labels = filters.euclidean_clusters(np.vstack([a, b, c]), 0.3, min_points=5)
    assert set(labels[:200]) == {0}
    assert set(labels[200:300]) == {1}
    assert labels[-1] == -1


def test_knn(rng):
    pts = rng.uniform(0, 1, (500, 3))
    d, i = filters.knn(pts, pts[:10], 3)
    assert d.shape == (10, 3) and i.shape == (10, 3)
    assert np.all(i[:, 0] == np.arange(10))
    assert np.all(d[:, 0] == 0)


def test_voxel_downsample_refuses_a_voxel_size_that_is_not_a_length(forest):
    import pytest

    # These used to reach the core and thin the cloud to a handful of points.
    for bad in (0.0, -1.0, float("nan"), float("inf")):
        for kwargs in ({}, {"method": "centroid"}, {"origin": (0, 0, 0)}):
            with pytest.raises(ValueError, match="voxel_size"):
                filters.voxel_downsample(forest, bad, **kwargs)
    with pytest.raises(ValueError, match="unknown method"):
        filters.voxel_downsample(forest, 0.5, method="mean")


def test_voxel_downsample_keeps_the_strongest_return():
    import pytest

    # Its own generator: the session's stream feeds the tests that follow.
    rng = np.random.default_rng(11)
    xyz = rng.uniform(0, 2, (5000, 3))
    refl = rng.normal(-8.0, 3.0, len(xyz)).astype(np.float32)
    dev = rng.integers(0, 30, len(xyz)).astype(np.uint16)
    cloud = PointCloud(xyz, {"reflectance": refl, "deviation": dev})
    first = filters.voxel_downsample(cloud, 0.25)
    best = filters.voxel_downsample(cloud, 0.25, method="max", attr="reflectance")
    calm = filters.voxel_downsample(cloud, 0.25, method="min", attr="deviation")
    # The same voxels, one point each, a point of the cloud with its attributes.
    assert len(best) == len(calm) == len(first)
    key = lambda c: {tuple(k) for k in np.floor((c.xyz - xyz.min(0)) / 0.25).astype(int)}
    assert key(best) == key(calm) == key(first)
    # Each kept point holds its voxel's extreme.
    cell = np.floor((xyz - xyz.min(0)) / 0.25).astype(int)
    for c, attr, values, pick in ((best, "reflectance", refl, max), (calm, "deviation", dev, min)):
        for p, v in zip(c.xyz[:50], c.attrs[attr][:50]):
            same = (cell == np.floor((p - xyz.min(0)) / 0.25).astype(int)).all(axis=1)
            assert v == pick(values[same])
    assert best.attrs["reflectance"].mean() > first.attrs["reflectance"].mean()
    assert calm.attrs["deviation"].mean() < first.attrs["deviation"].mean()
    # A grid corner works as it does for the first point.
    at = filters.voxel_downsample(cloud, 0.25, method="max", attr="reflectance", origin=(0, 0, 0))
    assert len(at) == len(filters.voxel_downsample(cloud, 0.25, origin=(0, 0, 0)))
    for kw, match in (({"method": "max"}, "attr"), ({"attr": "reflectance"}, "attr"),
                      ({"method": "max", "attr": "amplitude"}, "no attribute"),
                      ({"method": "centroid", "attr": "reflectance"}, "attr")):
        with pytest.raises(ValueError, match=match):
            filters.voxel_downsample(cloud, 0.25, **kw)
