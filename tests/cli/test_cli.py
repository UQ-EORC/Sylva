# Sylva: LiDAR processing for forest ecology and remote sensing research.
# Copyright (C) 2026 Tim Devereux, The University of Queensland.
# Free software under the GNU General Public License v3.0 or later;
# see the LICENSE file. There is no warranty, to the extent permitted by law.
"""The command line: where each command writes when it is not told."""

import numpy as np
import pytest

from sylva import PointCloud, cli, io


def test_beside_puts_the_output_next_to_the_input():
    assert cli._beside("/data/plot.laz", "_norm") == "/data/plot_norm.laz"
    assert cli._beside("/data/plot.laz", "_trees", ".csv") == "/data/plot_trees.csv"
    assert cli._beside("plot.ply", "", ".parquet") == "plot.parquet"
    assert cli._beside("/data/plot.laz", "_meshes", "") == "/data/plot_meshes"


def test_qsm_writes_beside_its_input(single_tree, tmp_path, capsys):
    src = tmp_path / "tree.ply"
    io.write(single_tree, src)
    cli.main(["qsm", str(src)])
    assert (tmp_path / "tree_qsm.csv").exists()
    assert "total_volume_m3" in capsys.readouterr().out
    # An explicit path still wins.
    cli.main(["qsm", str(src), str(tmp_path / "elsewhere.csv")])
    assert (tmp_path / "elsewhere.csv").exists()


def _two_tree_plot():
    """Its own generator: the rng fixture is session-scoped, so drawing from
    it here would shift every later test's random numbers."""
    from conftest import make_stem

    rng = np.random.default_rng(7)

    parts, ids = [], []
    for tid, x in enumerate([0.0, 6.0], start=1):
        pts = make_stem(rng, x, 0.0, 0.15, 6.0, density=3000)
        parts.append(pts)
        ids.append(np.full(len(pts), tid))
    xyz = np.vstack(parts)
    return PointCloud(xyz, {"height": xyz[:, 2].copy(),
                            "tree_id": np.concatenate(ids).astype(np.int32)})


def test_qsm_plot_defaults_its_outputs(tmp_path, capsys):
    src = tmp_path / "plot.laz"
    io.write(_two_tree_plot(), src)
    cli.main(["qsm-plot", str(src), "--no-wood", "--cylinders", "--meshes"])
    assert (tmp_path / "plot_trees.csv").exists()
    assert sorted(p.name for p in (tmp_path / "plot_cylinders").glob("*")) == ["tree1.csv", "tree2.csv"]
    assert sorted(p.name for p in (tmp_path / "plot_meshes").glob("*")) == ["tree1.ply", "tree2.ply"]
    assert "2 QSMs" in capsys.readouterr().out


def test_qsm_plot_says_so_without_tree_ids(single_tree, tmp_path):
    src = tmp_path / "one.ply"
    io.write(single_tree, src)
    with pytest.raises(SystemExit):
        cli.main(["qsm-plot", str(src)])


def test_trees_can_still_write_to_stdout(tmp_path, capsys):
    src = tmp_path / "plot.laz"
    io.write(_two_tree_plot(), src)
    cli.main(["trees", str(src), "-o", "-"])
    out = capsys.readouterr().out
    assert out.startswith("tree_id,") and "\n" in out
    assert not list(tmp_path.glob("*_trees.csv"))


def test_trees_warns_when_z_stands_in_for_height(tmp_path, capsys):
    plot = _two_tree_plot()
    bare = PointCloud(plot.xyz, {k: v for k, v in plot.attrs.items() if k != "height"})
    src = tmp_path / "plot.laz"
    io.write(bare, src)
    cli.main(["trees", str(src), "-o", "-"])
    assert "no height attribute" in capsys.readouterr().err
    normalised = tmp_path / "plot_h.laz"
    io.write(bare.with_attrs(height=bare.xyz[:, 2]), normalised)
    cli.main(["trees", str(normalised), "-o", "-"])
    assert "no height attribute" not in capsys.readouterr().err


def test_trees_takes_the_graph_voxel(tmp_path, capsys):
    src = tmp_path / "plot.laz"
    io.write(_two_tree_plot(), src)
    cli.main(["trees", str(src), "-o", "-", "--voxel", "0.05"])
    out = capsys.readouterr().out
    assert out.startswith("tree_id,") and out.count("\n") >= 3


def test_trees_merges_touching_trees_unless_told_not_to(tmp_path, capsys, monkeypatch):
    # Two separate trees: the step runs by default and leaves them alone;
    # --merge-touching 0 skips it.
    src = tmp_path / "plot.laz"
    io.write(_two_tree_plot(), src)
    calls = []
    real = cli.trees.merge_touching
    monkeypatch.setattr(cli.trees, "merge_touching", lambda *a, **k: calls.append(k) or real(*a, **k))
    cli.main(["trees", str(src), "-o", "-", "--min-height", "4"])
    with_step = capsys.readouterr().out
    assert calls == [{"threshold": 0.1, "min_top": 4.0}]
    cli.main(["trees", str(src), "-o", "-", "--min-height", "4", "--merge-touching", "0"])
    assert len(calls) == 1
    assert capsys.readouterr().out == with_step and with_step.count("\n") == 3


def test_trees_leaves_the_understorey_alone_when_asked(tmp_path, capsys):
    # Two trees with a bed of low vegetation between them. By default the
    # nearer tree takes it; with --understorey-height it stays unlabelled,
    # and both trees are still found.
    plot = _two_tree_plot()
    rng = np.random.default_rng(3)
    n = 6000
    bed = np.column_stack([rng.uniform(0.2, 5.8, n), rng.uniform(-1.0, 1.0, n), rng.uniform(0.12, 1.2, n)])
    xyz = np.vstack([plot.xyz, bed])
    src = tmp_path / "plot.laz"
    io.write(PointCloud(xyz, {"height": xyz[:, 2].copy()}), src)

    def taken(*options):
        out = tmp_path / "seg.laz"
        cli.main(["trees", str(src), "-o", "-", "--segment", str(out), *options])
        rows = capsys.readouterr().out.count("\n") - 1
        seg = io.read(out)
        in_bed = (seg.xyz[:, 0] > 1.5) & (seg.xyz[:, 0] < 4.5) & (seg.xyz[:, 2] > 0.6)
        return rows, int(np.sum(seg.attrs["tree_id"][in_bed] > 0)), int(in_bed.sum())

    rows, by_default, n_bed = taken()
    assert rows == 2 and by_default > 0.9 * n_bed
    rows, with_option, _ = taken("--understorey-height", "5")
    assert rows == 2 and with_option == 0


def test_qsm_plot_anchors_on_the_stems_csv(tmp_path, capsys):
    src = tmp_path / "plot.laz"
    io.write(_two_tree_plot(), src)
    stems = tmp_path / "stems.csv"
    cli.main(["trees", str(src), "-o", str(stems)])
    cli.main(["qsm-plot", str(src), str(tmp_path / "qsm.csv"), "--stems", str(stems),
              "--stem-radius-cap", "1.5", "--no-wood"])
    assert "2 QSMs" in capsys.readouterr().out
    with pytest.raises(SystemExit):                 # a CSV without stem columns is refused
        cli.main(["qsm-plot", str(src), str(tmp_path / "qsm2.csv"), "--stems", str(tmp_path / "qsm.csv")])


def test_trees_prunes_on_slenderness(tmp_path, capsys):
    src = tmp_path / "plot.laz"
    io.write(_two_tree_plot(), src)
    cli.main(["trees", str(src), "-o", "-", "--min-slenderness", "10"])
    assert capsys.readouterr().out.count("\n") == 3          # header and two slender stems
    cli.main(["trees", str(src), "-o", "-", "--min-height", "50"])
    assert capsys.readouterr().out.count("\n") <= 1         # nothing that tall
