# Sylva: LiDAR processing for forest ecology and remote sensing research.
# Copyright (C) 2026 Tim Devereux, The University of Queensland.
# Free software under the GNU General Public License v3.0 or later;
# see the LICENSE file. There is no warranty, to the extent permitted by law.
"""Review of a tree segmentation by a reviewer that proposes written edits.

The trees most likely to be wrong are found by rule (:func:`suspects`), each
is drawn with its neighbours (:func:`render_case`), and a *reviewer* is shown
the drawing and the numbers and answers with a verdict and, where it sees a
fault, the edits of :func:`sylva.trees.apply_edits` that would mend it
(:func:`review`). Every proposal is checked before it is kept: it may name
only the trees of its own case, it may not move more points than the largest
of them holds, and it has to apply. What is kept is written as an edits file
for a person to read and apply; nothing is changed on disk by the review.

A reviewer is any callable ``reviewer(case, image) -> answer``: ``case`` is
the dict of :func:`build_case`, ``image`` the PNG bytes of the drawing, and
``answer`` a dict with ``verdict`` (``"ok"``, ``"edit"`` or ``"unsure"``),
``reasoning`` and ``edits``. :func:`model_reviewer` makes one from a hosted
vision-language model; a function that asks a person, or a model served
locally, fits the same place.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from . import trees as _trees
from .pointcloud import PointCloud

__all__ = ["suspects", "build_case", "render_case", "review", "model_reviewer", "INSTRUCTIONS",
           "ANSWER_SCHEMA"]

# Colours of the drawing: the tree under review first, then its neighbours.
_FOCUS = ("red", "#d62728")
_OTHERS = [("blue", "#1f77b4"), ("green", "#2ca02c"), ("purple", "#9467bd"),
           ("orange", "#ff7f0e"), ("cyan", "#17becf"), ("brown", "#8c564b")]
_GREY = "#b8b8b8"


def suspects(report: dict, min_height: float = 3.0, min_points: int = 500,
             min_contact: int = 25, max_lowest: float = 1.0) -> list[dict]:
    """The trees of a segmentation that are worth a look, most doubtful first.

    Cheap rules over :func:`sylva.trees.segmentation_report`; a tree may be
    listed for several reasons. None of them proves a fault: they choose
    what a reviewer is shown.

    Parameters
    ----------
    report
        The report of the segmentation.
    min_height
        A tree lower than this (m) is listed: a shrub or a fragment.
    min_points
        A tree with fewer points is listed.
    min_contact
        Two trees that share at least this many contact cells are both
        listed: a tree cut in two, or crowns exchanged.
    max_lowest
        A tree whose lowest point is higher above ground than this (m) is
        listed: it has no stem of its own in the cloud.

    Returns
    -------
    list of dict
        ``{"tree_id", "reasons", "score"}``, highest score first.
    """
    found: dict[int, dict] = {}

    def flag(tree_id: int, reason: str, weight: float):
        entry = found.setdefault(tree_id, {"tree_id": tree_id, "reasons": [], "score": 0.0})
        entry["reasons"].append(reason)
        entry["score"] += weight

    for t in report["trees"]:
        lowest, highest = t.get("lowest"), t.get("highest")
        if lowest is not None and lowest > max_lowest:
            flag(t["tree_id"], f"its lowest point is {lowest:.1f} m above ground, so it has no "
                               "stem of its own: it may be part of a neighbour's crown", 3.0)
        if highest is not None and highest < min_height:
            flag(t["tree_id"],
                 f"it is only {highest:.1f} m tall: it may be a shrub or a fragment", 2.0)
        if t["n_points"] < min_points:
            flag(t["tree_id"], f"it holds only {t['n_points']} points", 1.0)
        radius, offset = t.get("crown_radius"), t.get("offset")
        if radius and highest is not None and radius > highest:
            flag(t["tree_id"], f"it spreads {radius:.1f} m from its base but is only "
                               f"{highest:.1f} m tall: it may be understorey gathered under one "
                               "label", 3.0)
        if radius and offset is not None and offset > 1.5 and offset > 0.5 * radius:
            flag(t["tree_id"], f"its points are centred {offset:.1f} m from its base: it may lean, "
                               "or hold two trees under one label", 2.0)
    for c in report["contacts"]:
        if c["shared_cells"] >= min_contact:
            weight = 1.0 + min(2.0, c["shared_cells"] / (4.0 * min_contact))
            where = ", ".join(f"{v:.1f}" for v in c["at"])
            for one, other in ((c["a"], c["b"]), (c["b"], c["a"])):
                flag(one, f"it touches tree {other} in {c['shared_cells']} cells around ({where})",
                     weight)
    return sorted(found.values(), key=lambda e: (-e["score"], e["tree_id"]))


def _view(summary: dict, margin: float) -> tuple[np.ndarray, np.ndarray]:
    lo = np.asarray(summary["min"], dtype=float) - margin
    hi = np.asarray(summary["max"], dtype=float) + margin
    return lo, hi


def build_case(cloud: PointCloud, labels: np.ndarray, report: dict, tree_id: int,
               reasons: list[str] | None = None, margin: float = 1.5, max_neighbours: int = 6,
               height_attr: str = "height") -> dict:
    """What a reviewer is told about one tree.

    Parameters
    ----------
    cloud, labels
        The segmented cloud and its labels.
    report
        :func:`sylva.trees.segmentation_report` of them.
    tree_id
        The tree under review.
    reasons
        Why it was chosen (from :func:`suspects`).
    margin
        The view is the tree's bounding box widened by this (m).
    max_neighbours
        At most this many other trees are named and coloured: those with
        the most points in the view.

    Returns
    -------
    dict
        ``tree`` (its report entry), ``reasons``, ``neighbours`` (report
        entries of the other trees in the view, each with ``points_in_view``),
        ``contacts`` (those of the tree), ``view`` (the box drawn, ``min`` and
        ``max``), ``ground_z`` (the elevation of the ground under the tree,
        which turns the z of the drawing into height above ground),
        ``colours`` (tree id to colour name; the tree under review is red)
        and ``max_points`` (the most points one reassign of this case may move).
    """
    by_id = {t["tree_id"]: t for t in report["trees"]}
    if tree_id not in by_id:
        raise ValueError(f"there is no tree {tree_id} in the report")
    tree = by_id[tree_id]
    lo, hi = _view(tree, margin)
    xyz = np.asarray(cloud.xyz)
    lab = np.asarray(labels)
    inside = np.all((xyz >= lo) & (xyz <= hi), axis=1)
    ids, counts = np.unique(lab[inside & (lab > 0) & (lab != tree_id)], return_counts=True)
    order = np.argsort(-counts)[:max_neighbours]
    neighbours = [{**by_id[int(ids[k])], "points_in_view": int(counts[k])} for k in order
                  if int(ids[k]) in by_id]
    ground_z = None
    if height_attr in cloud.attrs:
        mine = lab == tree_id
        h = np.asarray(cloud.attrs[height_attr], dtype=float)[mine]
        ok = np.isfinite(h)
        if ok.any():
            ground_z = round(float(np.median((xyz[mine, 2] - h)[ok])), 3)
    colours = {tree_id: _FOCUS[0]}
    for n, colour in zip(neighbours, _OTHERS, strict=False):
        colours[n["tree_id"]] = colour[0]
    return {
        "tree": tree,
        "reasons": list(reasons or []),
        "neighbours": neighbours,
        "contacts": [c for c in report["contacts"] if tree_id in (c["a"], c["b"])],
        "view": {"min": [round(float(v), 3) for v in lo], "max": [round(float(v), 3) for v in hi]},
        "ground_z": ground_z,
        "colours": colours,
        "max_points": max([tree["n_points"], *(n["n_points"] for n in neighbours)]),
    }


def render_case(cloud: PointCloud, labels: np.ndarray, case: dict, path=None,
                max_points: int = 60000, seed: int = 0) -> bytes:
    """Draw a case: the tree under review, its neighbours and the points of no tree.

    Three orthographic panels share the cloud's frame and carry a metre
    grid, so positions can be read off them: a side view along y (x against
    z), a side view along x (y against z) and a plan (x against y). The
    tree under review is red, each neighbour has the colour ``case`` names
    for it and everything else is grey.

    Parameters
    ----------
    cloud, labels
        The segmented cloud and its labels.
    case
        From :func:`build_case`.
    path
        Also write the PNG here.
    max_points
        Each class of points is thinned at random to no more than this.

    Returns
    -------
    bytes
        The PNG. Needs matplotlib.
    """
    import io as _io

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MultipleLocator

    lo, hi = np.asarray(case["view"]["min"]), np.asarray(case["view"]["max"])
    xyz = np.asarray(cloud.xyz)
    lab = np.asarray(labels)
    inside = np.flatnonzero(np.all((xyz >= lo) & (xyz <= hi), axis=1))
    rng = np.random.default_rng(seed)
    focus = case["tree"]["tree_id"]
    hexes = {focus: _FOCUS[1]}
    names = dict(_OTHERS)
    for tree_id, name in case["colours"].items():
        if int(tree_id) != focus:
            hexes[int(tree_id)] = names[name]

    def pick(mask):
        idx = inside[mask]
        if len(idx) > max_points:
            idx = rng.choice(idx, max_points, replace=False)
        return xyz[idx]

    li = lab[inside]
    groups = [("no tree or another tree", _GREY, pick(~np.isin(li, list(hexes))), 0.6)]
    groups += [(f"tree {t} ({case['colours'][t]})", hexes[t], pick(li == t), 1.2)
               for t in hexes if t != focus]
    groups.append((f"tree {focus} (red, under review)", hexes[focus], pick(li == focus), 1.6))

    span = hi - lo
    step = 1.0 if span.max() <= 25 else (2.0 if span.max() <= 50 else 5.0)
    fig, axes = plt.subplots(1, 3, figsize=(16, 7), dpi=100, constrained_layout=True,
                             gridspec_kw={"width_ratios": [span[0], span[1], span[0]]})
    panels = [(0, 2, "side view: x against z"), (1, 2, "side view: y against z"),
              (0, 1, "plan: x against y")]
    axis_names = ["x (m)", "y (m)", "z (m, the cloud's frame)"]
    for ax, (a, b, title) in zip(axes, panels, strict=True):
        for label, colour, pts, size in groups:
            if len(pts):
                ax.scatter(pts[:, a], pts[:, b], s=size, c=colour, linewidths=0, label=label,
                           rasterized=True)
        ax.set_xlim(lo[a], hi[a])
        ax.set_ylim(lo[b], hi[b])
        ax.set_aspect("equal", adjustable="box")
        ax.xaxis.set_major_locator(MultipleLocator(step))
        ax.yaxis.set_major_locator(MultipleLocator(step))
        ax.grid(True, linewidth=0.4, color="#888888", alpha=0.6)
        ax.tick_params(labelsize=7)
        ax.set_xlabel(axis_names[a], fontsize=9)
        ax.set_ylabel(axis_names[b], fontsize=9)
        ax.set_title(title, fontsize=10)
        if b == 2 and case.get("ground_z") is not None:
            ax.axhline(case["ground_z"], color="#555555", linewidth=0.8, linestyle="--")
    handles, texts = axes[0].get_legend_handles_labels()
    fig.legend(handles, texts, loc="outside lower center", ncol=min(4, len(texts)), fontsize=9,
               markerscale=6, frameon=False)
    buffer = _io.BytesIO()
    fig.savefig(buffer, format="png")
    plt.close(fig)
    png = buffer.getvalue()
    if path is not None:
        Path(path).write_bytes(png)
    return png


def _named_trees(edit: dict) -> set[int]:
    """The tree ids an edit speaks of."""
    out = set()
    for key in ("tree", "into", "to"):
        if isinstance(edit.get(key), int) and not isinstance(edit.get(key), bool):
            out.add(edit[key])
    for key in ("trees", "from"):
        out.update(v for v in edit.get(key) or [] if isinstance(v, int))
    return out


def _check(cloud, work, case, answer, height_attr, max_points):
    """The labels a reviewer's answer leads to, or a ValueError saying why it cannot stand."""
    verdict = answer.get("verdict")
    if verdict not in ("ok", "edit", "unsure"):
        raise ValueError(f"`verdict` must be \"ok\", \"edit\" or \"unsure\", not {verdict!r}")
    edits = answer.get("edits") or []
    if verdict != "edit":
        return None, edits, []
    if not edits:
        raise ValueError("the verdict is \"edit\" but no edits are given")
    allowed = {case["tree"]["tree_id"], 0, *(n["tree_id"] for n in case["neighbours"])}
    for k, edit in enumerate(edits, 1):
        if not isinstance(edit, dict):
            raise ValueError(f"edit {k} is not an object")
        strangers = sorted(_named_trees(edit) - allowed)
        if strangers:
            raise ValueError(f"edit {k} names tree {strangers[0]}, which is not part of this case "
                             f"(its trees are {sorted(allowed - {0})})")
    limit = case["max_points"] if max_points is None else max_points
    labels, _, log = _trees.apply_edits(cloud, work, edits, height_attr=height_attr,
                                        max_points=limit)
    return labels, edits, log


def review(cloud: PointCloud, labels: np.ndarray, reviewer, out_dir=None,
           trees: list | None = None, height_attr: str = "height", contact: float = 0.1,
           max_trees: int = 20, only: list[int] | None = None, retries: int = 1,
           max_points: int | None = None, margin: float = 1.5, rules: dict | None = None,
           progress=None) -> dict:
    """Have a reviewer look at the doubtful trees of a segmentation and propose edits.

    The trees are taken in the order of :func:`suspects`. For each, the
    reviewer is given the case and its drawing and answers with a verdict
    and edits. An answer that cannot stand (an edit that does not apply,
    that names a tree outside the case, or that would move more points
    than the limit) goes back to the reviewer with the reason, ``retries``
    times, and is then set aside. Edits that stand are applied to a working
    copy of the labels, so later cases are checked against them; a tree
    already changed by an earlier proposal is not reviewed again. The input
    labels are not modified.

    Parameters
    ----------
    cloud, labels
        The segmented cloud and its labels.
    reviewer
        ``reviewer(case, image) -> {"verdict", "reasoning", "edits"}`` (see
        the module text), or None to prepare the cases and drawings without
        asking anyone.
    out_dir
        Where the drawings (``case_<tree>.png``), the record of the review
        (``review.json``) and the edits that stood (``edits.json``, ready for
        :func:`sylva.trees.apply_edits` or ``sylva trees-edit``) are written.
        None writes nothing.
    trees
        The tree records, passed on to :func:`sylva.trees.apply_edits`.
    contact
        The contact cell of the report (m).
    max_trees
        Review at most this many trees.
    only
        Review these trees and no others, whether or not a rule lists them.
    retries
        How often an answer that cannot stand is returned to the reviewer.
    max_points
        The most points one reassign may move; None takes, for each case,
        the size of its largest tree.
    margin
        The view of a case is its tree's bounding box widened by this (m).
    rules
        Thresholds for :func:`suspects`, by its parameter names, e.g.
        ``{"min_height": 5.0, "min_contact": 50}``.
    progress
        Called with a line of text as each case ends.

    Returns
    -------
    dict
        ``cases`` (one record per tree reviewed: ``tree_id``, ``reasons``,
        ``status``, ``verdict``, ``reasoning``, ``edits``, ``result`` and,
        where an answer was set aside, ``error``), ``edits`` (those that
        stood, in order, each with a ``note``), ``labels`` (the labels with
        them applied) and ``trees`` (the records that follow). ``status`` is
        ``accepted``, ``no_change``, ``unsure``, ``rejected``, ``failed``
        (the reviewer raised), ``skipped`` or ``prepared`` (no reviewer).
    """
    lab = np.ascontiguousarray(labels, dtype=np.int64)
    report = _trees.segmentation_report(cloud, lab, height_attr=height_attr, contact=contact)
    rules = rules or {}
    if only is not None:
        listed = {s["tree_id"]: s for s in suspects(report, **rules)}
        queue = [listed.get(t, {"tree_id": t, "reasons": ["chosen for review"], "score": 0.0})
                 for t in only]
    else:
        queue = suspects(report, **rules)[:max_trees]
    out = None if out_dir is None else Path(out_dir)
    if out is not None:
        out.mkdir(parents=True, exist_ok=True)
    say = progress or (lambda _line: None)
    work, kept, cases, touched = lab, [], [], set()
    for entry in queue:
        tree_id = entry["tree_id"]
        record = {"tree_id": tree_id, "reasons": entry["reasons"], "status": "skipped",
                  "verdict": None, "reasoning": "", "edits": [], "result": []}
        cases.append(record)
        if tree_id in touched:
            record["reasoning"] = "changed by an earlier proposal of this review"
            say(f"tree {tree_id}: skipped, already changed")
            continue
        try:
            case = build_case(cloud, work, report, tree_id, entry["reasons"], margin=margin,
                              height_attr=height_attr)
        except ValueError as e:
            record["reasoning"] = str(e)
            say(f"tree {tree_id}: skipped, {e}")
            continue
        image = render_case(cloud, work, case,
                            None if out is None else out / f"case_{tree_id}.png")
        record["case"] = case
        if reviewer is None:
            record["status"] = "prepared"
            say(f"tree {tree_id}: prepared")
            continue
        for attempt in range(retries + 1):
            try:
                answer = reviewer(case, image)
            except Exception as e:  # noqa: BLE001 - one reviewer failure must not end the review
                record.update(status="failed", error=f"{type(e).__name__}: {e}")
                break
            record.update(verdict=answer.get("verdict"), reasoning=answer.get("reasoning", ""),
                          edits=answer.get("edits") or [])
            try:
                new_labels, edits, log = _check(cloud, work, case, answer, height_attr, max_points)
            except ValueError as e:
                record.update(status="rejected", error=str(e))
                if attempt < retries:
                    case = {**case, "previous_answer": answer, "previous_error": str(e)}
                continue
            record.pop("error", None)
            if new_labels is None:
                record["status"] = "no_change" if answer["verdict"] == "ok" else "unsure"
                break
            work = new_labels
            record.update(status="accepted", result=[e["result"] for e in log])
            note = f"tree {tree_id}: {record['reasoning']}".strip()
            kept += [{**e, "note": e.get("note") or note} for e in edits]
            for e, done in zip(edits, log, strict=True):
                touched |= _named_trees(e) | set(done["result"]["new_trees"])
            break
        say(f"tree {tree_id}: {record['status']}"
            + (f" ({record['error']})" if record.get("error") else ""))
    # The edits kept are replayed on the input labels: what is written is what applies.
    final, found = lab, None
    if kept:
        final, found, _ = _trees.apply_edits(cloud, lab, kept, trees=trees, height_attr=height_attr)
    result = {"cases": cases, "edits": kept, "labels": final, "trees": found}
    if out is not None:
        (out / "review.json").write_text(json.dumps({"cases": cases, "edits": kept}, indent=1))
        (out / "edits.json").write_text(json.dumps({"edits": kept}, indent=1))
    return result


# ---------------------------------------------------------------------------
# a reviewer made from a vision-language model
# ---------------------------------------------------------------------------

INSTRUCTIONS = """\
You review the segmentation of a laser-scanned forest plot into individual trees. Each point of \
the cloud carries the label of one tree, or no tree. An automatic method made the labels and \
makes characteristic mistakes: a shrub or a clump of understorey labelled as a tree; one tree \
cut into two labels (a fork, or a crown split from its stem); two stems under one label; a \
branch or a piece of crown given to the neighbouring tree.

For each case you receive a drawing and a JSON description of one tree and its surroundings.

The drawing has three orthographic panels in the cloud's coordinate frame, in metres, with a \
grid: a side view of x against z, a side view of y against z, and a plan of x against y. The \
tree under review is red. Each neighbouring tree has the colour given for it under "colours". \
Grey points belong to no tree or to a tree that is not part of the case. The dashed line in the \
side views is the ground under the tree ("ground_z"); height above ground is z minus ground_z.

The description gives, for the tree and each neighbour: n_points, the bounding box (min, max), \
base (plan position of its lowest points), lowest and highest (heights above ground), \
crown_radius, and offset (distance from the base to the centre of its points). "reasons" says \
why a rule picked this tree; a rule is a prompt to look, not evidence of a fault. "contacts" \
lists where the tree touches others.

Decide whether the red tree is segmented correctly. Answer with:
- verdict "ok" when it is one whole tree with nothing of consequence wrong, or when what is \
wrong is too small to matter;
- verdict "edit" with the edits that correct it, when you can see a specific fault and how to \
mend it;
- verdict "unsure" when something looks wrong but the drawing does not show what.
Touching crowns are normal in a forest and are not a fault in themselves. A wrong edit costs \
more than a missed one, because a person must find and undo it: propose an edit only for a \
fault you can point to in the drawing, and say in "reasoning" what you see and where.

Edits (all coordinates in the cloud's frame, read from the grid; all three panels must agree \
on a position before you use it):
- {"op": "delete", "tree": id, "to": "none" | "noise"}: the label is not a tree. Use "none" \
for understorey and shrubs, "noise" for scanner artefacts.
- {"op": "merge", "trees": [ids], "into": id}: these labels are one tree. Keep the id of the \
part that has the stem.
- {"op": "split_seeds", "tree": id, "seeds": [[x, y, z], [x, y, z]]}: the label holds two or \
more stems. Give one seed on each stem, about 1.3 m above ground_z, within 0.5 m of the stem's \
points. The first seed keeps the label.
- {"op": "split_height", "tree": id, "height": h, "to": id | "new" | "none"}: everything of \
the tree higher than h metres above ground goes to "to".
- {"op": "reassign", "region": R, "from": [ids], "to": id | "new" | "none" | "noise"}: the \
points of region R that carry one of the "from" labels go to "to" (0 in "from" means points \
of no tree). R is one of
  {"shape": "cluster", "seed": [x, y, z], "gap": g}: the connected patch at the seed, joined \
by steps of at most g metres (0.05 to 0.3 is usual; smaller separates more);
  {"shape": "sphere", "centre": [x, y, z], "radius": r};
  {"shape": "cylinder", "centre": [x, y], "radius": r, "z_min": z0, "z_max": z1};
  {"shape": "box", "min": [x, y, z], "max": [x, y, z]}.
An edit may name only the tree under review and the neighbours of the case. A reassign may \
not move more than "max_points" points. If the description carries "previous_error", your last \
answer could not be applied for that reason: correct it or change the verdict.\
"""

_POINT = {"type": "array", "items": {"type": "number"}}
_ID = {"type": "integer"}
_TARGET = {"anyOf": [_ID, {"type": "string", "enum": ["new", "none", "noise"]}]}


def _object(**properties) -> dict:
    return {"type": "object", "properties": properties, "required": list(properties),
            "additionalProperties": False}


def _op(name: str, **properties) -> dict:
    return _object(op={"type": "string", "const": name}, **properties)


def _shape(name: str, **properties) -> dict:
    return _object(shape={"type": "string", "const": name}, **properties)


ANSWER_SCHEMA = _object(
    verdict={"type": "string", "enum": ["ok", "edit", "unsure"]},
    reasoning={"type": "string"},
    edits={"type": "array", "items": {"anyOf": [
        _op("delete", tree=_ID, to={"type": "string", "enum": ["none", "noise"]}),
        _op("merge", trees={"type": "array", "items": _ID}, into=_ID),
        _op("split_seeds", tree=_ID, seeds={"type": "array", "items": _POINT}),
        _op("split_height", tree=_ID, height={"type": "number"}, to=_TARGET),
        _op("reassign", region={"anyOf": [
            _shape("cluster", seed=_POINT, gap={"type": "number"}),
            _shape("sphere", centre=_POINT, radius={"type": "number"}),
            _shape("cylinder", centre=_POINT, radius={"type": "number"},
                   z_min={"type": "number"}, z_max={"type": "number"}),
            _shape("box", min=_POINT, max=_POINT),
        ]}, **{"from": {"type": "array", "items": _ID}}, to=_TARGET),
    ]}},
)
"""The JSON schema of a reviewer's answer, as :func:`model_reviewer` asks for it."""


def model_reviewer(model: str = "claude-opus-5-5", effort: str = "high", client=None,
                   instructions: str = INSTRUCTIONS):
    """A reviewer that shows each case to a hosted vision-language model.

    Each case is one request: the instructions, the drawing and the
    description, answered as JSON of :data:`ANSWER_SCHEMA`. The drawing and
    the description leave the machine; nothing else of the cloud does.

    Parameters
    ----------
    model
        The model's identifier.
    effort
        How much reasoning the model spends on a case: ``"low"``,
        ``"medium"``, ``"high"``, ``"xhigh"`` or ``"max"``.
    client
        An ``anthropic.Anthropic`` client; None makes one from the
        credentials of the environment.
    instructions
        The standing instructions; :data:`INSTRUCTIONS` unless replaced.

    Returns
    -------
    callable
        ``reviewer(case, image) -> answer`` for :func:`review`. It raises
        ``RuntimeError`` when the model declines a case or its answer is cut
        short, which :func:`review` records as ``failed``. Needs the
        ``anthropic`` package.
    """
    import base64

    if client is None:
        import anthropic
        client = anthropic.Anthropic()
    api = client
    system = [{"type": "text", "text": instructions, "cache_control": {"type": "ephemeral"}}]

    def reviewer(case: dict, image: bytes) -> dict:
        content = [
            {"type": "image", "source": {"type": "base64", "media_type": "image/png",
                                         "data": base64.standard_b64encode(image).decode("ascii")}},
            {"type": "text", "text": "The case:\n" + json.dumps(case, indent=1, sort_keys=True)},
        ]
        # Streamed, so that a long deliberation does not run into a timeout. If the model
        # declines a case, the service may hand it to another model (fallbacks).
        with api.beta.messages.stream(
            model=model,
            max_tokens=32000,
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
            system=system,
            thinking={"type": "adaptive"},
            output_config={"effort": effort,
                           "format": {"type": "json_schema", "schema": ANSWER_SCHEMA}},
            messages=[{"role": "user", "content": content}],
        ) as stream:
            message = stream.get_final_message()
        if message.stop_reason == "refusal":
            raise RuntimeError("the model declined this case")
        if message.stop_reason == "max_tokens":
            raise RuntimeError("the model's answer was cut short")
        text = next((b.text for b in message.content if b.type == "text"), None)
        if text is None:
            raise RuntimeError("the model gave no answer")
        return json.loads(text)

    return reviewer
