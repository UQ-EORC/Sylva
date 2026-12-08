# Sylva: LiDAR processing for forest ecology and remote sensing research.
# Copyright (C) 2026 Tim Devereux, The University of Queensland.
# Free software under the GNU General Public License v3.0 or later;
# see the LICENSE file. There is no warranty, to the extent permitted by law.
"""The review of a segmentation: which trees are shown, what a reviewer is
told, and which of its answers are kept."""

import json

import numpy as np
import pytest

from sylva import PointCloud, review, trees


def run(cloud, labels, reviewer, **options):
    """A review in which the 400 points of a stem are enough for a tree."""
    return review.review(cloud, labels, reviewer, rules={"min_points": 100}, **options)


@pytest.fixture
def scene():
    """Two stems 3 m apart, and a clump 4 m up beside the second with a label of its own."""
    k = np.arange(400)
    ring = np.column_stack([0.15 * np.cos(0.7 * k), 0.15 * np.sin(0.7 * k), 12.0 * k / 399])
    clump = np.column_stack([3.4 + 0.01 * np.arange(60), np.zeros(60), np.full(60, 4.0)])
    xyz = np.vstack([ring, ring + [3.0, 0.0, 0.0], clump])
    labels = np.r_[np.full(400, 1), np.full(400, 2), np.full(60, 3)]
    return PointCloud(xyz, {"height": xyz[:, 2].copy()}), labels


def test_suspects_are_chosen_by_rule():
    tree = {"n_points": 9000, "lowest": 0.2, "highest": 15.0, "crown_radius": 3.0, "offset": 0.4}
    report = {"trees": [
        {"tree_id": 1, **tree},
        {"tree_id": 2, **tree, "lowest": 6.0},
        {"tree_id": 3, **tree, "highest": 2.0, "crown_radius": 5.0, "n_points": 120},
        {"tree_id": 4, **tree, "offset": 2.5},
        {"tree_id": 5, **tree},
    ], "contacts": [{"a": 1, "b": 5, "shared_cells": 300, "at": [1.0, 2.0, 3.0]},
                    {"a": 1, "b": 4, "shared_cells": 3, "at": [0.0, 0.0, 0.0]}]}
    found = review.suspects(report)
    assert [s["tree_id"] for s in found] == [3, 1, 2, 5, 4]
    by_id = {s["tree_id"]: " ".join(s["reasons"]) for s in found}
    assert "only 2.0 m tall" in by_id[3] and "120 points" in by_id[3] and "understorey" in by_id[3]
    assert "no stem" in by_id[2] and "two trees under one label" in by_id[4]
    assert "touches tree 5 in 300 cells" in by_id[1] and "tree 4" not in by_id[1]


def test_a_case_says_what_is_in_view_and_is_drawn(scene, tmp_path):
    cloud, labels = scene
    report = trees.segmentation_report(cloud, labels)
    case = review.build_case(cloud, labels, report, 3, ["a reason"])
    assert case["tree"]["tree_id"] == 3 and case["reasons"] == ["a reason"]
    assert [n["tree_id"] for n in case["neighbours"]] == [2], "the first stem is out of view"
    assert case["colours"] == {3: "red", 2: "blue"} and case["max_points"] == 400
    assert case["ground_z"] == pytest.approx(0.0)
    assert case["view"]["min"][0] == pytest.approx(1.9)
    assert case["view"]["max"][2] == pytest.approx(5.5)
    png = review.render_case(cloud, labels, case, tmp_path / "case.png")
    assert png[:8] == b"\x89PNG\r\n\x1a\n" and (tmp_path / "case.png").read_bytes() == png
    with pytest.raises(ValueError, match="no tree 9"):
        review.build_case(cloud, labels, report, 9)


def test_review_keeps_the_edits_that_stand(scene, tmp_path):
    cloud, labels = scene
    seen = []

    def reviewer(case, image):
        seen.append(case["tree"]["tree_id"])
        assert image[:4] == b"\x89PNG"
        return {"verdict": "edit", "reasoning": "a clump beside the blue stem, off the ground",
                "edits": [{"op": "merge", "trees": [3], "into": 2}]}

    done = run(cloud, labels, reviewer, out_dir=tmp_path)
    assert seen == [3], "the two whole stems are not shown"
    (case,) = done["cases"]
    assert case["status"] == "accepted" and case["result"][0]["changed"] == 60
    assert (done["labels"][800:] == 2).all()
    assert (labels[800:] == 3).all(), "the input is left alone"
    assert [t.tree_id for t in done["trees"]] == [1, 2]
    written = json.loads((tmp_path / "edits.json").read_text())
    assert written["edits"][0]["note"].startswith("tree 3: a clump beside")
    # The file written is one the edit commands take, and gives the same labels.
    again, _, _ = trees.apply_edits(cloud, labels, written)
    assert np.array_equal(again, done["labels"])
    assert (tmp_path / "case_3.png").exists()
    assert json.loads((tmp_path / "review.json").read_text())["cases"][0]["verdict"] == "edit"


def test_review_returns_an_answer_that_cannot_stand_and_then_sets_it_aside(scene):
    cloud, labels = scene
    asked = []

    def stubborn(case, image):
        asked.append(case.get("previous_error"))
        return {"verdict": "edit", "reasoning": "",
                "edits": [{"op": "merge", "trees": [3], "into": 1}]}

    done = run(cloud, labels, stubborn, retries=2)
    assert done["cases"][0]["status"] == "rejected" and done["edits"] == []
    assert "names tree 1, which is not part of this case" in done["cases"][0]["error"]
    assert asked[0] is None and len(asked) == 3 and "not part of this case" in asked[1]
    assert np.array_equal(done["labels"], labels) and done["trees"] is None

    def learns(case, image):
        if "previous_error" not in case:
            return {"verdict": "edit", "reasoning": "", "edits": [{"op": "delete", "tree": 7}]}
        assert case["previous_answer"]["edits"][0]["tree"] == 7
        return {"verdict": "edit", "reasoning": "second try",
                "edits": [{"op": "delete", "tree": 3, "to": "none"}]}

    done = run(cloud, labels, learns)
    assert done["cases"][0]["status"] == "accepted" and "error" not in done["cases"][0]
    assert (done["labels"][800:] == 0).all()


def test_review_limits_what_a_reassign_may_move(scene):
    cloud, labels = scene
    box = {"shape": "box", "min": [-9, -9, -9], "max": [9, 9, 99]}
    everything = {"op": "reassign", "region": box, "from": [2, 3], "to": "none"}
    answer = {"verdict": "edit", "reasoning": "", "edits": [everything]}
    done = run(cloud, labels, lambda case, image: answer, retries=0)
    assert done["cases"][0]["status"] == "rejected"
    assert "more than max_points (400)" in done["cases"][0]["error"]
    done = run(cloud, labels, lambda case, image: answer, retries=0, max_points=1000)
    assert done["cases"][0]["status"] == "accepted" and (done["labels"][400:] == 0).all()


def test_review_records_verdicts_failures_and_trees_already_changed(scene, tmp_path):
    cloud, labels = scene
    for verdict, status in [("ok", "no_change"), ("unsure", "unsure")]:
        answer = {"verdict": verdict, "reasoning": "looked", "edits": []}
        done = run(cloud, labels, lambda case, image, a=answer: a)
        assert done["cases"][0]["status"] == status and done["edits"] == []
    done = run(cloud, labels, lambda case, image: {"verdict": "maybe"}, retries=0)
    assert done["cases"][0]["status"] == "rejected"
    assert "`verdict` must be" in done["cases"][0]["error"]

    def broken(case, image):
        raise RuntimeError("the model declined this case")

    done = run(cloud, labels, broken)
    assert done["cases"][0]["status"] == "failed" and "declined" in done["cases"][0]["error"]

    # Chosen by hand: the merge of the first case changes tree 2, which is then not shown.
    def merge(case, image):
        return {"verdict": "edit", "reasoning": "",
                "edits": [{"op": "merge", "trees": [3], "into": 2}]}

    done = run(cloud, labels, merge, only=[3, 2, 1])
    assert [c["status"] for c in done["cases"]] == ["accepted", "skipped", "rejected"]
    assert "not part of this case" in done["cases"][2]["error"]
    # Without a reviewer the cases are prepared and nothing is asked.
    done = run(cloud, labels, None, out_dir=tmp_path)
    assert [c["status"] for c in done["cases"]] == ["prepared"]
    assert (tmp_path / "case_3.png").exists()
    assert json.loads((tmp_path / "edits.json").read_text()) == {"edits": []}


def test_the_answer_schema_is_closed_and_covers_the_edits():
    def objects(node):
        if isinstance(node, dict):
            if node.get("type") == "object":
                yield node
            for v in node.values():
                yield from objects(v)
        elif isinstance(node, list):
            for v in node:
                yield from objects(v)

    found = list(objects(review.ANSWER_SCHEMA))
    assert len(found) == 10
    for o in found:
        assert o["additionalProperties"] is False and o["required"] == list(o["properties"])
    ops = [o["properties"]["op"]["const"] for o in found if "op" in o["properties"]]
    assert ops == ["delete", "merge", "split_seeds", "split_height", "reassign"]
    for op in ops:
        assert f'"op": "{op}"' in review.INSTRUCTIONS


def test_the_model_reviewer_sends_the_drawing_and_reads_the_answer(scene):
    cloud, labels = scene

    class Block:
        def __init__(self, type, text=None):
            self.type, self.text = type, text

    class Message:
        def __init__(self, stop_reason, content):
            self.stop_reason, self.content = stop_reason, content

    class Stream:
        def __init__(self, message):
            self.message = message

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def get_final_message(self):
            return self.message

    class Client:
        """Stands in for the service: records the request and plays back a message."""

        def __init__(self, message):
            self.requests, self.message = [], message
            self.beta = self.messages = self

        def stream(self, **request):
            self.requests.append(request)
            return Stream(self.message)

    answer = {"verdict": "edit", "reasoning": "off the ground",
              "edits": [{"op": "delete", "tree": 3, "to": "none"}]}
    client = Client(Message("end_turn", [Block("thinking"), Block("text", json.dumps(answer))]))
    done = run(cloud, labels, review.model_reviewer(client=client, effort="medium"))
    assert done["cases"][0]["status"] == "accepted" and (done["labels"][800:] == 0).all()
    (request,) = client.requests
    assert request["model"] == "claude-opus-5-5" and request["thinking"] == {"type": "adaptive"}
    assert request["output_config"]["effort"] == "medium"
    assert request["output_config"]["format"] == {"type": "json_schema",
                                                  "schema": review.ANSWER_SCHEMA}
    assert request["system"][0]["text"] == review.INSTRUCTIONS
    image, text = request["messages"][0]["content"]
    assert image["type"] == "image" and image["source"]["media_type"] == "image/png"
    assert json.loads(text["text"].split("\n", 1)[1])["tree"]["tree_id"] == 3

    for stop, says in [("refusal", "declined"), ("max_tokens", "cut short")]:
        client = Client(Message(stop, []))
        done = run(cloud, labels, review.model_reviewer(client=client))
        assert done["cases"][0]["status"] == "failed" and says in done["cases"][0]["error"]
