"""Review desk comparisons: edits made in CVAT and scoring against ground truth."""

import json

import pytest

from alce.review_desk.compare import Box, compare_edits, load_truth_labels, score_against_truth


def test_compare_edits_counts_each_kind_of_change():
    machine = [
        Box("car", 0, 0, 100, 100),  # kept
        Box("car", 200, 0, 300, 100),  # moved
        Box("truck", 400, 0, 500, 100),  # relabeled to bus
        Box("car", 600, 0, 700, 100),  # deleted
    ]
    final = [
        Box("car", 0, 0, 100, 100),
        Box("car", 210, 0, 310, 100),
        Box("bus", 400, 0, 500, 100),
        Box("pedestrian", 800, 0, 830, 90),  # added
    ]
    edits = compare_edits(machine, final)
    assert (edits["unchanged"], edits["adjusted"], edits["relabeled"]) == (1, 1, 1)
    assert (edits["deleted"], edits["added"]) == (1, 1)
    assert edits["added_boxes"][0][4] == "pedestrian"


def test_compare_edits_from_an_empty_task_counts_everything_as_added():
    edits = compare_edits([], [Box("car", 0, 0, 10, 10), Box("car", 20, 0, 30, 10)])
    assert edits["added"] == 2 and edits["deleted"] == 0


def test_score_against_truth_uses_class_and_half_overlap():
    truth = [Box("car", 0, 0, 100, 100), Box("pedestrian", 200, 0, 230, 90)]
    boxes = [Box("car", 5, 5, 100, 100), Box("truck", 200, 0, 230, 90), Box("car", 500, 0, 520, 20)]
    score = score_against_truth(boxes, truth)
    assert (score["correct"], score["missed"], score["extra"]) == (1, 1, 2)
    assert score["error_rate"] == pytest.approx(1.5)
    assert score["missed_boxes"][0][4] == "pedestrian"


def test_load_truth_labels_maps_bdd_names_and_skips_other_shapes(tmp_path):
    path = tmp_path / "labels.json"
    path.write_text(
        json.dumps(
            [
                {
                    "name": "abc.jpg",
                    "labels": [
                        {"category": "person", "box2d": {"x1": 1, "y1": 2, "x2": 3, "y2": 4}},
                        {"category": "motor", "box2d": {"x1": 1, "y1": 2, "x2": 3, "y2": 4}},
                        {"category": "drivable area", "poly2d": []},
                    ],
                }
            ]
        )
    )
    labels = load_truth_labels(path)
    assert [box.label for box in labels["abc"]] == ["pedestrian", "motorcycle"]
    assert load_truth_labels(tmp_path / "missing.json") == {}
