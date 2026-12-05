"""P1-T3: Q_proxy, T_proxy, fn_boxes, box_labels (PROJECT_PLAN §8, §11)."""

import json

import numpy as np
import pyarrow as pa
import pytest

from alce.data.bdd_labels import BDDImage, GroundTruthBox
from alce.data.matching import MatchingParameters
from alce.data.schemas import TARGETS_SCHEMA, validate_table
from alce.data.targets import (
    TimeCostCoefficients,
    build_targets_table,
    compute_image_targets,
    compute_q_proxy,
    compute_t_proxy,
)

MATCHING_PARAMETERS = MatchingParameters(
    iou_match_threshold=0.5, iou_localization_threshold=0.75, minimum_side_pixels=10
)
PRIOR_COEFFICIENTS = TimeCostCoefficients(
    fixed_seconds=10,
    seconds_per_false_positive=3,
    seconds_per_localization_error=6,
    seconds_per_class_error=4,
    seconds_per_false_negative=25,
    seconds_per_true_positive=2,
    version="prior-v1",
)
IMAGE_WIDTH, IMAGE_HEIGHT = 1280, 720


# --- Q_proxy -------------------------------------------------------------------------------------


def test_q_proxy_of_empty_image_is_one():
    assert compute_q_proxy(tp=0, fp=0, fn=0, n_loc=0, n_cls=0) == 1.0


def test_q_proxy_perfect():
    assert compute_q_proxy(tp=5, fp=0, fn=0, n_loc=0, n_cls=0) == 1.0


def test_q_proxy_only_errors_is_zero():
    assert compute_q_proxy(tp=0, fp=3, fn=0, n_loc=0, n_cls=0) == 0.0
    assert compute_q_proxy(tp=0, fp=0, fn=2, n_loc=0, n_cls=0) == 0.0


def test_q_proxy_localization_and_class_errors_are_half_penalties():
    assert compute_q_proxy(tp=1, fp=0, fn=0, n_loc=1, n_cls=0) == pytest.approx(2 / 2.5)
    assert compute_q_proxy(tp=1, fp=0, fn=0, n_loc=0, n_cls=1) == pytest.approx(2 / 2.5)


def test_q_proxy_mixed():
    # 2*4 / (8 + 1 + 2 + 0.5 + 0.5)
    assert compute_q_proxy(tp=4, fp=1, fn=2, n_loc=1, n_cls=1) == pytest.approx(8 / 12)


# --- T_proxy -------------------------------------------------------------------------------------


def test_t_proxy_known_coefficients():
    # 10 + 3*1 + 6*2 + 4*1 + 25*3 + 2*5
    t_proxy = compute_t_proxy(tp=5, fp=1, fn=3, n_loc=2, n_cls=1, coefficients=PRIOR_COEFFICIENTS)
    assert t_proxy == 10 + 3 + 12 + 4 + 75 + 10


def test_t_proxy_of_empty_image_is_fixed_seconds():
    t_proxy = compute_t_proxy(tp=0, fp=0, fn=0, n_loc=0, n_cls=0, coefficients=PRIOR_COEFFICIENTS)
    assert t_proxy == 10


def test_coefficients_from_configuration():
    assert TimeCostCoefficients.from_configuration() == PRIOR_COEFFICIENTS


# --- one image -----------------------------------------------------------------------------------


def ground_truth(x1, y1, x2, y2, category):
    return GroundTruthBox(x1, y1, x2, y2, category, occluded=False, truncated=False, label_id=0)


def make_image(boxes, image_id="image"):
    return BDDImage(image_id, f"{image_id}.jpg", "daytime", "clear", "city street", tuple(boxes))


def make_prelabels(rows):
    """rows: (box_id, x1, y1, x2, y2, bdd_cls) in pixels -> (ids, normalised cx,cy,w,h, classes)."""
    box_ids = np.array([row[0] for row in rows], dtype=int)
    corners = np.array([row[1:5] for row in rows], dtype=float).reshape(-1, 4)
    normalized_center = np.stack(
        [
            (corners[:, 0] + corners[:, 2]) / 2 / IMAGE_WIDTH,
            (corners[:, 1] + corners[:, 3]) / 2 / IMAGE_HEIGHT,
            (corners[:, 2] - corners[:, 0]) / IMAGE_WIDTH,
            (corners[:, 3] - corners[:, 1]) / IMAGE_HEIGHT,
        ],
        axis=1,
    )
    return box_ids, normalized_center, [row[5] for row in rows]


def test_image_targets_counts_labels_and_false_negative_boxes():
    image = make_image(
        [
            ground_truth(100, 100, 200, 200, "car"),  # matched exactly by box 7
            ground_truth(400, 100, 500, 300, "rider"),  # matched by a pedestrian box -> cls
            ground_truth(640, 360, 704, 432, "traffic sign"),  # missed -> FN
            ground_truth(900, 100, 905, 150, "traffic light"),  # 5 px wide -> ignore region
        ]
    )
    box_ids, boxes, box_classes = make_prelabels(
        [
            (7, 100, 100, 200, 200, "car"),
            (3, 400, 100, 500, 300, "pedestrian"),
            (9, 102, 102, 198, 198, "car"),  # duplicate of box 7
            (4, 1000, 600, 1100, 700, "truck"),  # false positive
        ]
    )
    row = compute_image_targets(
        image, box_ids, boxes, box_classes, MATCHING_PARAMETERS, PRIOR_COEFFICIENTS
    )
    assert (row["tp"], row["fp"], row["fn"]) == (2, 2, 1)
    assert (row["n_loc"], row["n_cls"], row["n_dup"]) == (0, 1, 1)
    assert (row["n_gt"], row["n_ignored"]) == (3, 0)
    assert row["q_proxy"] == pytest.approx(4 / (4 + 2 + 1 + 0.5))
    assert row["t_proxy"] == 10 + 3 * 2 + 4 * 1 + 25 * 1 + 2 * 2
    assert row["t_proxy_version"] == "prior-v1"

    [false_negative] = json.loads(row["fn_boxes"])
    assert false_negative[4] == "traffic sign"
    assert false_negative[:4] == pytest.approx(
        [672 / IMAGE_WIDTH, 396 / IMAGE_HEIGHT, 64 / IMAGE_WIDTH, 72 / IMAGE_HEIGHT]
    )

    box_labels = json.loads(row["box_labels"])
    assert set(box_labels) == {"7", "3", "9", "4"}  # keyed by box_id, not position
    assert box_labels["7"][0] == "tp" and box_labels["7"][1] == pytest.approx(1.0)
    assert box_labels["3"][0] == "cls"
    assert box_labels["9"][0] == "dup"
    assert box_labels["4"] == ["fp", 0.0]


def test_image_without_prelabels_is_all_false_negatives():
    image = make_image(
        [ground_truth(100, 100, 200, 200, "car"), ground_truth(300, 100, 400, 200, "bus")]
    )
    row = compute_image_targets(image, *make_prelabels([]), MATCHING_PARAMETERS, PRIOR_COEFFICIENTS)
    assert (row["tp"], row["fp"], row["fn"]) == (0, 0, 2)
    assert row["q_proxy"] == 0.0
    assert json.loads(row["box_labels"]) == {}
    assert len(json.loads(row["fn_boxes"])) == 2


def test_empty_image_without_ground_truth_or_boxes():
    row = compute_image_targets(
        make_image([]), *make_prelabels([]), MATCHING_PARAMETERS, PRIOR_COEFFICIENTS
    )
    assert row["q_proxy"] == 1.0 and row["t_proxy"] == 10
    assert json.loads(row["fn_boxes"]) == []


# --- table ---------------------------------------------------------------------------------------


def make_yolo_predictions_table(image_id, rows, is_prelabel=True):
    box_ids, boxes, box_classes = make_prelabels(rows)
    box_count = len(box_ids)
    return pa.table(
        {
            "image_id": [image_id] * box_count,
            "box_id": box_ids.tolist(),
            "head": ["o2o"] * box_count,
            "cx": boxes[:, 0].tolist(),
            "cy": boxes[:, 1].tolist(),
            "w": boxes[:, 2].tolist(),
            "h": boxes[:, 3].tolist(),
            "conf": [0.9] * box_count,
            "coco_cls": [2] * box_count,
            "bdd_cls": box_classes,
            "top2_margin": [0.5] * box_count,
            "cls_entropy": [0.1] * box_count,
            "is_prelabel": [is_prelabel] * box_count,
        }
    )


def test_targets_table_uses_only_prelabel_rows_and_all_images():
    image_a = make_image([ground_truth(100, 100, 200, 200, "car")], image_id="a")
    image_b = make_image([ground_truth(100, 100, 200, 200, "car")], image_id="b")
    yolo_predictions = pa.concat_tables(
        [
            make_yolo_predictions_table("a", [(0, 100, 100, 200, 200, "car")]),
            make_yolo_predictions_table(
                "a", [(1, 500, 500, 600, 600, "car")], is_prelabel=False
            ),  # not a pre-label -> not matched
        ]
    )
    table = build_targets_table(
        [image_a, image_b], yolo_predictions, MATCHING_PARAMETERS, PRIOR_COEFFICIENTS
    )
    validate_table(table, TARGETS_SCHEMA)
    rows = {row["image_id"]: row for row in table.to_pylist()}
    assert rows["a"]["tp"] == 1 and rows["a"]["fp"] == 0
    assert rows["b"]["fn"] == 1  # image b has no YOLO rows at all


def test_targets_table_rejects_unknown_image():
    yolo_predictions = make_yolo_predictions_table("zzz", [(0, 1, 1, 50, 50, "car")])
    with pytest.raises(ValueError, match="zzz"):
        build_targets_table(
            [make_image([])], yolo_predictions, MATCHING_PARAMETERS, PRIOR_COEFFICIENTS
        )
