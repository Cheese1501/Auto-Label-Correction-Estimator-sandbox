import numpy as np
import pandas as pd

from alce.data.schema import CLASS_ID_BY_NAME
from alce.evaluation.weak_detector import (
    coco_to_bdd_class_ids,
    map_detections,
    paired_mean_difference,
    summarize_weak_detector,
)

COCO_NAMES = {0: "person", 1: "bicycle", 2: "car", 11: "stop sign", 15: "cat", 9: "traffic light"}


def test_coco_classes_map_to_bdd_and_others_are_dropped():
    mapping = coco_to_bdd_class_ids(COCO_NAMES)
    assert mapping == {
        0: CLASS_ID_BY_NAME["pedestrian"],
        1: CLASS_ID_BY_NAME["bicycle"],
        2: CLASS_ID_BY_NAME["car"],
        11: CLASS_ID_BY_NAME["traffic sign"],
        9: CLASS_ID_BY_NAME["traffic light"],
    }


def test_map_detections_keeps_mapped_classes_only():
    mapping = coco_to_bdd_class_ids(COCO_NAMES)
    boxes = np.array([[0, 0, 10, 10], [5, 5, 20, 20], [1, 1, 3, 3]], dtype=float)
    kept_boxes, confidences, class_ids = map_detections(
        boxes, np.array([0.9, 0.8, 0.7]), np.array([2, 15, 0]), mapping
    )
    assert kept_boxes.tolist() == [[0, 0, 10, 10], [1, 1, 3, 3]]
    assert confidences.tolist() == [0.9, 0.7]
    assert class_ids.tolist() == [CLASS_ID_BY_NAME["car"], CLASS_ID_BY_NAME["pedestrian"]]


def test_map_detections_with_nothing_detected():
    kept_boxes, confidences, class_ids = map_detections(
        np.zeros((0, 4)), np.zeros(0), np.zeros(0), {0: 0}
    )
    assert kept_boxes.shape == (0, 4) and confidences.size == 0 and class_ids.size == 0


def test_paired_mean_difference_interval_contains_the_mean():
    first = np.array([0.1, 0.2, 0.0, 0.3])
    second = first + np.array([0.5, 0.4, 0.6, 0.5])
    result = paired_mean_difference(first, second, resamples=500)
    assert result["mean"] == 0.5
    assert result["low"] <= 0.5 <= result["high"]
    assert result["share_higher"] == 1.0 and result["images"] == 4


def test_summary_reports_each_set_and_the_paired_difference():
    rows = pd.DataFrame(
        {
            "image_id": ["a", "a", "b", "b"],
            "controlled_set": ["good"] * 4,
            "detector": ["fine_tuned", "coco_untuned"] * 2,
            "n_prelabels": [5, 2, 7, 1],
            "effort_true": [0.0, 0.6, 0.1, 0.9],
            "effort_predicted": [0.1, 0.5, 0.2, 0.7],
            "effort_level_true": ["Low", "High", "Low", "High"],
            "effort_level_predicted": ["Low", "High", "Low", "High"],
            "route": ["CORRECTION", "MANUAL", "CORRECTION", "MANUAL"],
            "critical_miss": [False, True, False, False],
        }
    )
    summary = summarize_weak_detector(rows, "fine_tuned", "coco_untuned")
    good = summary["good"]
    assert good["detectors"]["coco_untuned"]["effort_true_mean"] == 0.75
    assert good["weak_minus_fine_tuned"]["effort_true"]["mean"] == 0.7
    assert good["weak_minus_fine_tuned"]["effort_true"]["share_higher"] == 1.0


def test_controlled_set_summary_pools_sets_and_routes():
    from alce.evaluation.retake_report import controlled_set_summary

    rows = pd.DataFrame(
        {
            "controlled_set": ["good", "good", "bad", "bad"],
            "proxy_corr": [65.0, 20.0, 45.0, 30.0],
            "effort": [0.0, 0.1, 0.9, 0.7],
            "effort_predicted": [0.1, 0.2, 0.8, 0.5],
            "effort_level": ["Low", "Low", "High", "High"],
            "effort_level_predicted": ["Low", "Low", "High", "Medium"],
            "route": ["CORRECTION", "CORRECTION", "MANUAL", "CORRECTION"],
            "oracle_route": ["ACCEPT", "ACCEPT", "MANUAL", "CORRECTION"],
        }
    )
    summary = controlled_set_summary(rows)
    assert summary["auroc_bad_vs_good"]["effort_true"] == 1.0
    assert summary["auroc_bad_vs_good"]["old_correction_seconds"] == 0.5
    assert summary["sets"]["bad"]["route_shares"] == {"MANUAL": 0.5, "CORRECTION": 0.5}
