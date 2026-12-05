"""Tests for Hungarian matching + error classification (PROJECT_PLAN §8, §11).

Most cases drive `match_boxes_from_iou_matrix` with a hand-written IoU matrix so the
expected outcome is unambiguous; the box-level wrapper is tested separately.
"""

import numpy as np
import pytest

from alce.data.matching import (
    MatchingParameters,
    match_boxes,
    match_boxes_from_iou_matrix,
    pairwise_iou,
    small_ground_truth_mask,
)

PARAMETERS = MatchingParameters(
    iou_match_threshold=0.5, iou_localization_threshold=0.75, minimum_side_pixels=10
)


def run_matching(iou_matrix, predicted_classes, ground_truth_classes, ground_truth_ignored=None):
    return match_boxes_from_iou_matrix(
        np.asarray(iou_matrix, dtype=float),
        predicted_classes,
        ground_truth_classes,
        PARAMETERS,
        ground_truth_ignored=ground_truth_ignored,
    )


def assert_counts_consistent(result, box_count):
    counts = result.counts
    assert counts.tp + counts.fp + counts.n_ignored == box_count
    assert counts.tp + counts.fn == counts.n_gt
    assert counts.n_loc + counts.n_cls <= counts.tp
    assert counts.n_dup <= counts.fp
    assert len(result.box_labels) == box_count


# --- the case from P1-T2 -------------------------------------------------------------------------


def test_greedy_wrong_case_gives_two_true_positives():
    # P1: 0.70 / 0.60, P2: 0.65 / 0.00. Greedy takes P1-G1 then fails P2 -> 1 TP.
    result = run_matching([[0.70, 0.60], [0.65, 0.00]], ["car", "car"], ["car", "car"])
    assert result.counts.tp == 2
    assert result.counts.fp == 0 and result.counts.fn == 0
    assert result.matched_ground_truth_index == [1, 0]
    assert result.box_labels == ["loc", "loc"]  # 0.60 and 0.65 are both < 0.75
    assert_counts_consistent(result, 2)


def test_invalid_pairs_never_beat_more_valid_matches():
    # Plain 1-IoU sum prefers P1-G1 (0.99) + P2-G2 (0.40, then cancelled) -> 1 TP.
    # Masking pairs below the match threshold gives P1-G2 + P2-G1 -> 2 TP.
    result = run_matching([[0.99, 0.50], [0.50, 0.40]], ["car", "car"], ["car", "car"])
    assert result.counts.tp == 2
    assert result.counts.fn == 0
    assert_counts_consistent(result, 2)


# --- per-label cases -----------------------------------------------------------------------------


def test_exact_true_positive():
    result = run_matching([[0.9]], ["car"], ["car"])
    assert result.box_labels == ["tp"]
    assert result.counts.tp == 1 and result.counts.n_loc == 0 and result.counts.n_cls == 0
    assert result.box_ious[0] == pytest.approx(0.9)


def test_localization_error_counts_as_true_positive():
    result = run_matching([[0.6]], ["car"], ["car"])
    assert result.box_labels == ["loc"]
    assert result.counts.tp == 1 and result.counts.n_loc == 1


def test_class_error_counts_as_true_positive_with_flag():
    result = run_matching([[0.9]], ["pedestrian"], ["rider"])
    assert result.box_labels == ["cls"]
    assert result.counts.tp == 1 and result.counts.n_cls == 1 and result.counts.n_loc == 0


def test_class_error_takes_priority_over_localization_error():
    result = run_matching([[0.6]], ["truck"], ["car"])
    assert result.box_labels == ["cls"]
    assert result.counts.n_cls == 1 and result.counts.n_loc == 0


def test_thresholds_are_inclusive():
    result = run_matching([[0.5, 0.0], [0.0, 0.75]], ["car", "car"], ["car", "car"])
    assert result.box_labels == ["loc", "tp"]  # 0.5 matches; 0.75 is not loc


def test_iou_below_threshold_is_false_positive_and_false_negative():
    result = run_matching([[0.49]], ["car"], ["car"])
    assert result.box_labels == ["fp"]
    assert result.matched_ground_truth_index == [None]
    assert result.counts.fp == 1 and result.counts.fn == 1
    assert result.false_negative_indices == [0]
    assert_counts_consistent(result, 1)


def test_duplicate_is_counted_inside_false_positives():
    result = run_matching([[0.9], [0.8]], ["car", "car"], ["car"])
    assert sorted(result.box_labels) == ["dup", "tp"]
    assert result.box_labels[0] == "tp"  # best IoU wins the match
    assert result.counts.fp == 1 and result.counts.n_dup == 1
    assert_counts_consistent(result, 2)


def test_duplicate_ignores_class():
    result = run_matching([[0.9], [0.7]], ["car", "bus"], ["car"])
    assert result.box_labels == ["tp", "dup"]


def test_weak_overlap_with_matched_ground_truth_is_not_duplicate():
    result = run_matching([[0.9], [0.3]], ["car", "car"], ["car"])
    assert result.box_labels == ["tp", "fp"]
    assert result.counts.n_dup == 0


# --- empty images --------------------------------------------------------------------------------


def test_no_boxes_and_no_ground_truth():
    result = run_matching(np.zeros((0, 0)), [], [])
    counts = result.counts
    all_counts = (
        counts.tp,
        counts.fp,
        counts.fn,
        counts.n_loc,
        counts.n_cls,
        counts.n_dup,
        counts.n_ignored,
        counts.n_gt,
    )
    assert all_counts == (0,) * 8
    assert result.box_labels == [] and result.false_negative_indices == []


def test_no_boxes_only_ground_truth():
    result = run_matching(np.zeros((0, 2)), [], ["car", "bus"])
    assert result.counts.fn == 2 and result.false_negative_indices == [0, 1]
    assert_counts_consistent(result, 0)


def test_only_boxes_no_ground_truth():
    result = run_matching(np.zeros((2, 0)), ["car", "bus"], [])
    assert result.box_labels == ["fp", "fp"]
    assert result.counts.fp == 2 and result.counts.n_dup == 0
    assert_counts_consistent(result, 2)


# --- small GT = ignore region (decision 2026-12-06) ----------------------------------------------


def test_box_on_small_ground_truth_is_ignored_not_false_positive():
    result = run_matching([[0.8]], ["traffic sign"], ["traffic sign"], ground_truth_ignored=[True])
    assert result.box_labels == ["ignore"]
    assert result.counts.fp == 0 and result.counts.fn == 0 and result.counts.n_ignored == 1
    assert result.counts.n_gt == 0
    assert_counts_consistent(result, 1)


def test_uncovered_small_ground_truth_is_not_false_negative():
    result = run_matching(np.zeros((0, 2)), [], ["car", "car"], ground_truth_ignored=[True, False])
    assert result.counts.fn == 1
    assert result.false_negative_indices == [1]  # original GT index, small one skipped
    assert result.counts.n_gt == 1


def test_small_ground_truth_does_not_steal_a_match():
    result = run_matching([[0.9, 0.6]], ["car"], ["car", "car"], ground_truth_ignored=[True, False])
    assert result.box_labels == ["loc"]
    assert result.matched_ground_truth_index == [1]


def test_duplicate_takes_priority_over_ignore():
    result = run_matching(
        [[0.9, 0.0], [0.8, 0.6]], ["car", "car"], ["car", "car"], ground_truth_ignored=[False, True]
    )
    assert result.box_labels == ["tp", "dup"]


def test_false_negative_indices_keep_original_order():
    result = run_matching(
        [[0.0, 0.0, 0.9, 0.0]],
        ["car"],
        ["car"] * 4,
        ground_truth_ignored=[False, True, False, False],
    )
    assert result.false_negative_indices == [0, 3]


# --- input validation ----------------------------------------------------------------------------


def test_unmappable_class_rejected():
    # Decision 2026-12-06: unmappable boxes are filtered out before matching.
    with pytest.raises(ValueError, match="unmappable"):
        run_matching([[0.9]], [None], ["car"])


def test_shape_mismatch_rejected():
    with pytest.raises(ValueError):
        run_matching([[0.9, 0.1]], ["car"], ["car"])


# --- box-level wrapper ---------------------------------------------------------------------------


def test_pairwise_iou():
    first = np.array([[0, 0, 10, 10], [0, 0, 10, 10], [0, 0, 10, 10]], dtype=float)
    second = np.array([[0, 0, 10, 10], [20, 20, 30, 30], [5, 0, 15, 10]], dtype=float)
    iou_matrix = pairwise_iou(first, second)
    assert iou_matrix.shape == (3, 3)
    assert iou_matrix[0, 0] == pytest.approx(1.0)
    assert iou_matrix[0, 1] == pytest.approx(0.0)
    assert iou_matrix[0, 2] == pytest.approx(50 / 150)


def test_pairwise_iou_zero_area_and_empty():
    zero_area_box = np.array([[5, 5, 5, 5]], dtype=float)
    assert pairwise_iou(zero_area_box, zero_area_box)[0, 0] == 0.0
    assert pairwise_iou(np.zeros((0, 4)), zero_area_box).shape == (0, 1)


def test_small_ground_truth_mask_uses_short_side():
    boxes = np.array([[0, 0, 9.9, 50], [0, 0, 10, 50], [0, 0, 50, 9], [0, 0, 10, 10]], dtype=float)
    assert small_ground_truth_mask(boxes, minimum_side_pixels=10).tolist() == [
        True,
        False,
        True,
        False,
    ]


def test_match_boxes_end_to_end():
    ground_truth = np.array(
        [[100, 100, 200, 200], [300, 300, 305, 340], [500, 100, 600, 200]], dtype=float
    )
    predicted = np.array(
        [
            [100, 100, 200, 200],  # tp on G0
            [102, 102, 198, 198],  # dup on G0
            [300, 300, 305, 340],  # on small G1 -> ignore
            [700, 700, 750, 750],  # fp
        ],
        dtype=float,
    )
    result = match_boxes(
        predicted,
        ["car", "car", "pedestrian", "bus"],
        ground_truth,
        ["car", "pedestrian", "truck"],
        PARAMETERS,
    )
    assert result.box_labels == ["tp", "dup", "ignore", "fp"]
    assert result.false_negative_indices == [2]
    counts = result.counts
    assert (counts.tp, counts.fp, counts.fn, counts.n_dup, counts.n_ignored, counts.n_gt) == (
        1,
        2,
        1,
        1,
        1,
        2,
    )


def test_parameters_from_configuration():
    parameters = MatchingParameters.from_configuration()
    assert (
        parameters.iou_match_threshold,
        parameters.iou_localization_threshold,
        parameters.minimum_side_pixels,
    ) == (0.5, 0.75, 10)
