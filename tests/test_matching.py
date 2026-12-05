"""Tests for Hungarian matching + error classification (PROJECT_PLAN §8, §11).

Most cases drive `match_from_iou` with a hand-written IoU matrix so the
expected outcome is unambiguous; the box-level wrapper is tested separately.
"""

import numpy as np
import pytest

from alce.data.matching import (
    MatchParams,
    match,
    match_from_iou,
    pairwise_iou,
    small_gt_mask,
)

P = MatchParams(iou_match=0.5, iou_loc=0.75, min_side_px=10)


def run(iou, pred_cls, gt_cls, gt_ignore=None):
    return match_from_iou(np.asarray(iou, dtype=float), pred_cls, gt_cls, P, gt_ignore=gt_ignore)


def assert_consistent(r, n_pred):
    c = r.counts
    assert c.tp + c.fp + c.n_ignored == n_pred
    assert c.tp + c.fn == c.n_gt
    assert c.n_loc + c.n_cls <= c.tp
    assert c.n_dup <= c.fp
    assert len(r.labels) == n_pred


# --- the case from P1-T2 -------------------------------------------------------------------------


def test_greedy_wrong_case_gives_two_tp():
    # P1: 0.70 / 0.60, P2: 0.65 / 0.00. Greedy takes P1-G1 then fails P2 -> 1 TP.
    r = run([[0.70, 0.60], [0.65, 0.00]], ["car", "car"], ["car", "car"])
    assert r.counts.tp == 2
    assert r.counts.fp == 0 and r.counts.fn == 0
    assert r.gt_index == [1, 0]
    assert r.labels == ["loc", "loc"]  # 0.60 and 0.65 are both < 0.75
    assert_consistent(r, 2)


def test_invalid_pairs_never_beat_more_valid_matches():
    # Plain 1-IoU sum prefers P1-G1 (0.99) + P2-G2 (0.40, then cancelled) -> 1 TP.
    # Masking pairs below iou_match gives P1-G2 + P2-G1 -> 2 TP.
    r = run([[0.99, 0.50], [0.50, 0.40]], ["car", "car"], ["car", "car"])
    assert r.counts.tp == 2
    assert r.counts.fn == 0
    assert_consistent(r, 2)


# --- per-label cases -----------------------------------------------------------------------------


def test_exact_tp():
    r = run([[0.9]], ["car"], ["car"])
    assert r.labels == ["tp"]
    assert r.counts.tp == 1 and r.counts.n_loc == 0 and r.counts.n_cls == 0
    assert r.ious[0] == pytest.approx(0.9)


def test_loc_counts_as_tp():
    r = run([[0.6]], ["car"], ["car"])
    assert r.labels == ["loc"]
    assert r.counts.tp == 1 and r.counts.n_loc == 1


def test_cls_counts_as_tp_with_cls_flag():
    r = run([[0.9]], ["pedestrian"], ["rider"])
    assert r.labels == ["cls"]
    assert r.counts.tp == 1 and r.counts.n_cls == 1 and r.counts.n_loc == 0


def test_cls_takes_priority_over_loc():
    r = run([[0.6]], ["truck"], ["car"])
    assert r.labels == ["cls"]
    assert r.counts.n_cls == 1 and r.counts.n_loc == 0


def test_boundaries_are_inclusive():
    r = run([[0.5, 0.0], [0.0, 0.75]], ["car", "car"], ["car", "car"])
    assert r.labels == ["loc", "tp"]  # 0.5 matches; 0.75 is not loc


def test_iou_below_threshold_is_fp_and_fn():
    r = run([[0.49]], ["car"], ["car"])
    assert r.labels == ["fp"]
    assert r.gt_index == [None]
    assert r.counts.fp == 1 and r.counts.fn == 1
    assert r.fn_indices == [0]
    assert_consistent(r, 1)


def test_dup_is_counted_inside_fp():
    r = run([[0.9], [0.8]], ["car", "car"], ["car"])
    assert sorted(r.labels) == ["dup", "tp"]
    assert r.labels[0] == "tp"  # best IoU wins the match
    assert r.counts.fp == 1 and r.counts.n_dup == 1
    assert_consistent(r, 2)


def test_dup_ignores_class():
    r = run([[0.9], [0.7]], ["car", "bus"], ["car"])
    assert r.labels == ["tp", "dup"]


def test_unmatched_box_near_unmatched_gt_is_not_dup():
    # P2 overlaps G1 (matched) only at 0.3 -> plain FP.
    r = run([[0.9], [0.3]], ["car", "car"], ["car"])
    assert r.labels == ["tp", "fp"]
    assert r.counts.n_dup == 0


# --- empty images --------------------------------------------------------------------------------


def test_no_boxes_no_gt():
    r = run(np.zeros((0, 0)), [], [])
    c = r.counts
    assert (c.tp, c.fp, c.fn, c.n_loc, c.n_cls, c.n_dup, c.n_ignored, c.n_gt) == (0,) * 8
    assert r.labels == [] and r.fn_indices == []


def test_no_boxes_only_gt():
    r = run(np.zeros((0, 2)), [], ["car", "bus"])
    assert r.counts.fn == 2 and r.fn_indices == [0, 1]
    assert_consistent(r, 0)


def test_only_boxes_no_gt():
    r = run(np.zeros((2, 0)), ["car", "bus"], [])
    assert r.labels == ["fp", "fp"]
    assert r.counts.fp == 2 and r.counts.n_dup == 0
    assert_consistent(r, 2)


# --- small GT = ignore region (decision 2026-12-06) ----------------------------------------------


def test_box_on_small_gt_is_ignored_not_fp():
    r = run([[0.8]], ["traffic sign"], ["traffic sign"], gt_ignore=[True])
    assert r.labels == ["ignore"]
    assert r.counts.fp == 0 and r.counts.fn == 0 and r.counts.n_ignored == 1
    assert r.counts.n_gt == 0
    assert_consistent(r, 1)


def test_uncovered_small_gt_is_not_fn():
    r = run(np.zeros((0, 2)), [], ["car", "car"], gt_ignore=[True, False])
    assert r.counts.fn == 1
    assert r.fn_indices == [1]  # original GT index, small one skipped
    assert r.counts.n_gt == 1


def test_small_gt_does_not_steal_a_match():
    # P1 overlaps both; must match the valid G2, not the ignored G1.
    r = run([[0.9, 0.6]], ["car"], ["car", "car"], gt_ignore=[True, False])
    assert r.labels == ["loc"]
    assert r.gt_index == [1]


def test_dup_beats_ignore():
    r = run([[0.9, 0.0], [0.8, 0.6]], ["car", "car"], ["car", "car"], gt_ignore=[False, True])
    assert r.labels == ["tp", "dup"]


def test_fn_indices_keep_original_order():
    iou = [[0.0, 0.0, 0.9, 0.0]]
    r = run(iou, ["car"], ["car"] * 4, gt_ignore=[False, True, False, False])
    assert r.fn_indices == [0, 3]


# --- input validation ----------------------------------------------------------------------------


def test_unmappable_class_rejected():
    # Decision 2026-12-06: unmappable boxes are filtered out before matching.
    with pytest.raises(ValueError, match="unmappable"):
        run([[0.9]], [None], ["car"])


def test_shape_mismatch_rejected():
    with pytest.raises(ValueError):
        run([[0.9, 0.1]], ["car"], ["car"])


# --- box-level wrapper ---------------------------------------------------------------------------


def test_pairwise_iou():
    a = np.array([[0, 0, 10, 10], [0, 0, 10, 10], [0, 0, 10, 10]], dtype=float)
    b = np.array([[0, 0, 10, 10], [20, 20, 30, 30], [5, 0, 15, 10]], dtype=float)
    iou = pairwise_iou(a, b)
    assert iou.shape == (3, 3)
    assert iou[0, 0] == pytest.approx(1.0)
    assert iou[0, 1] == pytest.approx(0.0)
    assert iou[0, 2] == pytest.approx(50 / 150)


def test_pairwise_iou_degenerate_and_empty():
    zero = np.array([[5, 5, 5, 5]], dtype=float)
    assert pairwise_iou(zero, zero)[0, 0] == 0.0
    assert pairwise_iou(np.zeros((0, 4)), zero).shape == (0, 1)


def test_small_gt_mask_uses_short_side():
    gt = np.array([[0, 0, 9.9, 50], [0, 0, 10, 50], [0, 0, 50, 9], [0, 0, 10, 10]], dtype=float)
    assert small_gt_mask(gt, min_side_px=10).tolist() == [True, False, True, False]


def test_match_end_to_end():
    gt = np.array([[100, 100, 200, 200], [300, 300, 305, 340], [500, 100, 600, 200]], dtype=float)
    pred = np.array(
        [
            [100, 100, 200, 200],  # tp on G0
            [102, 102, 198, 198],  # dup on G0
            [300, 300, 305, 340],  # on small G1 -> ignore
            [700, 700, 750, 750],  # fp
        ],
        dtype=float,
    )
    r = match(pred, ["car", "car", "pedestrian", "bus"], gt, ["car", "pedestrian", "truck"], P)
    assert r.labels == ["tp", "dup", "ignore", "fp"]
    assert r.fn_indices == [2]
    c = r.counts
    assert (c.tp, c.fp, c.fn, c.n_dup, c.n_ignored, c.n_gt) == (1, 2, 1, 1, 1, 2)


def test_params_from_config():
    p = MatchParams.from_config()
    assert (p.iou_match, p.iou_loc, p.min_side_px) == (0.5, 0.75, 10)
