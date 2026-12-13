"""One-to-one assignment with dummy rows and columns (PROJECT_PLAN §4.1).

The cost matrix is square, size (P + G):

                 G real columns            P dummy columns
    P rows   [ pair cost or FORBIDDEN | unmatched_cost on diagonal ]
    G rows   [ unmatched_cost on diag | 0                          ]

A prediction either takes a real GT column (allowed pair) or its own dummy column; a GT is
either taken or absorbed by its own dummy row. So the solver never has to "remove pairs after
the fact": invalid pairs are simply not available. With 2 x unmatched_cost larger than any
allowed pair cost, every allowed pair that can be added is added.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment

FORBIDDEN_COST = 1e6


@dataclass(frozen=True)
class Assignment:
    pairs: tuple[tuple[int, int], ...]  # (prediction index, GT index), sorted by prediction
    unmatched_predictions: tuple[int, ...]
    unmatched_ground_truth: tuple[int, ...]


def assign_with_dummies(
    iou_matrix: np.ndarray,
    predicted_classes: Sequence[int],
    ground_truth_classes: Sequence[int],
    minimum_iou: float,
    class_mismatch_penalty: float,
    unmatched_cost: float,
    require_same_class: bool = False,
) -> Assignment:
    """Minimum-cost assignment; pair cost = 1 - IoU + penalty * (classes differ).

    Allowed pairs have IoU >= minimum_iou (and the same class if `require_same_class`).
    """
    prediction_count, ground_truth_count = len(predicted_classes), len(ground_truth_classes)
    iou_matrix = np.asarray(iou_matrix, dtype=np.float64).reshape(
        prediction_count, ground_truth_count
    )
    if prediction_count == 0 or ground_truth_count == 0:
        return Assignment((), tuple(range(prediction_count)), tuple(range(ground_truth_count)))
    largest_pair_cost = 1.0 - minimum_iou + (0.0 if require_same_class else class_mismatch_penalty)
    if 2 * unmatched_cost <= largest_pair_cost:
        raise ValueError(
            f"unmatched_cost {unmatched_cost} too small: 2 x it must exceed the largest allowed "
            f"pair cost {largest_pair_cost}"
        )

    class_differs = np.asarray(predicted_classes)[:, None] != np.asarray(ground_truth_classes)[None]
    allowed = iou_matrix >= minimum_iou
    if require_same_class:
        allowed &= ~class_differs
    pair_cost = 1.0 - iou_matrix + class_mismatch_penalty * class_differs
    size = prediction_count + ground_truth_count
    cost = np.zeros((size, size))
    cost[:prediction_count, :ground_truth_count] = np.where(allowed, pair_cost, FORBIDDEN_COST)
    prediction_dummies = np.full((prediction_count, prediction_count), FORBIDDEN_COST)
    np.fill_diagonal(prediction_dummies, unmatched_cost)
    cost[:prediction_count, ground_truth_count:] = prediction_dummies
    ground_truth_dummies = np.full((ground_truth_count, ground_truth_count), FORBIDDEN_COST)
    np.fill_diagonal(ground_truth_dummies, unmatched_cost)
    cost[prediction_count:, :ground_truth_count] = ground_truth_dummies

    rows, columns = linear_sum_assignment(cost)
    pairs = []
    for row, column in zip(rows, columns, strict=True):
        if row < prediction_count and column < ground_truth_count:
            if not allowed[row, column]:  # cannot happen while a dummy is always available
                raise AssertionError("assignment used a forbidden pair")
            pairs.append((int(row), int(column)))
    pairs.sort()
    matched_predictions = {pair[0] for pair in pairs}
    matched_ground_truth = {pair[1] for pair in pairs}
    return Assignment(
        pairs=tuple(pairs),
        unmatched_predictions=tuple(
            index for index in range(prediction_count) if index not in matched_predictions
        ),
        unmatched_ground_truth=tuple(
            index for index in range(ground_truth_count) if index not in matched_ground_truth
        ),
    )
