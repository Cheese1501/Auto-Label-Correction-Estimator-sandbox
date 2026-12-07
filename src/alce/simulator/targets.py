"""Build targets.parquet from pre-labels and GT (PROJECT_PLAN §4.5).

GT is read here and in evaluation only; targets never join the inference features.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
import pyarrow as pa

from alce.data.schema import CLASS_ID_BY_NAME, CRITICAL_CLASSES, TARGETS_SCHEMA
from alce.matching.taxonomy import MatchingParameters, classify_operations, quality_score
from alce.simulator.cost import (
    CostProfile,
    correction_cost,
    manual_cost,
    oracle_route,
)

BOX_COLUMNS = ["x1", "y1", "x2", "y2"]
CRITICAL_CLASS_IDS = frozenset(CLASS_ID_BY_NAME[name] for name in CRITICAL_CLASSES)


def build_image_targets(
    predicted_boxes,
    predicted_classes: Sequence[int],
    ground_truth_boxes,
    ground_truth_classes: Sequence[int],
    parameters: MatchingParameters,
    profile: CostProfile,
) -> dict:
    operations = classify_operations(
        predicted_boxes, predicted_classes, ground_truth_boxes, ground_truth_classes, parameters
    )
    quality = quality_score(
        predicted_boxes, predicted_classes, ground_truth_boxes, ground_truth_classes, parameters
    )
    prediction_count, ground_truth_count = len(predicted_classes), len(ground_truth_classes)
    cost_correction = float(
        correction_cost(
            profile,
            prediction_count,
            operations.n_add,
            operations.n_delete,
            operations.n_resize,
            operations.n_relabel,
        )
    )
    cost_manual = float(manual_cost(profile, ground_truth_count))
    bad = operations.bad
    return {
        "n_pred": prediction_count,
        "n_gt": ground_truth_count,
        "n_add": operations.n_add,
        "n_delete": operations.n_delete,
        "n_resize": operations.n_resize,
        "n_relabel": operations.n_relabel,
        "n_keep": operations.n_keep,
        "n_gt_critical": sum(
            int(class_id) in CRITICAL_CLASS_IDS for class_id in ground_truth_classes
        ),
        "n_add_critical": sum(
            int(ground_truth_classes[index]) in CRITICAL_CLASS_IDS
            for index in operations.added_ground_truth
        ),
        "quality": quality.quality,
        "precision_50": quality.precision_50,
        "recall_50": quality.recall_50,
        "f1_50": quality.f1_50,
        "matched_iou_mean": quality.matched_iou_mean,
        "small_box_pixel_deviation_mean": operations.small_box_pixel_deviation_mean,
        "proxy_corr": cost_correction,
        "proxy_manual": cost_manual,
        "proxy_delta": cost_manual - cost_correction,
        "proxy_accept": 0.0,
        "bad": int(bad),
        "oracle_route": oracle_route(bad, cost_correction, cost_manual).item(),
        "cost_profile": profile.name,
    }


def build_targets_table(
    image_ids: Sequence[str],
    predictions: pd.DataFrame,
    ground_truth: pd.DataFrame,
    parameters: MatchingParameters,
    profile: CostProfile,
) -> pa.Table:
    """One row per image id. `predictions` must already hold only pre-label boxes."""
    empty_predictions = predictions.iloc[0:0]
    empty_ground_truth = ground_truth.iloc[0:0]
    predictions_by_image = dict(tuple(predictions.groupby("image_id", sort=False)))
    ground_truth_by_image = dict(tuple(ground_truth.groupby("image_id", sort=False)))
    rows = []
    for image_id in image_ids:
        image_predictions = predictions_by_image.get(image_id, empty_predictions)
        image_ground_truth = ground_truth_by_image.get(image_id, empty_ground_truth)
        row = build_image_targets(
            image_predictions[BOX_COLUMNS].to_numpy(np.float64),
            image_predictions["class_id"].to_numpy(int).tolist(),
            image_ground_truth[BOX_COLUMNS].to_numpy(np.float64),
            image_ground_truth["class_id"].to_numpy(int).tolist(),
            parameters,
            profile,
        )
        rows.append({"image_id": image_id, **row})
    frame = pd.DataFrame(rows, columns=TARGETS_SCHEMA.names)
    return pa.Table.from_pandas(frame, schema=TARGETS_SCHEMA, preserve_index=False)
