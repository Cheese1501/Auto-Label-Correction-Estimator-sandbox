"""Build targets.parquet from pre-labels and GT (PROJECT_PLAN §4.5).

GT is read here and in evaluation only; targets never join the inference features.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
import pyarrow as pa

from alce.data.schema import CLASS_ID_BY_NAME, CRITICAL_CLASSES, EFFORT_LOW, TARGETS_SCHEMA
from alce.matching.taxonomy import (
    ErrorSeverityWeights,
    MatchingParameters,
    SevereErrorParameters,
    classify_operations,
    classify_severe_errors,
    quality_score,
    weigh_errors,
)
from alce.simulator.cost import (
    CostProfile,
    QuickReview,
    correction_cost,
    load_quick_review,
    manual_cost,
    oracle_route,
)
from alce.simulator.effort import EffortParameters, image_effort

BOX_COLUMNS = ["x1", "y1", "x2", "y2"]
CRITICAL_CLASS_IDS = frozenset(CLASS_ID_BY_NAME[name] for name in CRITICAL_CLASSES)


def image_is_bad(
    definition: str,
    any_error: bool,
    severe_error: bool,
    effort_level: str,
    critical_miss: bool = False,
) -> bool:
    """The label ACCEPT must avoid (oracle, p_bad, false acceptance bound).
    any: any operation; severe: an error on an object that matters; severe_or_effort: a severe
    error or correction effort above Low, so a pre-label that misses most small or hidden
    objects is never "acceptable" just because each miss is minor; severe_or_critical: a severe
    (major) error or a critical miss, minor errors allowed (ACCEPT = quick review)."""
    if definition == "any":
        return bool(any_error)
    if definition == "severe":
        return bool(severe_error)
    if definition == "severe_or_effort":
        return bool(severe_error) or effort_level != EFFORT_LOW
    if definition == "severe_or_critical":
        return bool(severe_error) or bool(critical_miss)
    raise ValueError(f"unknown bad definition {definition}")


def build_image_targets(
    predicted_boxes,
    predicted_classes: Sequence[int],
    ground_truth_boxes,
    ground_truth_classes: Sequence[int],
    parameters: MatchingParameters,
    profile: CostProfile,
    severe_parameters: SevereErrorParameters | None = None,
    ground_truth_hidden: Sequence[bool] | None = None,
    severity_weights: ErrorSeverityWeights | None = None,
    effort_parameters: EffortParameters | None = None,
    quick_review: QuickReview | None = None,
) -> dict:
    """Targets of one image. `ground_truth_hidden`: per GT box, occluded or truncated.
    `quick_review`: cost of the ACCEPT branch (None = quick_review of cost_profiles.yaml)."""
    quick_review = quick_review or load_quick_review()
    severe_parameters = severe_parameters or SevereErrorParameters.from_configuration()
    severity_weights = severity_weights or ErrorSeverityWeights.from_configuration()
    effort_parameters = effort_parameters or EffortParameters.from_configuration()
    predicted_classes, ground_truth_classes = tuple(predicted_classes), tuple(ground_truth_classes)
    operations = classify_operations(
        predicted_boxes, predicted_classes, ground_truth_boxes, ground_truth_classes, parameters
    )
    severe = classify_severe_errors(
        predicted_boxes,
        predicted_classes,
        ground_truth_boxes,
        ground_truth_classes,
        operations,
        severe_parameters,
        ground_truth_hidden,
    )
    weighted = weigh_errors(
        predicted_boxes,
        predicted_classes,
        ground_truth_boxes,
        ground_truth_classes,
        operations,
        severe_parameters,
        severity_weights,
        ground_truth_hidden,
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
    bad_severe = severe.n_severe > 0
    effort = image_effort(
        weighted,
        operations.n_add,
        ground_truth_count,
        severe.critical_miss,
        effort_parameters,
        operations.n_relabel,
    )
    bad = image_is_bad(
        severe_parameters.bad_definition,
        operations.bad,
        bad_severe,
        effort.effort_level,
        severe.critical_miss,
    )
    cost_accept = float(quick_review.cost(prediction_count))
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
        "proxy_accept": cost_accept,
        "bad": int(bad),
        "bad_any": int(operations.bad),
        "bad_severe": int(bad_severe),
        "n_severe": severe.n_severe,
        "critical_miss": int(severe.critical_miss),
        "n_relabel_similar": weighted.n_relabel_similar,
        "weighted_relabel": weighted.weighted_relabel,
        "weighted_error_seconds": effort.weighted_error_seconds,
        "recheck_seconds": effort.recheck_seconds,
        "scratch_seconds": effort.scratch_seconds,
        "effort": effort.effort,
        "effort_level": effort.effort_level,
        "oracle_route": oracle_route(bad, cost_correction, cost_manual, cost_accept).item(),
        "cost_profile": profile.name,
    }


def hidden_flags(ground_truth: pd.DataFrame) -> list[bool] | None:
    """Occluded or truncated per GT box, or None when the frame has neither column."""
    columns = [name for name in ("occluded", "truncated") if name in ground_truth.columns]
    if not columns:
        return None
    return ground_truth[columns].fillna(False).astype(bool).any(axis=1).tolist()


def build_targets_table(
    image_ids: Sequence[str],
    predictions: pd.DataFrame,
    ground_truth: pd.DataFrame,
    parameters: MatchingParameters,
    profile: CostProfile,
    severe_parameters: SevereErrorParameters | None = None,
    severity_weights: ErrorSeverityWeights | None = None,
    effort_parameters: EffortParameters | None = None,
    quick_review: QuickReview | None = None,
) -> pa.Table:
    """One row per image id. `predictions` must already hold only pre-label boxes.

    GT `occluded` / `truncated` columns, when present, mark hidden objects (minor errors)."""
    severe_parameters = severe_parameters or SevereErrorParameters.from_configuration()
    severity_weights = severity_weights or ErrorSeverityWeights.from_configuration()
    effort_parameters = effort_parameters or EffortParameters.from_configuration()
    quick_review = quick_review or load_quick_review()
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
            severe_parameters,
            hidden_flags(image_ground_truth),
            severity_weights,
            effort_parameters,
            quick_review,
        )
        rows.append({"image_id": image_id, **row})
    frame = pd.DataFrame(rows, columns=TARGETS_SCHEMA.names)
    return pa.Table.from_pandas(frame, schema=TARGETS_SCHEMA, preserve_index=False)


def prediction_correctness(
    predictions: pd.DataFrame,
    ground_truth: pd.DataFrame,
    parameters: MatchingParameters,
    severe_parameters: SevereErrorParameters,
) -> pd.DataFrame:
    """Pre-label boxes with a `correct` flag (matched, same class, IoU >= the gross
    localization IoU), for baselines that calibrate box confidences on training images."""
    ground_truth_by_image = dict(tuple(ground_truth.groupby("image_id", sort=False)))
    empty_ground_truth = ground_truth.iloc[0:0]
    parts = []
    for image_id, image_predictions in predictions.groupby("image_id", sort=False):
        image_ground_truth = ground_truth_by_image.get(image_id, empty_ground_truth)
        boxes = image_predictions[BOX_COLUMNS].to_numpy(np.float64)
        classes = image_predictions["class_id"].to_numpy(int).tolist()
        ground_truth_boxes = image_ground_truth[BOX_COLUMNS].to_numpy(np.float64)
        ground_truth_classes = image_ground_truth["class_id"].to_numpy(int).tolist()
        operations = classify_operations(
            boxes, classes, ground_truth_boxes, ground_truth_classes, parameters
        )
        severe = classify_severe_errors(
            boxes, classes, ground_truth_boxes, ground_truth_classes, operations, severe_parameters
        )
        parts.append(image_predictions.assign(correct=list(severe.prediction_correct)))
    if not parts:
        return predictions.assign(correct=pd.Series(dtype=bool))
    return pd.concat(parts, ignore_index=True)
