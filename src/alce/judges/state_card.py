"""Deterministic text state cards from handcrafted image and pre-label features.

Each state card summarizes one image's YOLO pre-label confidence, box geometry, and image
statistics into compact English prose for a text NLI decision scorer.

Leakage rule: state cards are model inputs and may read only inference-safe handcrafted feature
columns (prefixes in HANDCRAFTED_PREFIXES, or STATE_CARD_COLUMNS for v1). They never read targets,
ground truth, oracle routes, DINOv3 embeddings, or human-annotated BDD metadata.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd

from alce.data.schema import BDD_CLASSES, bdd_class_name
from alce.matching.iou import pairwise_iou

STATE_CARD_VERSION = "v1"
HANDCRAFTED_PREFIXES: tuple[str, ...] = (
    "yolo_confidence__",
    "box_geometry__",
    "image_statistics__",
)
STATE_CARD_V2_GROUPS: tuple[tuple[str, str], ...] = (
    ("yolo_confidence__", "Pre-label confidence:"),
    ("box_geometry__", "Boxes:"),
    ("image_statistics__", "Image:"),
)
DARK_BRIGHTNESS_UPPER_BOUND = 0.25
DIM_BRIGHTNESS_UPPER_BOUND = 0.40
SHARPNESS_INTEGER_THRESHOLD = 10.0
SHARPNESS_TWO_DECIMAL_THRESHOLD = 1.0
V2_SMALL_MAGNITUDE_THRESHOLD = 0.1
V2_LARGE_MAGNITUDE_THRESHOLD = 100.0
INTEGER_TOLERANCE = 1e-9
TINY_BOX_SIDE_UPPER_BOUND = 16.0
SMALL_BOX_SIDE_UPPER_BOUND = 32.0
MEDIUM_BOX_SIDE_UPPER_BOUND = 96.0
BOX_OVERLAP_IOU_THRESHOLD = 0.5

CLASS_COUNT_COLUMNS: tuple[tuple[str, str], ...] = tuple(
    (class_name, f"box_geometry__class_count_{class_name.replace(' ', '_')}")
    for class_name in BDD_CLASSES
)
CLASS_COUNT_COLUMN_SET: frozenset[str] = frozenset(column for _, column in CLASS_COUNT_COLUMNS)

STATE_CARD_COLUMNS: tuple[str, ...] = (
    "yolo_confidence__prelabel_empty",
    "yolo_confidence__confidence_mean",
    "yolo_confidence__confidence_quantile_10",
    "yolo_confidence__low_confidence_prelabel_count",
    "yolo_confidence__near_threshold_count",
    "yolo_confidence__below_threshold_count",
    "yolo_confidence__below_threshold_confidence_sum",
    "yolo_confidence__near_threshold_uncovered_count",
    "box_geometry__prelabel_count",
    *(column for _, column in CLASS_COUNT_COLUMNS),
    "box_geometry__small_fraction",
    "box_geometry__tiny_count",
    "box_geometry__pair_iou_maximum",
    "box_geometry__crowded_fraction",
    "box_geometry__edge_touch_fraction",
    "box_geometry__coverage_fraction",
    "image_statistics__brightness_mean",
    "image_statistics__dark_pixel_fraction",
    "image_statistics__sharpness_laplacian_variance",
    "image_statistics__edge_density",
    "image_statistics__noise_level",
)


def _finite_float(value: object) -> float | None:
    if value is None:
        return None
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return None
    return numeric if math.isfinite(numeric) else None


def _format_count(value: float | None) -> str:
    return "unknown" if value is None else str(round(value))


def _format_count_with_noun(value: float | None, singular: str, plural: str) -> str:
    if value is None:
        return f"unknown {plural}"
    rounded = round(value)
    noun = singular if rounded == 1 else plural
    return f"{rounded} {noun}"


def _format_decimal(value: float | None, decimals: int = 2) -> str:
    return "unknown" if value is None else f"{value:.{decimals}f}"


def _format_percentage(value: float | None) -> str:
    return "unknown" if value is None else f"{round(value * 100)}%"


def _format_sharpness(value: float | None) -> str:
    if value is None:
        return "unknown"
    magnitude = abs(value)
    if magnitude >= SHARPNESS_INTEGER_THRESHOLD:
        return str(round(value))
    if magnitude >= SHARPNESS_TWO_DECIMAL_THRESHOLD:
        return f"{value:.2f}"
    return f"{value:.4f}"


def _format_brightness(value: float | None) -> str:
    if value is None:
        return "brightness unknown"
    if value < DARK_BRIGHTNESS_UPPER_BOUND:
        descriptor = "dark"
    elif value < DIM_BRIGHTNESS_UPPER_BOUND:
        descriptor = "dim"
    else:
        descriptor = "bright"
    return f"{descriptor} (brightness {value:.2f})"


@dataclass(frozen=True)
class StateCardReference:
    """Training-split empirical distributions for v2 state card percentiles."""

    columns: tuple[str, ...]
    sorted_values: dict[str, np.ndarray]

    @classmethod
    def from_features(cls, features: pd.DataFrame) -> StateCardReference:
        """Fit sorted reference arrays on all handcrafted columns of a training feature frame."""
        handcrafted_columns: list[str] = []
        sorted_values: dict[str, np.ndarray] = {}
        for column in features.columns:
            column_name = str(column)
            if not column_name.startswith(HANDCRAFTED_PREFIXES):
                continue
            handcrafted_columns.append(column_name)
            numeric_series = pd.to_numeric(features[column], errors="coerce")
            raw_values = numeric_series.to_numpy(dtype=np.float64, copy=False)
            finite_values = raw_values[np.isfinite(raw_values)]
            sorted_values[column_name] = np.sort(finite_values)
        return cls(columns=tuple(handcrafted_columns), sorted_values=sorted_values)

    def percentile(self, column: str, value: float) -> int | None:
        """Return the 0-100 midpoint percentile rank of `value` within the training column."""
        numeric = _finite_float(value)
        if numeric is None:
            return None
        reference_values = self.sorted_values.get(column)
        if reference_values is None or reference_values.size == 0:
            return None
        left_index = int(np.searchsorted(reference_values, numeric, side="left"))
        right_index = int(np.searchsorted(reference_values, numeric, side="right"))
        midpoint_rank = 0.5 * (left_index + right_index)
        raw_percentile = 100.0 * midpoint_rank / reference_values.size
        return max(0, min(100, round(raw_percentile)))


def _is_count_column(column: str) -> bool:
    return column.endswith("_count") or column.endswith("_empty")


def _readable_feature_name(column: str, prefix: str) -> str:
    return column.removeprefix(prefix).replace("_", " ")


def _format_v2_value(column: str, value: float) -> str:
    normalized = 0.0 if value == 0.0 else value
    if _is_count_column(column) and abs(normalized - round(normalized)) < INTEGER_TOLERANCE:
        return str(round(normalized))
    magnitude = abs(normalized)
    if magnitude >= V2_LARGE_MAGNITUDE_THRESHOLD:
        return str(round(normalized))
    if 0.0 < magnitude < V2_SMALL_MAGNITUDE_THRESHOLD:
        return f"{normalized:.3f}"
    return f"{normalized:.2f}"


def _format_v2_classes(row: Mapping[str, float], reference_columns: frozenset[str]) -> str:
    class_parts = [
        f"{class_name} {round(count)}"
        for class_name, class_column in CLASS_COUNT_COLUMNS
        if class_column in reference_columns
        and (count := _finite_float(row.get(class_column))) is not None
        and round(count) > 0
    ]
    if not class_parts:
        return "classes: none"
    return f"classes: {', '.join(class_parts)}"


def state_card_v2(row: Mapping[str, float], reference: StateCardReference) -> str:
    """Render one image's handcrafted features with training-distribution percentiles."""
    reference_column_set = frozenset(reference.columns)
    paragraphs: list[str] = []

    for prefix, heading in STATE_CARD_V2_GROUPS:
        items: list[str] = []
        classes_emitted = False
        for column in reference.columns:
            if not column.startswith(prefix):
                continue
            if column in CLASS_COUNT_COLUMN_SET or column.startswith("box_geometry__class_count_"):
                if not classes_emitted:
                    items.append(_format_v2_classes(row, reference_column_set))
                    classes_emitted = True
                continue
            numeric_value = _finite_float(row.get(column))
            if numeric_value is None:
                continue
            readable_name = _readable_feature_name(column, prefix)
            formatted_value = _format_v2_value(column, numeric_value)
            percentile = reference.percentile(column, numeric_value)
            if percentile is None:
                items.append(f"{readable_name} {formatted_value}")
            else:
                items.append(f"{readable_name} {formatted_value} (p{percentile})")
        if items:
            paragraphs.append(f"{heading} {'; '.join(items)}")

    return "\n".join(paragraphs)


def _state_card_v1(row: Mapping[str, float]) -> str:
    values: dict[str, float | None] = {}
    for column in STATE_CARD_COLUMNS:
        if column not in row:
            raise KeyError(column)
        values[column] = _finite_float(row[column])

    empty_flag = values["yolo_confidence__prelabel_empty"]
    prelabel_count = values["box_geometry__prelabel_count"]
    is_empty = (empty_flag is not None and empty_flag >= 0.5) or (
        prelabel_count is not None and round(prelabel_count) <= 0
    )

    near_threshold_text = _format_count_with_noun(
        values["yolo_confidence__near_threshold_count"], "box", "boxes"
    )
    below_threshold_text = _format_count_with_noun(
        values["yolo_confidence__below_threshold_count"], "candidate", "candidates"
    )
    below_sum_text = _format_decimal(values["yolo_confidence__below_threshold_confidence_sum"])
    uncovered_text = _format_count(values["yolo_confidence__near_threshold_uncovered_count"])
    candidate_clause = (
        f"{near_threshold_text} near the threshold; "
        f"{below_threshold_text} below the threshold (confidence sum {below_sum_text}), "
        f"{uncovered_text} of them not covered by any box."
    )

    sentences: list[str] = []
    if is_empty:
        sentences.append("Pre-label: no boxes.")
        sentences.append(candidate_clause)
    else:
        class_parts = [
            f"{class_name} {round(count)}"
            for class_name, column in CLASS_COUNT_COLUMNS
            if (count := values[column]) is not None and round(count) > 0
        ]
        prelabel_text = _format_count_with_noun(prelabel_count, "box", "boxes")
        if class_parts:
            sentences.append(f"Pre-label: {prelabel_text} ({', '.join(class_parts)}).")
        else:
            sentences.append(f"Pre-label: {prelabel_text}.")

        confidence_mean_text = _format_decimal(values["yolo_confidence__confidence_mean"])
        confidence_quantile_text = _format_decimal(
            values["yolo_confidence__confidence_quantile_10"]
        )
        low_confidence_text = _format_count(
            values["yolo_confidence__low_confidence_prelabel_count"]
        )
        sentences.append(
            f"Confidence mean {confidence_mean_text}, "
            f"10th percentile {confidence_quantile_text}, "
            f"low-confidence boxes {low_confidence_text}; "
            f"{candidate_clause}"
        )

        small_text = _format_percentage(values["box_geometry__small_fraction"])
        tiny_text = _format_count(values["box_geometry__tiny_count"])
        sentences.append(f"Small boxes {small_text}, tiny {tiny_text}.")

        overlap_text = _format_decimal(values["box_geometry__pair_iou_maximum"])
        crowded_text = _format_percentage(values["box_geometry__crowded_fraction"])
        edge_text = _format_percentage(values["box_geometry__edge_touch_fraction"])
        coverage_text = _format_decimal(values["box_geometry__coverage_fraction"])
        sentences.append(
            f"Max overlap IoU {overlap_text}, crowded {crowded_text}, "
            f"touching the edge {edge_text}, coverage {coverage_text}."
        )

    brightness_text = _format_brightness(values["image_statistics__brightness_mean"])
    dark_pixels_text = _format_percentage(values["image_statistics__dark_pixel_fraction"])
    sharpness_text = _format_sharpness(values["image_statistics__sharpness_laplacian_variance"])
    edge_density_text = _format_decimal(values["image_statistics__edge_density"])
    noise_text = _format_decimal(values["image_statistics__noise_level"], decimals=3)
    sentences.append(
        f"Image: {brightness_text}, dark pixels {dark_pixels_text}, "
        f"sharpness {sharpness_text}, edge density {edge_density_text}, noise {noise_text}."
    )
    return " ".join(sentences)


def _box_size_word(x1: float, y1: float, x2: float, y2: float) -> str:
    short_side = min(max(0.0, x2 - x1), max(0.0, y2 - y1))
    if short_side < TINY_BOX_SIDE_UPPER_BOUND:
        return "tiny"
    if short_side < SMALL_BOX_SIDE_UPPER_BOUND:
        return "small"
    if short_side < MEDIUM_BOX_SIDE_UPPER_BOUND:
        return "medium"
    return "large"


def _box_position_word(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    width: int,
    height: int,
) -> str:
    center_x = 0.5 * (x1 + x2)
    center_y = 0.5 * (y1 + y2)

    if height <= 0:
        vertical = "middle"
    elif center_y < height / 3.0:
        vertical = "top"
    elif center_y < 2.0 * height / 3.0:
        vertical = "middle"
    else:
        vertical = "bottom"

    if width <= 0:
        horizontal = "center"
    elif center_x < width / 3.0:
        horizontal = "left"
    elif center_x < 2.0 * width / 3.0:
        horizontal = "center"
    else:
        horizontal = "right"

    return f"{vertical}-{horizontal}"


def _format_box_item(
    class_id: int,
    confidence: float,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    width: int,
    height: int,
) -> str:
    class_name = bdd_class_name(class_id)
    size_word = _box_size_word(x1, y1, x2, y2)
    position_word = _box_position_word(x1, y1, x2, y2, width, height)
    return f"{class_name} {confidence:.2f} {size_word} {position_word}"


def box_list_text(
    image_predictions: pd.DataFrame,
    width: int,
    height: int,
    prelabel_threshold: float,
    maximum_boxes: int = 12,
    maximum_candidates: int = 6,
) -> str:
    """Render deterministic per-box summaries of suspicious pre-labels and uncovered candidates."""
    if maximum_boxes < 0:
        raise ValueError(f"maximum_boxes must be non-negative, got {maximum_boxes}")
    if maximum_candidates < 0:
        raise ValueError(f"maximum_candidates must be non-negative, got {maximum_candidates}")

    if image_predictions.empty:
        return "Least confident boxes: none.\nUncovered candidates: none."

    confidences = image_predictions["confidence"].to_numpy(dtype=np.float64, copy=False)
    x1_values = image_predictions["x1"].to_numpy(dtype=np.float64, copy=False)
    y1_values = image_predictions["y1"].to_numpy(dtype=np.float64, copy=False)
    x2_values = image_predictions["x2"].to_numpy(dtype=np.float64, copy=False)
    y2_values = image_predictions["y2"].to_numpy(dtype=np.float64, copy=False)
    class_ids = image_predictions["class_id"].to_numpy(dtype=np.int64, copy=False)
    pred_ids = (
        image_predictions["pred_id"].to_numpy(copy=False)
        if "pred_id" in image_predictions.columns
        else None
    )

    prelabel_indices: list[int] = []
    candidate_indices: list[int] = []
    for row_index, confidence in enumerate(confidences.tolist()):
        if not math.isfinite(confidence):
            continue
        if confidence >= prelabel_threshold:
            prelabel_indices.append(row_index)
        else:
            candidate_indices.append(row_index)

    def _tie_breaker(row_index: int) -> int:
        if pred_ids is None:
            return 0
        raw_value = pred_ids[row_index]
        return 0 if pd.isna(raw_value) else int(raw_value)

    prelabel_indices.sort(
        key=lambda row_index: (
            float(confidences[row_index]),
            _tie_breaker(row_index),
            float(x1_values[row_index]),
            float(y1_values[row_index]),
            float(x2_values[row_index]),
            float(y2_values[row_index]),
            int(class_ids[row_index]),
        )
    )

    if not prelabel_indices:
        prelabel_boxes = np.empty((0, 4), dtype=np.float64)
        prelabel_sentence = "Least confident boxes: none."
    else:
        prelabel_boxes = np.column_stack(
            (
                x1_values[prelabel_indices],
                y1_values[prelabel_indices],
                x2_values[prelabel_indices],
                y2_values[prelabel_indices],
            )
        )
        overlap_iou_matrix = pairwise_iou(prelabel_boxes, prelabel_boxes)
        prelabel_class_ids = [int(class_ids[row_index]) for row_index in prelabel_indices]

        kept_prelabel_count = min(len(prelabel_indices), maximum_boxes)
        box_items: list[str] = []
        for position in range(kept_prelabel_count):
            row_index = prelabel_indices[position]
            current_class_id = prelabel_class_ids[position]
            item = _format_box_item(
                class_id=current_class_id,
                confidence=float(confidences[row_index]),
                x1=float(x1_values[row_index]),
                y1=float(y1_values[row_index]),
                x2=float(x2_values[row_index]),
                y2=float(y2_values[row_index]),
                width=width,
                height=height,
            )

            best_overlap_iou = -1.0
            best_other_class_id: int | None = None
            iou_row = overlap_iou_matrix[position]
            for other_position, other_class_id in enumerate(prelabel_class_ids):
                if other_class_id == current_class_id:
                    continue
                overlap_iou = float(iou_row[other_position])
                if overlap_iou > best_overlap_iou:
                    best_overlap_iou = overlap_iou
                    best_other_class_id = other_class_id
            if best_other_class_id is not None and best_overlap_iou >= BOX_OVERLAP_IOU_THRESHOLD:
                item = f"{item} overlaps {bdd_class_name(best_other_class_id)}"
            box_items.append(item)

        remaining_boxes = len(prelabel_indices) - kept_prelabel_count
        if remaining_boxes > 0:
            if box_items:
                prelabel_sentence = (
                    f"Least confident boxes: {'; '.join(box_items)} "
                    f"({remaining_boxes} more boxes not listed)."
                )
            else:
                prelabel_sentence = (
                    f"Least confident boxes: ({remaining_boxes} more boxes not listed)."
                )
        else:
            prelabel_sentence = f"Least confident boxes: {'; '.join(box_items)}."

    if not candidate_indices:
        uncovered_indices: list[int] = []
    elif prelabel_boxes.shape[0] == 0:
        uncovered_indices = list(candidate_indices)
    else:
        candidate_boxes = np.column_stack(
            (
                x1_values[candidate_indices],
                y1_values[candidate_indices],
                x2_values[candidate_indices],
                y2_values[candidate_indices],
            )
        )
        candidate_iou_matrix = pairwise_iou(candidate_boxes, prelabel_boxes)
        maximum_candidate_ious = candidate_iou_matrix.max(axis=1)
        uncovered_indices = [
            row_index
            for row_index, maximum_iou in zip(
                candidate_indices, maximum_candidate_ious.tolist(), strict=True
            )
            if maximum_iou < BOX_OVERLAP_IOU_THRESHOLD
        ]

    uncovered_indices.sort(
        key=lambda row_index: (
            -float(confidences[row_index]),
            _tie_breaker(row_index),
            float(x1_values[row_index]),
            float(y1_values[row_index]),
            float(x2_values[row_index]),
            float(y2_values[row_index]),
            int(class_ids[row_index]),
        )
    )

    if not uncovered_indices:
        candidate_sentence = "Uncovered candidates: none."
    else:
        kept_candidate_count = min(len(uncovered_indices), maximum_candidates)
        candidate_items = [
            _format_box_item(
                class_id=int(class_ids[row_index]),
                confidence=float(confidences[row_index]),
                x1=float(x1_values[row_index]),
                y1=float(y1_values[row_index]),
                x2=float(x2_values[row_index]),
                y2=float(y2_values[row_index]),
                width=width,
                height=height,
            )
            for row_index in uncovered_indices[:kept_candidate_count]
        ]
        remaining_candidates = len(uncovered_indices) - kept_candidate_count
        if remaining_candidates > 0:
            if candidate_items:
                candidate_sentence = (
                    f"Uncovered candidates: {'; '.join(candidate_items)} "
                    f"({remaining_candidates} more)."
                )
            else:
                candidate_sentence = f"Uncovered candidates: ({remaining_candidates} more)."
        else:
            candidate_sentence = f"Uncovered candidates: {'; '.join(candidate_items)}."

    return f"{prelabel_sentence}\n{candidate_sentence}"


def base_prediction_text(
    p_bad: float | None,
    p_critical_miss: float | None,
    effort: float | None,
) -> str:
    """Render base LightGBM out-of-fold predictions into one deterministic English sentence."""
    bad_probability_text = _format_decimal(_finite_float(p_bad))
    missed_person_probability_text = _format_decimal(_finite_float(p_critical_miss))
    effort_text = _format_decimal(_finite_float(effort))
    return (
        f"Base model: bad probability {bad_probability_text}, "
        f"missed-person probability {missed_person_probability_text}, "
        f"effort {effort_text}."
    )


def state_card(
    row: Mapping[str, float],
    version: str = STATE_CARD_VERSION,
    reference: StateCardReference | None = None,
    box_text: str | None = None,
    base_text: str | None = None,
) -> str:
    """Render one image's handcrafted feature row into a compact deterministic state card."""
    if version == "v1":
        return _state_card_v1(row)
    if version == "v2":
        if reference is None:
            raise ValueError("state_card version 'v2' requires a StateCardReference")
        return state_card_v2(row, reference)
    if version == "v3":
        if box_text is None:
            raise ValueError("state_card version 'v3' requires box_text")
        parts = [_state_card_v1(row), box_text]
        if base_text:
            parts.append(base_text)
        return "\n".join(parts)
    raise ValueError(f"unknown state card version {version!r}; expected 'v1', 'v2', or 'v3'")
