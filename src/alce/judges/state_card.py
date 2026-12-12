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

from alce.data.schema import BDD_CLASSES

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


def state_card(
    row: Mapping[str, float],
    version: str = STATE_CARD_VERSION,
    reference: StateCardReference | None = None,
) -> str:
    """Render one image's handcrafted feature row into a compact deterministic state card."""
    if version == "v1":
        return _state_card_v1(row)
    if version == "v2":
        if reference is None:
            raise ValueError("state_card version 'v2' requires a StateCardReference")
        return state_card_v2(row, reference)
    raise ValueError(f"unknown state card version {version!r}; expected 'v1' or 'v2'")
