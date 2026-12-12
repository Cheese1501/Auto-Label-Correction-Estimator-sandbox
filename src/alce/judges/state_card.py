"""Deterministic text state cards from handcrafted image and pre-label features.

Each state card summarizes one image's YOLO pre-label confidence, box geometry, and image
statistics into compact English prose for a text NLI decision scorer.

Leakage rule: state cards are model inputs and may read only the inference-safe handcrafted
feature columns listed in STATE_CARD_COLUMNS. They never read targets, ground truth, oracle
routes, DINOv3 embeddings, or human-annotated BDD metadata.
"""

from __future__ import annotations

import math
from collections.abc import Mapping

from alce.data.schema import BDD_CLASSES

STATE_CARD_VERSION = "v1"
DARK_BRIGHTNESS_UPPER_BOUND = 0.25
DIM_BRIGHTNESS_UPPER_BOUND = 0.40
SHARPNESS_INTEGER_THRESHOLD = 10.0
SHARPNESS_TWO_DECIMAL_THRESHOLD = 1.0

CLASS_COUNT_COLUMNS: tuple[tuple[str, str], ...] = tuple(
    (class_name, f"box_geometry__class_count_{class_name.replace(' ', '_')}")
    for class_name in BDD_CLASSES
)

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


def state_card(row: Mapping[str, float]) -> str:
    """Render one image's handcrafted feature row into a compact deterministic state card."""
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
