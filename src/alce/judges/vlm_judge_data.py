"""Dataset builder for the fine-tuned vision-language judge (retake proposal 2(c)).

Builds text prompts (shown pre-label boxes only; never ground truth) and six-line text targets
(computed from ground truth) for real pre-labels and controlled corrupted variants.
"""

from __future__ import annotations

import json
import re
import zlib
from collections import Counter
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd

from alce.configuration import load_configuration
from alce.data.schema import BDD_CLASSES, bdd_class_name
from alce.evaluation.controlled_sets import build_corrupted_targets
from alce.matching.iou import as_boxes
from alce.matching.taxonomy import (
    OPERATION_DELETE,
    OPERATION_KEEP,
    OPERATION_RELABEL,
    OPERATION_RESIZE,
    OPERATION_RESIZE_RELABEL,
    MatchingParameters,
    SevereErrorParameters,
    classify_operations,
)
from alce.simulator.corruption import (
    BOX_COLUMNS,
    CORRUPTED_COLUMNS,
    CORRUPTION_KINDS,
    CorruptionParameters,
    build_corrupted_predictions,
    variant_identifier,
)
from alce.simulator.cost import load_cost_profile

SOURCE_PRELABEL = "prelabel"
SOURCE_CORRUPTED_PRELABEL = "corrupted_prelabel"
SOURCE_CORRUPTED_GROUND_TRUTH = "corrupted_ground_truth"

VALID_EFFORT_LEVELS = ("low", "medium", "high")
VALID_ROUTES = ("accept", "correction", "manual")

OUTPUT_COLUMNS = [
    "sample_id",
    "image_id",
    "split",
    "source",
    "corruption_kind",
    "corruption_level",
    "width",
    "height",
    "boxes_json",
    "prompt",
    "target",
    "effort",
    "effort_level",
    "bad",
    "critical_miss",
    "oracle_route",
    "n_boxes",
]


def _horizontal_third(box: np.ndarray, image_width: float) -> str:
    center_x = 0.5 * (float(box[0]) + float(box[2]))
    if center_x < image_width / 3.0:
        return "left"
    if center_x < 2.0 * image_width / 3.0:
        return "center"
    return "right"


def _scale_coordinate(value: float, extent: float) -> int:
    scaled = round((float(value) / float(extent)) * 1000.0)
    return max(0, min(1000, int(scaled)))


def _boxes_to_json(boxes: np.ndarray, classes: Sequence[int]) -> str:
    payload = [
        [float(box[0]), float(box[1]), float(box[2]), float(box[3]), int(class_id)]
        for box, class_id in zip(boxes, classes, strict=True)
    ]
    return json.dumps(payload)


def _sorted_box_arrays(frame: pd.DataFrame) -> tuple[np.ndarray, list[int]]:
    if frame.empty:
        return np.zeros((0, 4), dtype=np.float64), []
    ordered = frame.sort_values(["x1", "y1"], kind="mergesort")
    boxes = ordered[BOX_COLUMNS].to_numpy(np.float64).reshape(-1, 4)
    classes = ordered["class_id"].to_numpy(int).tolist()
    return boxes, classes


def _image_variant_generator(seed: int, image_id: str) -> np.random.Generator:
    image_hash = zlib.crc32(str(image_id).encode("utf-8"))
    return np.random.default_rng([int(seed) & 0xFFFFFFFF, int(image_hash)])


def box_verdicts(
    predicted_boxes,
    predicted_classes: Sequence[int],
    ground_truth_boxes,
    ground_truth_classes: Sequence[int],
    parameters: MatchingParameters,
    image_width: float = 1280.0,
    missed_entries_maximum: int = 6,
) -> tuple[list[str], list[str]]:
    """Per-box verdicts in prediction order and grouped missed-object summary."""
    if image_width <= 0:
        raise ValueError("image_width must be positive")
    operations = classify_operations(
        predicted_boxes,
        predicted_classes,
        ground_truth_boxes,
        ground_truth_classes,
        parameters,
    )
    ground_truth_array = as_boxes(ground_truth_boxes)
    ground_truth_class_array = np.asarray(ground_truth_classes, dtype=int)

    verdicts: list[str] = []
    for operation, ground_truth_index in zip(
        operations.prediction_operations,
        operations.matched_ground_truth,
        strict=True,
    ):
        if operation == OPERATION_KEEP:
            verdicts.append("ok")
        elif operation == OPERATION_RESIZE:
            verdicts.append("loose")
        elif operation == OPERATION_DELETE:
            verdicts.append("spurious")
        elif operation == OPERATION_RELABEL:
            class_name = bdd_class_name(int(ground_truth_class_array[ground_truth_index]))
            verdicts.append(f"class:{class_name}")
        elif operation == OPERATION_RESIZE_RELABEL:
            class_name = bdd_class_name(int(ground_truth_class_array[ground_truth_index]))
            verdicts.append(f"class:{class_name}+loose")
        else:
            raise ValueError(f"unknown operation '{operation}'")

    missed_counts: Counter[tuple[str, str]] = Counter()
    for ground_truth_index in operations.added_ground_truth:
        class_name = bdd_class_name(int(ground_truth_class_array[ground_truth_index]))
        third = _horizontal_third(ground_truth_array[ground_truth_index], float(image_width))
        missed_counts[(class_name, third)] += 1

    ordered_missed = sorted(
        missed_counts.items(),
        key=lambda item: (-item[1], item[0][0], item[0][1]),
    )
    limit = max(0, int(missed_entries_maximum))
    missed = [
        f"{class_name} x{count} {third}" for (class_name, third), count in ordered_missed[:limit]
    ]
    return verdicts, missed


def format_prompt(
    boxes,
    classes: Sequence[int],
    width: float,
    height: float,
) -> str:
    """Build the judge prompt with English instructions and numbered 0-1000 boxes."""
    if width <= 0 or height <= 0:
        raise ValueError("width and height must be positive")
    box_array = as_boxes(boxes)
    if len(box_array) != len(classes):
        raise ValueError("boxes and classes differ in length")

    class_list = ", ".join(BDD_CLASSES)
    lines = [
        "The image shows the auto-label boxes drawn and numbered.",
        f"The dataset has {len(BDD_CLASSES)} classes: {class_list}.",
        "Answer exactly in the six-line format below, with one field per line:",
        '1. "significant_error" - whether a fix that matters is needed (yes / no).',
        (
            '2. "person_missed" - whether a pedestrian or rider that matters is not boxed '
            "as a person (yes / no)."
        ),
        '3. "effort" - how much correction the labels need (low / medium / high).',
        (
            '4. "route" - accept (labels can be used as is), correction (fix them), '
            "or manual (redraw from scratch)."
        ),
        '5. "boxes" - per-box assessment in numbered order, or none.',
        '6. "missed" - unboxed objects grouped by class, count, and horizontal third, or none.',
        "",
        "Auto-label boxes:",
    ]
    if len(box_array) == 0:
        lines.append("(no boxes)")
    else:
        for box_number, (box, class_id) in enumerate(zip(box_array, classes, strict=True), start=1):
            class_name = bdd_class_name(int(class_id))
            x1 = _scale_coordinate(box[0], width)
            y1 = _scale_coordinate(box[1], height)
            x2 = _scale_coordinate(box[2], width)
            y2 = _scale_coordinate(box[3], height)
            lines.append(f"{box_number} {class_name} [{x1},{y1},{x2},{y2}]")
    return "\n".join(lines)


def format_target(
    effort_level: str,
    bad: bool | int,
    critical_miss: bool | int,
    oracle_route: str,
    verdicts: Sequence[str],
    missed: Sequence[str],
) -> str:
    """Format the six-line target string expected from the VLM judge. The two yes / no lines come
    first so their scores are read from the first answer tokens (no dependence on a sampled
    effort line)."""
    effort_value = str(effort_level).strip().lower()
    if effort_value not in VALID_EFFORT_LEVELS:
        raise ValueError(
            f"invalid effort_level '{effort_level}'; expected one of {VALID_EFFORT_LEVELS}"
        )
    route_value = str(oracle_route).strip().lower()
    if route_value not in VALID_ROUTES:
        raise ValueError(f"invalid oracle_route '{oracle_route}'; expected one of {VALID_ROUTES}")
    significant_error_value = "yes" if bool(bad) else "no"
    person_missed_value = "yes" if bool(critical_miss) else "no"
    boxes_value = (
        "; ".join(f"{box_number} {verdict}" for box_number, verdict in enumerate(verdicts, start=1))
        if verdicts
        else "none"
    )
    missed_value = "; ".join(missed) if missed else "none"
    return "\n".join(
        [
            f"significant_error: {significant_error_value}",
            f"person_missed: {person_missed_value}",
            f"effort: {effort_value}",
            f"route: {route_value}",
            f"boxes: {boxes_value}",
            f"missed: {missed_value}",
        ]
    )


def _parse_yes_no(value: str) -> bool | None:
    normalized = value.strip().lower()
    if normalized in ("yes", "true", "1"):
        return True
    if normalized in ("no", "false", "0"):
        return False
    return None


def _parse_semicolon_list(value: str, strip_box_number: bool = False) -> list[str]:
    stripped = value.strip()
    if not stripped or stripped.lower() == "none":
        return []
    entries: list[str] = []
    for raw_item in stripped.split(";"):
        item = raw_item.strip()
        if not item:
            continue
        if strip_box_number:
            item = re.sub(r"^\d+\s+", "", item)
        normalized = " ".join(item.lower().split())
        if normalized:
            entries.append(normalized)
    return entries


def parse_judge_answer(text: str) -> dict[str, Any]:
    """Parse a six-line VLM judge answer; missing or invalid fields become None."""
    result: dict[str, Any] = {
        "effort": None,
        "significant_error": None,
        "person_missed": None,
        "route": None,
        "boxes": None,
        "missed": None,
    }
    for raw_line in str(text).splitlines():
        line = raw_line.strip()
        if not line or ":" not in line:
            continue
        raw_key, raw_value = line.split(":", 1)
        key = raw_key.strip().lower()
        value = raw_value.strip()
        if key == "effort":
            normalized = value.lower()
            if normalized in VALID_EFFORT_LEVELS:
                result["effort"] = normalized
        elif key == "significant_error":
            result["significant_error"] = _parse_yes_no(value)
        elif key == "person_missed":
            result["person_missed"] = _parse_yes_no(value)
        elif key == "route":
            normalized = value.lower()
            if normalized in VALID_ROUTES:
                result["route"] = normalized
        elif key == "boxes":
            result["boxes"] = _parse_semicolon_list(value, strip_box_number=True)
        elif key == "missed":
            result["missed"] = _parse_semicolon_list(value, strip_box_number=False)
    return result


def _build_sample_row(
    sample_id: str,
    image_id: str,
    split: str,
    source: str,
    corruption_kind: str | None,
    corruption_level: float,
    width: int,
    height: int,
    shown_frame: pd.DataFrame,
    ground_truth_frame: pd.DataFrame,
    target_row: Mapping[str, Any],
    matching_parameters: MatchingParameters,
    maximum_boxes: int,
    missed_entries_maximum: int,
) -> dict[str, Any] | None:
    box_array, class_list = _sorted_box_arrays(shown_frame)
    if len(box_array) > maximum_boxes:
        return None
    ground_truth_boxes = ground_truth_frame[BOX_COLUMNS].to_numpy(np.float64).reshape(-1, 4)
    ground_truth_classes = ground_truth_frame["class_id"].to_numpy(int).tolist()
    verdicts, missed = box_verdicts(
        box_array,
        class_list,
        ground_truth_boxes,
        ground_truth_classes,
        matching_parameters,
        image_width=float(width),
        missed_entries_maximum=missed_entries_maximum,
    )
    effort_value = float(target_row["effort"])
    effort_level = str(target_row["effort_level"])
    bad_value = int(target_row["bad"])
    critical_miss_value = int(target_row["critical_miss"])
    oracle_route_value = str(target_row["oracle_route"])
    return {
        "sample_id": sample_id,
        "image_id": image_id,
        "split": split,
        "source": source,
        "corruption_kind": corruption_kind,
        "corruption_level": corruption_level,
        "width": int(width),
        "height": int(height),
        "boxes_json": _boxes_to_json(box_array, class_list),
        "prompt": format_prompt(box_array, class_list, float(width), float(height)),
        "target": format_target(
            effort_level,
            bad_value,
            critical_miss_value,
            oracle_route_value,
            verdicts,
            missed,
        ),
        "effort": effort_value,
        "effort_level": effort_level,
        "bad": bad_value,
        "critical_miss": critical_miss_value,
        "oracle_route": oracle_route_value,
        "n_boxes": len(box_array),
    }


def build_vlm_judge_samples(
    split: str,
    predictions: pd.DataFrame,
    ground_truth: pd.DataFrame,
    targets: pd.DataFrame,
    image_sizes: pd.DataFrame,
    configuration: Mapping[str, Any] | None = None,
) -> pd.DataFrame:
    """Build real and corrupted VLM judge training/validation samples for one split."""
    if split == "final_test":
        raise ValueError("final_test split must not be used to build VLM judge dataset samples")

    resolved_configuration = (
        load_configuration("vlm_judge") if configuration is None else configuration
    )
    dataset_configuration = resolved_configuration.get("dataset", resolved_configuration)
    maximum_boxes = int(dataset_configuration["maximum_boxes"])
    corrupted_variants_per_image = int(dataset_configuration["corrupted_variants_per_image"])
    corruption_levels = [float(level) for level in dataset_configuration["corruption_levels"]]
    missed_entries_maximum = int(dataset_configuration["missed_entries_maximum"])
    seed = int(dataset_configuration["seed"])

    if image_sizes.empty:
        empty_frame = pd.DataFrame(columns=OUTPUT_COLUMNS)
        empty_frame.attrs["skipped_too_many_boxes"] = 0
        return empty_frame

    matching_parameters = MatchingParameters.from_configuration()
    severe_parameters = SevereErrorParameters.from_configuration()
    corruption_parameters = CorruptionParameters.from_configuration()
    cost_profile = load_cost_profile()

    prelabel_predictions = predictions[predictions["is_prelabel"].astype(bool)]
    prelabels_by_image = dict(tuple(prelabel_predictions.groupby("image_id", sort=False)))
    ground_truth_by_image = dict(tuple(ground_truth.groupby("image_id", sort=False)))
    empty_predictions = prelabel_predictions.iloc[0:0]
    empty_ground_truth = ground_truth.iloc[0:0]
    targets_by_image = {row["image_id"]: row for row in targets.to_dict(orient="records")}
    size_by_image = {
        size.image_id: (int(size.width), int(size.height))
        for size in image_sizes.itertuples(index=False)
    }

    rows: list[dict[str, Any]] = []
    skipped_too_many_boxes = 0

    for size in image_sizes.itertuples(index=False):
        if size.image_id not in targets_by_image:
            raise KeyError(f"missing target row for image_id '{size.image_id}'")
        sample_row = _build_sample_row(
            sample_id=f"{size.image_id}|{SOURCE_PRELABEL}",
            image_id=size.image_id,
            split=split,
            source=SOURCE_PRELABEL,
            corruption_kind=None,
            corruption_level=float("nan"),
            width=int(size.width),
            height=int(size.height),
            shown_frame=prelabels_by_image.get(size.image_id, empty_predictions),
            ground_truth_frame=ground_truth_by_image.get(size.image_id, empty_ground_truth),
            target_row=targets_by_image[size.image_id],
            matching_parameters=matching_parameters,
            maximum_boxes=maximum_boxes,
            missed_entries_maximum=missed_entries_maximum,
        )
        if sample_row is None:
            skipped_too_many_boxes += 1
        else:
            rows.append(sample_row)

    if corrupted_variants_per_image > 0:
        if not corruption_levels:
            raise ValueError("corruption_levels must not be empty when building corrupted variants")
        variant_draws: list[list[tuple[int, str, str, str, float]]] = [
            [] for _ in range(corrupted_variants_per_image)
        ]
        for row_index, size in enumerate(image_sizes.itertuples(index=False)):
            generator = _image_variant_generator(seed, size.image_id)
            for variant_index in range(corrupted_variants_per_image):
                source_name = (
                    SOURCE_CORRUPTED_PRELABEL
                    if variant_index % 2 == 0
                    else SOURCE_CORRUPTED_GROUND_TRUTH
                )
                kind = str(CORRUPTION_KINDS[int(generator.integers(len(CORRUPTION_KINDS)))])
                level = float(corruption_levels[int(generator.integers(len(corruption_levels)))])
                variant_draws[variant_index].append(
                    (row_index, size.image_id, source_name, kind, level)
                )

        empty_corrupted = pd.DataFrame(columns=CORRUPTED_COLUMNS)
        for slot_draws in variant_draws:
            corrupted_parts: list[pd.DataFrame] = []
            variant_rows: list[tuple[str, str, str, float]] = []
            for row_index, image_id, source_name, kind, level in slot_draws:
                source_frame = (
                    prelabels_by_image.get(image_id, empty_predictions)
                    if source_name == SOURCE_CORRUPTED_PRELABEL
                    else ground_truth_by_image.get(image_id, empty_ground_truth)
                )
                corrupted_part = build_corrupted_predictions(
                    source_frame,
                    image_sizes.iloc[[row_index]],
                    [kind],
                    [level],
                    corruption_parameters,
                    severe_parameters,
                )
                if not corrupted_part.empty:
                    corrupted_parts.append(corrupted_part)
                variant_rows.append(
                    (variant_identifier(image_id, kind, level), image_id, kind, level)
                )

            corrupted_frame = (
                pd.concat(corrupted_parts, ignore_index=True)
                if corrupted_parts
                else empty_corrupted
            )
            variants_frame = pd.DataFrame(variant_rows, columns=CORRUPTED_COLUMNS[:4])
            corrupted_targets = build_corrupted_targets(
                corrupted_frame,
                variants_frame,
                ground_truth,
                matching_parameters,
                cost_profile,
            )
            corrupted_boxes_by_variant = dict(
                tuple(corrupted_frame.groupby("variant_id", sort=False))
            )
            corrupted_targets_by_variant = {
                row["variant_id"]: row for row in corrupted_targets.to_dict(orient="records")
            }

            for _, image_id, source_name, kind, level in slot_draws:
                variant_id = variant_identifier(image_id, kind, level)
                width, height = size_by_image[image_id]
                sample_row = _build_sample_row(
                    sample_id=f"{image_id}|{source_name}|{kind}|{level}",
                    image_id=image_id,
                    split=split,
                    source=source_name,
                    corruption_kind=kind,
                    corruption_level=level,
                    width=width,
                    height=height,
                    shown_frame=corrupted_boxes_by_variant.get(variant_id, empty_corrupted),
                    ground_truth_frame=ground_truth_by_image.get(image_id, empty_ground_truth),
                    target_row=corrupted_targets_by_variant[variant_id],
                    matching_parameters=matching_parameters,
                    maximum_boxes=maximum_boxes,
                    missed_entries_maximum=missed_entries_maximum,
                )
                if sample_row is None:
                    skipped_too_many_boxes += 1
                else:
                    rows.append(sample_row)

    frame = pd.DataFrame(rows, columns=OUTPUT_COLUMNS)
    frame.attrs["skipped_too_many_boxes"] = skipped_too_many_boxes
    return frame
