"""Controlled corruption of pre-labels for the retake test sets.

At level L in [0, 1] a fraction round(L * N) of an image's N source boxes is hit (spawn adds
that many spurious boxes). The order of the boxes and every perturbation are drawn once per
image from (seed, image_id), so the levels are nested: a box hit at level 0.2 is hit, in the
same way, at every higher level. Along one image the only thing that changes is the damage.

Kinds (after the simulated label errors of Schubert et al., WACV 2024):
    drop             remove the box                        -> ADD
    shift            move it to IoU ~shift_target_iou      -> RESIZE (gross when < 0.5)
    relabel_similar  class inside its similar group        -> minor RELABEL (car -> truck)
                     (only boxes whose class has a group can be hit)
    relabel_other    a class outside its group             -> severe RELABEL (car -> pedestrian)
    spawn            add a spurious box away from others   -> DELETE
    mixed            hit boxes cycle through drop, shift, relabel_other, relabel_similar,
                     and round(L * N / 4) spurious boxes are added
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from alce.configuration import load_configuration
from alce.data.schema import BDD_CLASSES
from alce.matching.iou import pairwise_iou
from alce.matching.taxonomy import SevereErrorParameters

KIND_DROP = "drop"
KIND_SHIFT = "shift"
KIND_RELABEL_SIMILAR = "relabel_similar"
KIND_RELABEL_OTHER = "relabel_other"
KIND_SPAWN = "spawn"
KIND_MIXED = "mixed"
CORRUPTION_KINDS = (
    KIND_DROP,
    KIND_SHIFT,
    KIND_RELABEL_SIMILAR,
    KIND_RELABEL_OTHER,
    KIND_SPAWN,
    KIND_MIXED,
)
MIXED_BOX_KINDS = (KIND_DROP, KIND_SHIFT, KIND_RELABEL_OTHER, KIND_RELABEL_SIMILAR)
BOX_COLUMNS = ["x1", "y1", "x2", "y2"]
CORRUPTED_COLUMNS = [
    "variant_id",
    "image_id",
    "corruption_kind",
    "corruption_level",
    *BOX_COLUMNS,
    "class_id",
    "confidence",
]


@dataclass(frozen=True)
class CorruptionParameters:
    shift_target_iou: float = 0.45
    spawn_maximum_iou: float = 0.1
    spawn_confidence: float = 0.5
    seed: int = 42

    def __post_init__(self):
        if not 0.0 < self.shift_target_iou < 1.0:
            raise ValueError("shift_target_iou must be in (0, 1)")
        if not 0.0 <= self.spawn_maximum_iou < 1.0:
            raise ValueError("spawn_maximum_iou must be in [0, 1)")

    @classmethod
    def from_configuration(cls) -> CorruptionParameters:
        values = load_configuration("controlled_sets")["corruption"]
        return cls(
            shift_target_iou=float(values["shift_target_iou"]),
            spawn_maximum_iou=float(values["spawn_maximum_iou"]),
            spawn_confidence=float(values["spawn_confidence"]),
            seed=int(values["seed"]),
        )


def image_random_generator(seed: int, image_id: str) -> np.random.Generator:
    digest = hashlib.sha256(f"{seed}:{image_id}".encode()).digest()
    return np.random.default_rng(int.from_bytes(digest[:8], "little"))


def hit_count(level: float, box_count: int) -> int:
    if not 0.0 <= level <= 1.0:
        raise ValueError("corruption level must be in [0, 1]")
    return int(np.floor(level * box_count + 0.5))


def shifted_box(box: np.ndarray, direction: int, target_iou: float, width, height) -> np.ndarray:
    """Slide the box along one axis so that IoU with the original is target_iou.

    Sliding a w-wide box by d gives IoU = (w - d) / (w + d), so d = w (1 - t) / (1 + t). The
    slide goes the other way when it would leave the image."""
    axis, sign = divmod(direction, 2)
    sign = 1 if sign else -1
    size = box[2 + axis] - box[axis]
    distance = size * (1 - target_iou) / (1 + target_iou)
    limit = (width, height)[axis]
    if sign > 0 and box[2 + axis] + distance > limit:
        sign = -1
    elif sign < 0 and box[axis] - distance < 0:
        sign = 1
    moved = box.copy()
    moved[axis] += sign * distance
    moved[2 + axis] += sign * distance
    return moved


def class_choices(class_id: int, parameters: SevereErrorParameters, similar: bool) -> list[int]:
    if similar:
        for group in parameters.similar_class_groups:
            if class_id in group:
                return sorted(group - {class_id})
        return []
    excluded = {class_id}
    for group in parameters.similar_class_groups:
        if class_id in group:
            excluded |= group
    return [index for index in range(len(BDD_CLASSES)) if index not in excluded]


@dataclass(frozen=True)
class ImagePlan:
    """Everything random about one image, drawn once so that levels are nested."""

    order: np.ndarray  # box indices in hit order
    similar_order: np.ndarray  # boxes whose class has a similar group, in hit order
    shift_directions: np.ndarray  # per box: 0 left, 1 right, 2 up, 3 down
    similar_classes: np.ndarray  # per box: replacement inside the group (-1 if none)
    other_classes: np.ndarray  # per box: replacement outside the group
    spawn_boxes: np.ndarray  # spurious boxes, in order of use
    spawn_classes: np.ndarray


def plan_image(
    image_id: str,
    boxes: np.ndarray,
    classes: np.ndarray,
    width: float,
    height: float,
    parameters: CorruptionParameters,
    severe_parameters: SevereErrorParameters,
) -> ImagePlan:
    generator = image_random_generator(parameters.seed, image_id)
    box_count = len(boxes)
    order = generator.permutation(box_count)
    similar_choices = [class_choices(int(c), severe_parameters, True) for c in classes]
    other_choices = [class_choices(int(c), severe_parameters, False) for c in classes]
    similar_classes = np.array(
        [generator.choice(choice) if choice else -1 for choice in similar_choices], dtype=int
    )
    other_classes = np.array([generator.choice(choice) for choice in other_choices], dtype=int)
    similar_order = np.array([index for index in order if similar_classes[index] >= 0], dtype=int)
    shift_directions = generator.integers(0, 4, box_count)
    spawn_boxes, spawn_classes = spurious_boxes(
        generator, boxes, classes, max(box_count, 1), width, height, parameters
    )
    return ImagePlan(
        order, similar_order, shift_directions, similar_classes, other_classes,
        spawn_boxes, spawn_classes,
    )  # fmt: skip


def spurious_boxes(generator, boxes, classes, count, width, height, parameters, attempts=50):
    """`count` boxes sized like the source boxes, placed where they overlap none of them."""
    if len(boxes):
        sizes = np.column_stack([boxes[:, 2] - boxes[:, 0], boxes[:, 3] - boxes[:, 1]])
        class_pool = np.asarray(classes, dtype=int)
    else:
        sizes = np.array([[0.08 * width, 0.08 * height]])
        class_pool = np.arange(len(BDD_CLASSES))
    placed, placed_classes = [], []
    for _ in range(count):
        pick = generator.integers(len(sizes))
        box_width = min(sizes[pick, 0], width)
        box_height = min(sizes[pick, 1], height)
        candidate = None
        for _ in range(attempts):
            x1 = generator.uniform(0, width - box_width)
            y1 = generator.uniform(0, height - box_height)
            candidate = np.array([x1, y1, x1 + box_width, y1 + box_height])
            others = np.vstack([boxes, *placed]) if len(boxes) or placed else np.zeros((0, 4))
            if not len(others) or (
                pairwise_iou(candidate[None], others).max() <= parameters.spawn_maximum_iou
            ):
                break
        placed.append(candidate[None])
        placed_classes.append(int(generator.choice(class_pool)))
    return np.vstack(placed), np.array(placed_classes, dtype=int)


def corrupt_image(
    plan: ImagePlan,
    boxes: np.ndarray,
    classes: np.ndarray,
    confidences: np.ndarray,
    kind: str,
    level: float,
    width: float,
    height: float,
    parameters: CorruptionParameters,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Boxes, classes and confidences of one image corrupted by `kind` at `level`."""
    if kind not in CORRUPTION_KINDS:
        raise ValueError(f"unknown corruption kind '{kind}'; expected {CORRUPTION_KINDS}")
    boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 4).copy()
    classes = np.asarray(classes, dtype=int).copy()
    confidences = np.asarray(confidences, dtype=np.float64).copy()
    box_count = len(boxes)
    keep = np.ones(box_count, dtype=bool)
    if kind == KIND_RELABEL_SIMILAR:
        hit = plan.similar_order[: hit_count(level, len(plan.similar_order))]
        box_kinds = {int(index): KIND_RELABEL_SIMILAR for index in hit}
    elif kind == KIND_SPAWN:
        box_kinds = {}
    else:
        hit = plan.order[: hit_count(level, box_count)]
        if kind == KIND_MIXED:
            box_kinds = {
                int(index): MIXED_BOX_KINDS[position % len(MIXED_BOX_KINDS)]
                for position, index in enumerate(hit)
            }
        else:
            box_kinds = {int(index): kind for index in hit}
    for index, box_kind in box_kinds.items():
        if box_kind == KIND_DROP:
            keep[index] = False
        elif box_kind == KIND_SHIFT:
            boxes[index] = shifted_box(
                boxes[index], plan.shift_directions[index], parameters.shift_target_iou,
                width, height,
            )  # fmt: skip
        elif box_kind == KIND_RELABEL_SIMILAR:
            if plan.similar_classes[index] >= 0:
                classes[index] = plan.similar_classes[index]
            else:  # mixed hits a box without a similar class: fall back to another class
                classes[index] = plan.other_classes[index]
        elif box_kind == KIND_RELABEL_OTHER:
            classes[index] = plan.other_classes[index]
    boxes, classes, confidences = boxes[keep], classes[keep], confidences[keep]
    if kind == KIND_SPAWN:
        spawn_count = hit_count(level, max(box_count, 1))
    elif kind == KIND_MIXED:
        spawn_count = hit_count(level, max(box_count, 1)) // 4
    else:
        spawn_count = 0
    if spawn_count:
        boxes = np.vstack([boxes, plan.spawn_boxes[:spawn_count]])
        classes = np.concatenate([classes, plan.spawn_classes[:spawn_count]])
        confidences = np.concatenate(
            [confidences, np.full(spawn_count, parameters.spawn_confidence)]
        )
    return boxes, classes, confidences


def variant_identifier(image_id: str, kind: str, level: float) -> str:
    return f"{image_id}|{kind}|{level:.2f}"


def build_corrupted_predictions(
    source: pd.DataFrame,
    image_sizes: pd.DataFrame,
    kinds: Sequence[str],
    levels: Sequence[float],
    parameters: CorruptionParameters,
    severe_parameters: SevereErrorParameters,
    default_confidence: float = 1.0,
) -> pd.DataFrame:
    """One block of boxes per (image, kind, level) variant, in CORRUPTED_COLUMNS.

    `source`: boxes to corrupt (image_id, x1..y2, class_id, optional confidence), e.g. the
    YOLO pre-labels of good images or their GT. `image_sizes`: image_id, width, height; every
    image listed there gets variants, also those without any source box."""
    unknown = set(kinds) - set(CORRUPTION_KINDS)
    if unknown:
        raise ValueError(f"unknown corruption kinds {sorted(unknown)}")
    if "confidence" not in source.columns:
        source = source.assign(confidence=default_confidence)
    boxes_by_image = dict(tuple(source.groupby("image_id", sort=False)))
    empty = source.iloc[0:0]
    rows = []
    for size in image_sizes.itertuples(index=False):
        image_boxes = boxes_by_image.get(size.image_id, empty)
        boxes = image_boxes[BOX_COLUMNS].to_numpy(np.float64).reshape(-1, 4)
        classes = image_boxes["class_id"].to_numpy(int)
        confidences = image_boxes["confidence"].to_numpy(np.float64)
        plan = plan_image(
            size.image_id, boxes, classes, float(size.width), float(size.height),
            parameters, severe_parameters,
        )  # fmt: skip
        for kind in kinds:
            for level in levels:
                corrupted_boxes, corrupted_classes, corrupted_confidences = corrupt_image(
                    plan, boxes, classes, confidences, kind, float(level),
                    float(size.width), float(size.height), parameters,
                )  # fmt: skip
                variant_id = variant_identifier(size.image_id, kind, float(level))
                for box, class_id, confidence in zip(
                    corrupted_boxes, corrupted_classes, corrupted_confidences, strict=True
                ):
                    rows.append(
                        (variant_id, size.image_id, kind, float(level), *box, int(class_id),
                         float(confidence))
                    )  # fmt: skip
    frame = pd.DataFrame(rows, columns=CORRUPTED_COLUMNS)
    return frame.astype({"class_id": "int8", "confidence": "float32", "corruption_level": float})


def variant_table(image_ids: Sequence[str], kinds, levels) -> pd.DataFrame:
    """Every (image, kind, level) variant, also those whose corrupted pre-label is empty."""
    return pd.DataFrame(
        [
            (variant_identifier(image_id, kind, float(level)), image_id, kind, float(level))
            for image_id in image_ids
            for kind in kinds
            for level in levels
        ],
        columns=CORRUPTED_COLUMNS[:4],
    )
