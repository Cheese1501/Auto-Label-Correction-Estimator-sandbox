"""Label augmentation for Student stage 1 (PROJECT_PLAN §9 P4-T1, §11 test_augment).

The image (and so every cached YOLO / DINO feature) stays the same; only the pre-label set
a human would correct changes, and the targets are recomputed by matching the new set to
the GT exactly as targets.parquet was built (§8). Four operations, each per box:

  * delete  -> the object usually becomes a FN (synthetic missed object)
  * jitter  -> centre / size noise: loc error, or TP -> FP + FN when IoU drops below 0.5
  * class   -> another pre-label class: cls error
  * promote -> a real YOLO o2o candidate below tau_pre becomes a pre-label: usually a FP.
    A real candidate keeps real confidence, class margin and o2m support, unlike a pasted
    random box that the Student could spot as fake from its features alone.

Deleted / promoted / changed boxes alter F_box, the heatmap and the 44 box statistics; the
dataset recomputes all of them from the augmented set (otherwise a mismatch between them
would itself reveal the augmentation, and with it the label).
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from typing import Any

import numpy as np

from alce.data.bdd_labels import BDDImage
from alce.data.class_mapping import BDD_CLASSES
from alce.data.matching import (
    LABEL_CLASS_ERROR,
    MATCHED_LABELS,
    MatchingParameters,
    match_boxes,
)
from alce.data.targets import TimeCostCoefficients, compute_q_proxy, compute_t_proxy
from alce.features.box_tokens import ImageBoxes
from alce.features.image_statistics import PRELABEL_CLASSES

AUGMENTED_BOX_ID = -1


@dataclass(frozen=True)
class AugmentationSettings:
    image_probability: float = 0.5  # share of samples that are augmented at all
    delete_probability: float = 0.1  # per pre-label
    jitter_probability: float = 0.15
    jitter_scale: float = 0.15  # centre noise in box sizes, log-size noise
    class_change_probability: float = 0.05
    promote_maximum: int = 2  # candidates promoted per augmented image: 0..maximum
    promote_minimum_confidence: float = 0.1

    @classmethod
    def from_mapping(cls, values: dict[str, Any]) -> AugmentationSettings:
        known = {field.name for field in fields(cls)}
        unknown = set(values) - known
        if unknown:
            raise KeyError(f"unknown augmentation settings {sorted(unknown)}")
        return cls(**values)


@dataclass
class AugmentedBoxes:
    prelabels: ImageBoxes
    other_o2o: ImageBoxes  # o2o boxes that are not pre-labels (promoted ones removed)
    changed: bool


def delete_boxes(boxes: ImageBoxes, delete: np.ndarray) -> ImageBoxes:
    return boxes.select(~delete)


def jitter_boxes(
    boxes: ImageBoxes, jitter: np.ndarray, scale: float, random: np.random.Generator
) -> ImageBoxes:
    geometry = boxes.geometry.copy()
    count = int(jitter.sum())
    if count:
        selected = geometry[jitter]
        noise = random.normal(0.0, scale, size=(count, 4))
        selected[:, 0] += noise[:, 0] * selected[:, 2]
        selected[:, 1] += noise[:, 1] * selected[:, 3]
        selected[:, 2] *= np.exp(noise[:, 2])
        selected[:, 3] *= np.exp(noise[:, 3])
        selected[:, :2] = np.clip(selected[:, :2], 0.0, 1.0)
        selected[:, 2:] = np.clip(selected[:, 2:], 1e-3, 1.0)
        geometry[jitter] = selected
    box_ids = boxes.box_ids.copy()
    box_ids[jitter] = AUGMENTED_BOX_ID
    return ImageBoxes(
        geometry,
        boxes.confidence,
        boxes.top2_margin,
        boxes.class_entropy,
        boxes.classes,
        box_ids,
    )


def change_classes(
    boxes: ImageBoxes, change: np.ndarray, random: np.random.Generator
) -> ImageBoxes:
    classes = boxes.classes.copy()
    box_ids = boxes.box_ids.copy()
    for index in np.flatnonzero(change):
        choices = [name for name in PRELABEL_CLASSES if name != classes[index]]
        classes[index] = choices[random.integers(len(choices))]
        box_ids[index] = AUGMENTED_BOX_ID
    return ImageBoxes(
        boxes.geometry,
        boxes.confidence,
        boxes.top2_margin,
        boxes.class_entropy,
        classes,
        box_ids,
    )


def promote_candidates(
    prelabels: ImageBoxes,
    other_o2o: ImageBoxes,
    count: int,
    minimum_confidence: float,
    random: np.random.Generator,
) -> tuple[ImageBoxes, ImageBoxes]:
    """Move up to `count` mappable o2o candidates (conf >= minimum) into the pre-labels."""
    eligible = np.flatnonzero(
        np.array([name is not None for name in other_o2o.classes], dtype=bool)
        & (other_o2o.confidence >= minimum_confidence)
    )
    count = min(count, len(eligible))
    if count == 0:
        return prelabels, other_o2o
    weights = other_o2o.confidence[eligible]
    chosen = random.choice(eligible, size=count, replace=False, p=weights / weights.sum())
    taken = np.zeros(len(other_o2o), dtype=bool)
    taken[chosen] = True
    promoted = other_o2o.select(taken)
    promoted.box_ids = np.full(count, AUGMENTED_BOX_ID)
    return ImageBoxes.concatenate(prelabels, promoted), other_o2o.select(~taken)


def augment_boxes(
    prelabels: ImageBoxes,
    other_o2o: ImageBoxes,
    settings: AugmentationSettings,
    random: np.random.Generator,
) -> AugmentedBoxes:
    if random.random() >= settings.image_probability:
        return AugmentedBoxes(prelabels, other_o2o, changed=False)
    count = len(prelabels)
    delete = random.random(count) < settings.delete_probability
    jitter = random.random(count) < settings.jitter_probability
    change = random.random(count) < settings.class_change_probability
    boxes = jitter_boxes(prelabels, jitter, settings.jitter_scale, random)
    boxes = change_classes(boxes, change, random)
    boxes = delete_boxes(boxes, delete)
    promote_count = int(random.integers(settings.promote_maximum + 1))
    boxes, other_o2o = promote_candidates(
        boxes, other_o2o, promote_count, settings.promote_minimum_confidence, random
    )
    changed = bool(delete.any() or jitter.any() or change.any() or promote_count)
    return AugmentedBoxes(boxes, other_o2o, changed)


# ---- targets from GT -------------------------------------------------------------------------


@dataclass
class ImageTargets:
    tp: int
    fp: int
    fn: int
    n_loc: int
    n_cls: int
    q_proxy: float
    t_proxy: float
    box_labels: list[str]  # per pre-label, in the order of the box set
    box_ious: np.ndarray
    false_negative_boxes: np.ndarray  # (K, 4) normalised cx, cy, w, h
    false_negative_classes: np.ndarray  # (K,) index into BDD_CLASSES

    @property
    def box_is_true_positive(self) -> np.ndarray:
        return np.array([label in MATCHED_LABELS for label in self.box_labels], dtype=bool)

    @property
    def box_class_swapped(self) -> np.ndarray:
        return np.array([label == LABEL_CLASS_ERROR for label in self.box_labels], dtype=bool)


def compute_targets(
    prelabels: ImageBoxes,
    image: BDDImage,
    parameters: MatchingParameters,
    coefficients: TimeCostCoefficients,
) -> ImageTargets:
    """Same matching and proxies as targets.parquet (alce.data.targets), on any box set."""
    ground_truth = np.array(
        [[box.x1, box.y1, box.x2, box.y2] for box in image.boxes], dtype=np.float64
    ).reshape(-1, 4)
    ground_truth_classes = [box.category for box in image.boxes]
    result = match_boxes(
        prelabels.corner_pixels(),
        list(prelabels.classes),
        ground_truth,
        ground_truth_classes,
        parameters,
    )
    counts = result.counts
    error_counts = dict(
        tp=counts.tp, fp=counts.fp, fn=counts.fn, n_loc=counts.n_loc, n_cls=counts.n_cls
    )
    missed = ground_truth[result.false_negative_indices].reshape(-1, 4)
    false_negative_boxes = np.stack(
        [
            (missed[:, 0] + missed[:, 2]) / 2 / image.width,
            (missed[:, 1] + missed[:, 3]) / 2 / image.height,
            (missed[:, 2] - missed[:, 0]) / image.width,
            (missed[:, 3] - missed[:, 1]) / image.height,
        ],
        axis=1,
    ).reshape(-1, 4)
    false_negative_classes = np.array(
        [BDD_CLASSES.index(ground_truth_classes[index]) for index in result.false_negative_indices],
        dtype=np.int64,
    )
    return ImageTargets(
        **error_counts,
        q_proxy=compute_q_proxy(**error_counts),
        t_proxy=compute_t_proxy(**error_counts, coefficients=coefficients),
        box_labels=list(result.box_labels),
        box_ious=np.asarray(result.box_ious, dtype=np.float64),
        false_negative_boxes=false_negative_boxes,
        false_negative_classes=false_negative_classes,
    )
