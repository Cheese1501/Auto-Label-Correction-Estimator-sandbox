"""Second-opinion features: the same YOLO26s run at a higher input size (1280 px by default)
compared with the stored pre-label (640 px).

Most pre-label errors are missed small objects, and the base features only describe what the
640 px run itself saw (its confidences, its boxes below the threshold). A box the 1280 px run
finds with some confidence, where no pre-label box overlaps it, is a direct sign of a missed
object; a pre-label box the 1280 px run does not confirm is a sign of a false box. Matching is
class-agnostic (a different class on an overlapping box is counted separately as a class
disagreement). Features never read GT or targets: both inputs are detector outputs.

The function is shared by `extract-second-opinion-features` and, once adopted, the serving API
(same rule as `build_feature_frame`).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from alce.data.schema import CLASS_ID_BY_NAME
from alce.matching.iou import pairwise_iou

GROUP = "second_opinion"
SECOND_OPINION_FEATURE_VERSION = "second_opinion_v1"
BOX_COLUMNS = ["x1", "y1", "x2", "y2"]
CLASS_GROUPS = {
    "person": ("pedestrian", "rider"),
    "vehicle": ("car", "truck", "bus", "train"),
    "two_wheeler": ("motorcycle", "bicycle"),
    "traffic": ("traffic light", "traffic sign"),
}
CLASS_GROUP_BY_ID = {
    CLASS_ID_BY_NAME[name]: group for group, names in CLASS_GROUPS.items() for name in names
}


@dataclass(frozen=True)
class SecondOpinionSettings:
    image_size: int = 1280
    batch_size: int = 8
    store_confidence_threshold: float = 0.10
    rows_per_part: int = 2000
    match_iou: float = 0.3
    confidence_levels: tuple[float, ...] = (0.25, 0.5)
    small_box_side_maximum: float = 32.0

    def __post_init__(self):
        if not 0.0 < self.match_iou < 1.0:
            raise ValueError("match_iou must be in (0, 1)")
        if not self.confidence_levels or any(
            level < self.store_confidence_threshold for level in self.confidence_levels
        ):
            raise ValueError("confidence levels must be at or above the store threshold")

    @classmethod
    def from_configuration(cls) -> SecondOpinionSettings:
        from alce.configuration import load_configuration

        values = load_configuration("detector")["second_opinion"]
        return cls(
            image_size=int(values["image_size"]),
            batch_size=int(values["batch_size"]),
            store_confidence_threshold=float(values["store_confidence_threshold"]),
            rows_per_part=int(values["rows_per_part"]),
            match_iou=float(values["match_iou"]),
            confidence_levels=tuple(float(level) for level in values["confidence_levels"]),
            small_box_side_maximum=float(values["small_box_side_maximum"]),
        )


def _level_name(level: float) -> str:
    return f"c{round(level * 100):02d}"


def second_opinion_column_names(settings: SecondOpinionSettings) -> list[str]:
    names = []
    for level in settings.confidence_levels:
        suffix = _level_name(level)
        names += [
            f"{GROUP}__box_count_{suffix}",
            f"{GROUP}__unmatched_count_{suffix}",
            f"{GROUP}__unmatched_small_count_{suffix}",
            f"{GROUP}__unmatched_fraction_{suffix}",
            *(f"{GROUP}__unmatched_{group}_count_{suffix}" for group in CLASS_GROUPS),
        ]
    names += [
        f"{GROUP}__unmatched_confidence_sum",
        f"{GROUP}__unmatched_person_confidence_maximum",
        f"{GROUP}__prelabel_unconfirmed_count",
        f"{GROUP}__prelabel_unconfirmed_fraction",
        f"{GROUP}__class_disagreement_count",
    ]
    return names


def image_second_opinion_features(
    prelabel_boxes: np.ndarray,
    prelabel_classes: np.ndarray,
    second_boxes: np.ndarray,
    second_classes: np.ndarray,
    second_confidences: np.ndarray,
    settings: SecondOpinionSettings,
) -> dict[str, float]:
    """Features of one image. Pre-label = 640 px boxes at the locked threshold; second = every
    stored 1280 px box (confidence >= its store threshold)."""
    prelabel_boxes = np.asarray(prelabel_boxes, np.float64).reshape(-1, 4)
    second_boxes = np.asarray(second_boxes, np.float64).reshape(-1, 4)
    prelabel_classes = np.asarray(prelabel_classes, int)
    second_classes = np.asarray(second_classes, int)
    second_confidences = np.asarray(second_confidences, np.float64)
    overlap = pairwise_iou(second_boxes, prelabel_boxes)  # (second, prelabel)
    best_overlap = overlap.max(axis=1) if overlap.size else np.zeros(len(second_boxes))
    unmatched = best_overlap < settings.match_iou
    sides = np.minimum(
        second_boxes[:, 2] - second_boxes[:, 0], second_boxes[:, 3] - second_boxes[:, 1]
    )
    small = sides <= settings.small_box_side_maximum
    groups = np.array([CLASS_GROUP_BY_ID.get(int(value), "") for value in second_classes])
    features: dict[str, float] = {}
    for level in settings.confidence_levels:
        suffix = _level_name(level)
        confident = second_confidences >= level
        missing = confident & unmatched
        features[f"{GROUP}__box_count_{suffix}"] = float(confident.sum())
        features[f"{GROUP}__unmatched_count_{suffix}"] = float(missing.sum())
        features[f"{GROUP}__unmatched_small_count_{suffix}"] = float((missing & small).sum())
        # share of the objects seen by either run that only the 1280 px run saw
        features[f"{GROUP}__unmatched_fraction_{suffix}"] = float(
            missing.sum() / max(len(prelabel_boxes) + missing.sum(), 1)
        )
        for group in CLASS_GROUPS:
            features[f"{GROUP}__unmatched_{group}_count_{suffix}"] = float(
                (missing & (groups == group)).sum()
            )
    features[f"{GROUP}__unmatched_confidence_sum"] = float(second_confidences[unmatched].sum())
    person_missing = unmatched & (groups == "person")
    features[f"{GROUP}__unmatched_person_confidence_maximum"] = float(
        second_confidences[person_missing].max() if person_missing.any() else 0.0
    )
    confirmed = (
        overlap.max(axis=0) >= settings.match_iou
        if overlap.size
        else np.zeros(len(prelabel_boxes), bool)
    )
    features[f"{GROUP}__prelabel_unconfirmed_count"] = float((~confirmed).sum())
    features[f"{GROUP}__prelabel_unconfirmed_fraction"] = float(
        (~confirmed).mean() if len(prelabel_boxes) else 0.0
    )
    disagreement = 0
    if overlap.size:
        for prelabel_index in range(len(prelabel_boxes)):
            second_index = int(overlap[:, prelabel_index].argmax())
            if (
                overlap[second_index, prelabel_index] >= 0.5
                and second_classes[second_index] != prelabel_classes[prelabel_index]
            ):
                disagreement += 1
    features[f"{GROUP}__class_disagreement_count"] = float(disagreement)
    return features


def build_second_opinion_features(
    image_ids,
    predictions: pd.DataFrame,
    second_predictions: pd.DataFrame,
    prelabel_threshold: float,
    settings: SecondOpinionSettings,
) -> pd.DataFrame:
    """One row per image id (images with no box in either run get zeros)."""
    prelabels = predictions[predictions["confidence"] >= prelabel_threshold]
    second = second_predictions[
        second_predictions["confidence"] >= settings.store_confidence_threshold
    ]
    prelabels_by_image = {image_id: rows for image_id, rows in prelabels.groupby("image_id")}
    second_by_image = {image_id: rows for image_id, rows in second.groupby("image_id")}
    empty = pd.DataFrame(columns=[*BOX_COLUMNS, "class_id", "confidence"])
    rows = []
    for image_id in image_ids:
        first = prelabels_by_image.get(image_id, empty)
        other = second_by_image.get(image_id, empty)
        rows.append(
            {
                "image_id": image_id,
                **image_second_opinion_features(
                    first[BOX_COLUMNS].to_numpy(np.float64),
                    first["class_id"].to_numpy(),
                    other[BOX_COLUMNS].to_numpy(np.float64),
                    other["class_id"].to_numpy(),
                    other["confidence"].to_numpy(np.float64),
                    settings,
                ),
            }
        )
    columns = ["image_id", *second_opinion_column_names(settings)]
    frame = pd.DataFrame(rows, columns=columns)
    return frame.astype({name: np.float32 for name in columns[1:]})
