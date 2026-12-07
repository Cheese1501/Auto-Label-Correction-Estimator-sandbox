"""Per pre-label box features F_box for the Student (PROJECT_PLAN §6, §10; P4-T1).

Online-safe: only YOLO outputs of the image (pre-labels, both heads), never GT or the VLM.
Geometry (cx, cy, w, h) also goes to the Student separately as `box_geometry`; the logs
of the size here give it the scale directly.

Bump BOX_FEATURE_VERSION whenever a definition changes (and `box_feature_count` in
configs/student.yaml when the count changes).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from alce.data.bdd_labels import BDD_IMAGE_SIZE
from alce.data.class_mapping import BDD_CLASSES
from alce.features.image_statistics import (
    CROWDING_IOU_THRESHOLD,
    SMALL_SHORT_SIDE_PIXELS,
    pairwise_iou,
)

BOX_FEATURE_VERSION = "v1"
SUPPORT_IOU_THRESHOLD = 0.5  # an o2m box "supports" a pre-label at IoU >= 0.5

BOX_FEATURE_NAMES = (
    "confidence",
    "top2_margin",
    "class_entropy",
    *(f"class_{class_name.replace(' ', '_')}" for class_name in BDD_CLASSES),
    "log_width_pixels",  # log(pixels) / log(1280)
    "log_height_pixels",
    "is_small",  # short side < 32 px
    "maximum_iou_other_prelabel",
    "log_count_overlapping_prelabels",  # IoU > 0.3
    "best_o2m_iou",
    "best_o2m_confidence",
    "log_count_supporting_o2m",  # o2m boxes with IoU >= 0.5
    "best_o2m_same_class",
    "border_distance",  # smallest gap to an image edge, 0 = touching (truncated)
    "confidence_rank",  # 0 = most confident pre-label of the image, 1 = least
)


@dataclass
class ImageBoxes:
    """A set of YOLO boxes of one image (normalised cx, cy, w, h on the original image)."""

    geometry: np.ndarray  # (N, 4) float
    confidence: np.ndarray  # (N,)
    top2_margin: np.ndarray  # (N,)
    class_entropy: np.ndarray  # (N,)
    classes: np.ndarray  # (N,) object array of BDD class names (None = unmappable)
    box_ids: np.ndarray  # (N,) int; -1 for boxes created by augmentation

    def __len__(self) -> int:
        return len(self.geometry)

    @classmethod
    def empty(cls) -> ImageBoxes:
        return cls(
            np.zeros((0, 4)),
            np.zeros(0),
            np.zeros(0),
            np.zeros(0),
            np.zeros(0, dtype=object),
            np.zeros(0, dtype=np.int64),
        )

    @classmethod
    def from_frame(cls, rows: pd.DataFrame) -> ImageBoxes:
        """yolo_preds.parquet rows, kept in box_id order."""
        rows = rows.sort_values("box_id")
        return cls(
            geometry=rows[["cx", "cy", "w", "h"]].to_numpy(np.float64),
            confidence=rows["conf"].to_numpy(np.float64),
            top2_margin=rows["top2_margin"].to_numpy(np.float64),
            class_entropy=rows["cls_entropy"].to_numpy(np.float64),
            classes=rows["bdd_cls"].to_numpy(object),
            box_ids=rows["box_id"].to_numpy(np.int64),
        )

    def select(self, keep: np.ndarray) -> ImageBoxes:
        return ImageBoxes(
            self.geometry[keep],
            self.confidence[keep],
            self.top2_margin[keep],
            self.class_entropy[keep],
            self.classes[keep],
            self.box_ids[keep],
        )

    @staticmethod
    def concatenate(first: ImageBoxes, second: ImageBoxes) -> ImageBoxes:
        return ImageBoxes(
            np.concatenate([first.geometry, second.geometry]).reshape(-1, 4),
            np.concatenate([first.confidence, second.confidence]),
            np.concatenate([first.top2_margin, second.top2_margin]),
            np.concatenate([first.class_entropy, second.class_entropy]),
            np.concatenate([first.classes, second.classes]),
            np.concatenate([first.box_ids, second.box_ids]),
        )

    def to_frame(self, head: str, is_prelabel: bool) -> pd.DataFrame:
        """Back to yolo_preds columns, for compute_box_statistics."""
        return pd.DataFrame(
            {
                "head": head,
                "cx": self.geometry[:, 0],
                "cy": self.geometry[:, 1],
                "w": self.geometry[:, 2],
                "h": self.geometry[:, 3],
                "conf": self.confidence,
                "bdd_cls": self.classes,
                "top2_margin": self.top2_margin,
                "cls_entropy": self.class_entropy,
                "is_prelabel": is_prelabel,
            }
        )

    def corner_pixels(self) -> np.ndarray:
        """(N, 4) x1, y1, x2, y2 in pixels of the original image (for matching to GT)."""
        width, height = BDD_IMAGE_SIZE
        center_x, center_y, box_width, box_height = self.geometry.T
        return np.stack(
            [
                (center_x - box_width / 2) * width,
                (center_y - box_height / 2) * height,
                (center_x + box_width / 2) * width,
                (center_y + box_height / 2) * height,
            ],
            axis=1,
        ).reshape(-1, 4)


def compute_box_features(prelabels: ImageBoxes, o2m_boxes: ImageBoxes) -> np.ndarray:
    """(N, 24) float32 features of the pre-labels; o2m_boxes = mappable o2m boxes."""
    count = len(prelabels)
    features = np.zeros((count, len(BOX_FEATURE_NAMES)), dtype=np.float32)
    if count == 0:
        return features
    image_width, image_height = BDD_IMAGE_SIZE
    geometry = prelabels.geometry
    width_pixels = np.maximum(geometry[:, 2] * image_width, 1.0)
    height_pixels = np.maximum(geometry[:, 3] * image_height, 1.0)
    class_one_hot = np.array(
        [[class_name == name for name in BDD_CLASSES] for class_name in prelabels.classes],
        dtype=np.float32,
    ).reshape(count, len(BDD_CLASSES))

    prelabel_iou = pairwise_iou(geometry, geometry)
    np.fill_diagonal(prelabel_iou, 0.0)
    to_o2m = pairwise_iou(geometry, o2m_boxes.geometry)
    if to_o2m.shape[1]:
        best_o2m = to_o2m.argmax(axis=1)
        best_o2m_iou = to_o2m[np.arange(count), best_o2m]
        best_o2m_confidence = o2m_boxes.confidence[best_o2m]
        best_o2m_same_class = (o2m_boxes.classes[best_o2m] == prelabels.classes) & (
            best_o2m_iou > 0
        )
        supporting = (to_o2m >= SUPPORT_IOU_THRESHOLD).sum(axis=1)
    else:
        best_o2m_iou = best_o2m_confidence = np.zeros(count)
        best_o2m_same_class = np.zeros(count, dtype=bool)
        supporting = np.zeros(count)

    corners = np.stack(
        [
            geometry[:, 0] - geometry[:, 2] / 2,
            geometry[:, 1] - geometry[:, 3] / 2,
            1.0 - (geometry[:, 0] + geometry[:, 2] / 2),
            1.0 - (geometry[:, 1] + geometry[:, 3] / 2),
        ],
        axis=1,
    )
    order = np.argsort(-prelabels.confidence, kind="stable")
    rank = np.empty(count)
    rank[order] = np.arange(count)

    columns = [
        prelabels.confidence,
        prelabels.top2_margin,
        prelabels.class_entropy,
        *class_one_hot.T,
        np.log(width_pixels) / np.log(image_width),
        np.log(height_pixels) / np.log(image_width),
        np.minimum(width_pixels, height_pixels) < SMALL_SHORT_SIDE_PIXELS,
        prelabel_iou.max(axis=1) if count > 1 else np.zeros(count),
        np.log1p((prelabel_iou > CROWDING_IOU_THRESHOLD).sum(axis=1)),
        best_o2m_iou,
        best_o2m_confidence,
        np.log1p(supporting),
        best_o2m_same_class,
        np.clip(corners.min(axis=1), 0.0, None),
        rank / max(count - 1, 1),
    ]
    features[:] = np.stack([np.asarray(column, dtype=np.float32) for column in columns], axis=1)
    return features
