"""12-channel heatmap of the YOLO boxes on the P3 grid (PROJECT_PLAN §6, §10; P4-T1).

The grid is the YOLO26 P3 map: 48 x 80 cells of 8 px on the letterboxed 640x384 input
(the 1280x720 image scaled by 0.5, 12 px padding top and bottom), so cell (row, column)
lines up with P3 and with the Student's heatmap tokens (model/token_geometry.py).
Online-safe: pre-labels and the other YOLO candidates only, never GT or the VLM.

Channels 0-8 describe the pre-labels a human will see; 9-11 the YOLO candidates that did
not become pre-labels, i.e. where a missed object (FN) may hide.
"""

from __future__ import annotations

import numpy as np

from alce.data.bdd_labels import BDD_IMAGE_SIZE
from alce.features.box_tokens import SUPPORT_IOU_THRESHOLD, ImageBoxes
from alce.features.image_statistics import SMALL_SHORT_SIDE_PIXELS, pairwise_iou

HEATMAP_VERSION = "v1"
GRID_ROWS, GRID_COLUMNS = 48, 80
INPUT_WIDTH, INPUT_HEIGHT = 640, 384  # YOLO letterboxed input (spike S1)
CELL_PIXELS = 8  # P3 stride
PERSON_CLASSES = ("pedestrian", "rider")
VEHICLE_CLASSES = ("car", "truck", "bus", "train", "motorcycle", "bicycle")
SIGNAL_CLASSES = ("traffic light", "traffic sign")

HEATMAP_CHANNEL_NAMES = (
    "prelabel_coverage",
    "prelabel_confidence",
    "prelabel_log_count",  # log1p(number of pre-labels covering the cell)
    "prelabel_class_entropy",
    "prelabel_low_margin",  # 1 - top2_margin
    "prelabel_person",
    "prelabel_vehicle",
    "prelabel_signal",
    "small_prelabel_center",
    "below_threshold_confidence",  # o2o mappable boxes with conf < tau_pre
    "unmatched_o2m_confidence",  # o2m boxes no pre-label covers (IoU < 0.5)
    "unmatched_person_candidate",  # same two candidate sets, pedestrian / rider only
)


def _cell_ranges(geometry: np.ndarray) -> np.ndarray:
    """(N, 4) row_start, row_end, column_start, column_end (end exclusive, at least 1 cell)."""
    scale = min(INPUT_WIDTH / BDD_IMAGE_SIZE[0], INPUT_HEIGHT / BDD_IMAGE_SIZE[1])
    content_width, content_height = BDD_IMAGE_SIZE[0] * scale, BDD_IMAGE_SIZE[1] * scale
    pad_left, pad_top = (INPUT_WIDTH - content_width) / 2, (INPUT_HEIGHT - content_height) / 2
    center_x, center_y, width, height = geometry.T
    left = ((center_x - width / 2) * content_width + pad_left) / CELL_PIXELS
    right = ((center_x + width / 2) * content_width + pad_left) / CELL_PIXELS
    top = ((center_y - height / 2) * content_height + pad_top) / CELL_PIXELS
    bottom = ((center_y + height / 2) * content_height + pad_top) / CELL_PIXELS
    row_start = np.clip(np.floor(top), 0, GRID_ROWS - 1).astype(int)
    column_start = np.clip(np.floor(left), 0, GRID_COLUMNS - 1).astype(int)
    row_end = np.maximum(np.clip(np.ceil(bottom), 0, GRID_ROWS).astype(int), row_start + 1)
    column_end = np.maximum(np.clip(np.ceil(right), 0, GRID_COLUMNS).astype(int), column_start + 1)
    return np.stack([row_start, row_end, column_start, column_end], axis=1)


def _paint_maximum(channel: np.ndarray, geometry: np.ndarray, values: np.ndarray) -> None:
    for (row_start, row_end, column_start, column_end), value in zip(
        _cell_ranges(geometry), values, strict=True
    ):
        region = channel[row_start:row_end, column_start:column_end]
        np.maximum(region, value, out=region)


def _paint_count(channel: np.ndarray, geometry: np.ndarray) -> None:
    for row_start, row_end, column_start, column_end in _cell_ranges(geometry):
        channel[row_start:row_end, column_start:column_end] += 1.0


def _paint_centers(channel: np.ndarray, geometry: np.ndarray) -> None:
    centers = geometry.copy()
    centers[:, 2:] = 0.0
    for row_start, _, column_start, _ in _cell_ranges(centers):
        channel[row_start, column_start] = 1.0


def compute_heatmap(
    prelabels: ImageBoxes, below_threshold: ImageBoxes, o2m_boxes: ImageBoxes
) -> np.ndarray:
    """(12, 48, 80) float32. below_threshold = mappable o2o boxes under tau_pre;
    o2m_boxes = mappable o2m boxes."""
    heatmap = np.zeros((len(HEATMAP_CHANNEL_NAMES), GRID_ROWS, GRID_COLUMNS), dtype=np.float32)
    geometry = prelabels.geometry
    ones = np.ones(len(prelabels))
    _paint_maximum(heatmap[0], geometry, ones)
    _paint_maximum(heatmap[1], geometry, prelabels.confidence)
    _paint_count(heatmap[2], geometry)
    heatmap[2] = np.log1p(heatmap[2])
    _paint_maximum(heatmap[3], geometry, prelabels.class_entropy)
    _paint_maximum(heatmap[4], geometry, 1.0 - prelabels.top2_margin)
    class_groups = (PERSON_CLASSES, VEHICLE_CLASSES, SIGNAL_CLASSES)
    for channel, class_group in zip((5, 6, 7), class_groups, strict=True):
        selected = np.isin(prelabels.classes, class_group)
        _paint_maximum(heatmap[channel], geometry[selected], ones[selected])
    width_pixels = geometry[:, 2] * BDD_IMAGE_SIZE[0]
    height_pixels = geometry[:, 3] * BDD_IMAGE_SIZE[1]
    small = np.minimum(width_pixels, height_pixels) < SMALL_SHORT_SIDE_PIXELS
    _paint_centers(heatmap[8], geometry[small])

    _paint_maximum(heatmap[9], below_threshold.geometry, below_threshold.confidence)
    covered = pairwise_iou(o2m_boxes.geometry, geometry)
    unmatched = (
        covered.max(axis=1) < SUPPORT_IOU_THRESHOLD
        if covered.shape[1]
        else np.ones(len(o2m_boxes), dtype=bool)
    )
    _paint_maximum(heatmap[10], o2m_boxes.geometry[unmatched], o2m_boxes.confidence[unmatched])
    for candidates, keep in ((o2m_boxes, unmatched), (below_threshold, None)):
        person = np.isin(candidates.classes, PERSON_CLASSES)
        if keep is not None:
            person &= keep
        _paint_maximum(heatmap[11], candidates.geometry[person], candidates.confidence[person])
    return heatmap
