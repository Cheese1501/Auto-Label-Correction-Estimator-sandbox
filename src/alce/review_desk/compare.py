"""Box comparisons for the review desk: what the annotator changed in CVAT, and how the machine
labels and the corrected labels score against ground truth when an image has one.

Pure functions (no network, no FastAPI) so they are unit-tested without the servers.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

# BDD100K label files use short names for some classes; YOLO / CVAT use the long ones.
BDD_CATEGORY_NAMES = {"person": "pedestrian", "bike": "bicycle", "motor": "motorcycle"}
DETECTION_CLASSES = {
    "pedestrian",
    "rider",
    "car",
    "truck",
    "bus",
    "train",
    "motorcycle",
    "bicycle",
    "traffic light",
    "traffic sign",
}

UNCHANGED_IOU = 0.97  # same class and nearly the same box: the annotator kept it
ADJUSTED_IOU = 0.3  # same class, overlapping: the annotator moved or resized it
RELABELED_IOU = 0.5  # other class on the same object: the annotator changed the class
TRUTH_IOU = 0.5  # PASCAL VOC rule for a correct detection


@dataclass(frozen=True)
class Box:
    label: str
    x1: float
    y1: float
    x2: float
    y2: float

    def as_list(self) -> list[float]:
        return [self.x1, self.y1, self.x2, self.y2]


def intersection_over_union(first: Box, second: Box) -> float:
    width = max(0.0, min(first.x2, second.x2) - max(first.x1, second.x1))
    height = max(0.0, min(first.y2, second.y2) - max(first.y1, second.y1))
    intersection = width * height
    union = (
        (first.x2 - first.x1) * (first.y2 - first.y1)
        + (second.x2 - second.x1) * (second.y2 - second.y1)
        - intersection
    )
    return intersection / union if union > 0 else 0.0


def _greedy_pairs(
    originals: list[Box], finals: list[Box], minimum_iou: float, same_label: bool | None
) -> list[tuple[int, int, float]]:
    """Pairs (original index, final index, IoU), highest IoU first, each box used once.
    same_label True keeps only equal labels, False only different labels, None both."""
    candidates = []
    for original_index, original in enumerate(originals):
        for final_index, final in enumerate(finals):
            if same_label is True and original.label != final.label:
                continue
            if same_label is False and original.label == final.label:
                continue
            overlap = intersection_over_union(original, final)
            if overlap >= minimum_iou:
                candidates.append((overlap, original_index, final_index))
    pairs, used_original, used_final = [], set(), set()
    for overlap, original_index, final_index in sorted(candidates, reverse=True):
        if original_index in used_original or final_index in used_final:
            continue
        used_original.add(original_index)
        used_final.add(final_index)
        pairs.append((original_index, final_index, overlap))
    return pairs


def compare_edits(originals: list[Box], finals: list[Box]) -> dict:
    """What changed between the machine labels sent to CVAT and the labels after correction."""
    same = _greedy_pairs(originals, finals, ADJUSTED_IOU, same_label=True)
    unchanged = [pair for pair in same if pair[2] >= UNCHANGED_IOU]
    adjusted = [pair for pair in same if pair[2] < UNCHANGED_IOU]
    left_original = [i for i in range(len(originals)) if i not in {p[0] for p in same}]
    left_final = [i for i in range(len(finals)) if i not in {p[1] for p in same}]
    relabeled_local = _greedy_pairs(
        [originals[i] for i in left_original],
        [finals[i] for i in left_final],
        RELABELED_IOU,
        same_label=False,
    )
    relabeled = [(left_original[a], left_final[b], overlap) for a, b, overlap in relabeled_local]
    deleted = [i for i in left_original if i not in {p[0] for p in relabeled}]
    added = [i for i in left_final if i not in {p[1] for p in relabeled}]
    return {
        "machine_boxes": len(originals),
        "final_boxes": len(finals),
        "unchanged": len(unchanged),
        "adjusted": len(adjusted),
        "relabeled": len(relabeled),
        "deleted": len(deleted),
        "added": len(added),
        "added_boxes": [finals[i].as_list() + [finals[i].label] for i in added],
        "deleted_boxes": [originals[i].as_list() + [originals[i].label] for i in deleted],
    }


def score_against_truth(boxes: list[Box], truth: list[Box]) -> dict:
    """Correct = same class and IoU >= 0.5 (one-to-one). Error rate = (missed + extra) / truth
    objects, a plain count (not the severity-weighted rate of the ALCE study)."""
    pairs = _greedy_pairs(truth, boxes, TRUTH_IOU, same_label=True)
    correct = len(pairs)
    missed_indices = [i for i in range(len(truth)) if i not in {p[0] for p in pairs}]
    extra = len(boxes) - correct
    missed = len(missed_indices)
    total = max(len(truth), 1)
    return {
        "truth_objects": len(truth),
        "boxes": len(boxes),
        "correct": correct,
        "missed": missed,
        "extra": extra,
        "error_rate": (missed + extra) / total,
        "missed_boxes": [truth[i].as_list() + [truth[i].label] for i in missed_indices],
    }


def load_truth_labels(path: Path) -> dict[str, list[Box]]:
    """BDD100K detection labels (a JSON list of frames) -> boxes per image file stem."""
    path = Path(path)
    if not path.is_file():
        return {}
    frames = json.loads(path.read_text(encoding="utf-8"))
    result = {}
    for frame in frames:
        boxes = []
        for label in frame.get("labels") or []:
            box = label.get("box2d")
            category = BDD_CATEGORY_NAMES.get(label.get("category"), label.get("category"))
            if not box or category not in DETECTION_CLASSES:
                continue
            boxes.append(Box(category, box["x1"], box["y1"], box["x2"], box["y2"]))
        result[Path(frame["name"]).stem] = boxes
    return result
