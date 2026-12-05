"""Class definitions shared by GT matching, CVAT guideline and evaluation (I6).

Copied verbatim from PROJECT_PLAN §8. The minimum GT size lives in configs/data.yaml.
"""

from __future__ import annotations

BDD_CLASSES = [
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
]

# Other COCO classes -> bdd_cls = None: stored as features, never part of the pre-label.
COCO_TO_BDD = {
    "person": "pedestrian",
    "bicycle": "bicycle",
    "car": "car",
    "motorcycle": "motorcycle",
    "bus": "bus",
    "train": "train",
    "truck": "truck",
    "traffic light": "traffic light",
    "stop sign": "traffic sign",
}


def map_coco_class_to_bdd(coco_class_name: str) -> str | None:
    return COCO_TO_BDD.get(coco_class_name)
