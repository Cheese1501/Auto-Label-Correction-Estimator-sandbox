"""Scene context targets of the Student, read from the BDD labels (PROJECT_PLAN §10, §13).

The Student's auxiliary context heads learn what BDD already records for every image:
time of day, weather, scene type (one class each) and the share of GT objects flagged
occluded. Spike S3 showed that the VLM teacher only reproduced lighting reliably, which BDD
`timeofday` gives exactly and for free (decision 2026-12-07).

These are training targets only: the Student predicts them from the image features, so
nothing here is needed online.
"""

from __future__ import annotations

from dataclasses import dataclass

from alce.data.bdd_labels import BDDImage

UNDEFINED_CLASS = -1  # BDD "undefined" (or an unknown value): no target for that image

SCENE_CATEGORY_VALUES: dict[str, tuple[str, ...]] = {
    "time_of_day": ("daytime", "night", "dawn/dusk"),
    "weather": ("clear", "overcast", "partly cloudy", "rainy", "snowy", "foggy"),
    "scene": ("city street", "highway", "residential", "parking lot", "tunnel", "gas stations"),
}


@dataclass(frozen=True)
class SceneAttributeTargets:
    category_classes: dict[str, int]  # name -> index into SCENE_CATEGORY_VALUES[name] or -1
    occluded_fraction: float | None  # None when the image has no object above the size limit


def scene_attribute_targets(image: BDDImage, minimum_side_pixels: float) -> SceneAttributeTargets:
    """BDD image attributes -> class indices; occluded share over objects >= the size limit
    (smaller ones are ignored, as in matching)."""
    categories = {}
    for name, values in SCENE_CATEGORY_VALUES.items():
        value = getattr(image, name)
        categories[name] = values.index(value) if value in values else UNDEFINED_CLASS
    counted = [
        box for box in image.boxes if min(box.x2 - box.x1, box.y2 - box.y1) >= minimum_side_pixels
    ]
    occluded_fraction = sum(box.occluded for box in counted) / len(counted) if counted else None
    return SceneAttributeTargets(categories, occluded_fraction)
