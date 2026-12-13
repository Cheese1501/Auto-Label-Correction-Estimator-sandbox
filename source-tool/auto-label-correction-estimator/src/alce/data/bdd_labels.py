"""Read BDD100K detection labels (2018 release, Scalabel-style JSON list of frames).

Only labels carrying `box2d` are kept (lane / drivable-area polygons are dropped).
2018 category names are renamed to the plan's names (BDD2018_CATEGORY_RENAMES) so every
later stage sees exactly BDD_CLASSES; rider and pedestrian stay separate (PROJECT_PLAN §3).
"""

from __future__ import annotations

import json
import random
import shutil
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

from alce.data.schema import BDD_CLASSES

BDD2018_CATEGORY_RENAMES = {"person": "pedestrian", "bike": "bicycle", "motor": "motorcycle"}
BDD_IMAGE_SIZE = (1280, 720)  # every BDD100K image (width, height)
IMAGE_ATTRIBUTES = ("time_of_day", "weather", "scene")


@dataclass(frozen=True)
class GroundTruthBox:
    x1: float
    y1: float
    x2: float
    y2: float
    category: str
    occluded: bool
    truncated: bool
    label_id: int


@dataclass(frozen=True)
class BDDImage:
    image_id: str  # file name without extension (schema key, §7)
    file_name: str
    time_of_day: str
    weather: str
    scene: str
    boxes: tuple[GroundTruthBox, ...]
    width: int = BDD_IMAGE_SIZE[0]
    height: int = BDD_IMAGE_SIZE[1]

    @property
    def categories(self) -> set[str]:
        return {box.category for box in self.boxes}


def _parse_ground_truth_box(label: dict, image_name: str) -> GroundTruthBox:
    category = BDD2018_CATEGORY_RENAMES.get(label["category"], label["category"])
    if category not in BDD_CLASSES:
        raise ValueError(f"{image_name}: unknown box category '{label['category']}'")
    box = label["box2d"]
    attributes = label.get("attributes") or {}
    return GroundTruthBox(
        x1=float(box["x1"]),
        y1=float(box["y1"]),
        x2=float(box["x2"]),
        y2=float(box["y2"]),
        category=category,
        occluded=bool(attributes.get("occluded", False)),
        truncated=bool(attributes.get("truncated", False)),
        label_id=int(label.get("id", -1)),
    )


def parse_label_frames(frames: Iterable[dict]) -> list[BDDImage]:
    images, seen_names = [], set()
    for frame in frames:
        name = frame["name"]
        if name in seen_names:
            raise ValueError(f"duplicate image '{name}' in labels")
        seen_names.add(name)
        attributes = frame.get("attributes") or {}
        boxes = tuple(
            _parse_ground_truth_box(label, name)
            for label in frame.get("labels") or []
            if "box2d" in label
        )
        images.append(
            BDDImage(
                image_id=Path(name).stem,
                file_name=name,
                time_of_day=attributes.get("timeofday", "undefined"),
                weather=attributes.get("weather", "undefined"),
                scene=attributes.get("scene", "undefined"),
                boxes=boxes,
            )
        )
    return images


def _read_label_frames(path: Path) -> list[dict]:
    with Path(path).open(encoding="utf-8") as file:
        return json.load(file)


def load_bdd_labels(path: Path) -> list[BDDImage]:
    return parse_label_frames(_read_label_frames(path))


def count_boxes_per_class(images: Iterable[BDDImage]) -> dict[str, int]:
    counter = Counter(box.category for image in images for box in image.boxes)
    return {class_name: counter.get(class_name, 0) for class_name in BDD_CLASSES}


def count_images_per_attribute(images: Sequence[BDDImage]) -> dict[str, dict[str, int]]:
    return {
        attribute: dict(Counter(getattr(image, attribute) for image in images).most_common())
        for attribute in IMAGE_ATTRIBUTES
    }


def select_fixture_image_ids(images: Sequence[BDDImage], image_count: int, seed: int) -> list[str]:
    """Deterministic small sample: one image per class (rarest first), then round-robin
    over (time of day, weather) strata."""
    pool = sorted(images, key=lambda image: image.image_id)
    random_generator = random.Random(seed)
    chosen: list[str] = []

    box_counts = count_boxes_per_class(pool)
    for class_name in sorted(BDD_CLASSES, key=lambda name: (box_counts[name], name)):
        if len(chosen) >= image_count:
            break
        if any(class_name in image.categories for image in pool if image.image_id in chosen):
            continue
        candidates = [
            image.image_id
            for image in pool
            if class_name in image.categories and image.image_id not in chosen
        ]
        if candidates:
            chosen.append(random_generator.choice(candidates))

    strata: dict[tuple[str, str], list[str]] = defaultdict(list)
    for image in pool:
        if image.image_id not in chosen:
            strata[(image.time_of_day, image.weather)].append(image.image_id)
    stratum_keys = sorted(strata)
    while len(chosen) < image_count and any(strata[key] for key in stratum_keys):
        for key in stratum_keys:
            if len(chosen) >= image_count:
                break
            if strata[key]:
                chosen.append(strata[key].pop(random_generator.randrange(len(strata[key]))))
    return sorted(chosen)


def write_test_fixtures(
    labels_path: Path,
    images_directory: Path,
    output_directory: Path,
    image_count: int = 20,
    seed: int = 0,
) -> list[str]:
    """Copy the selected images + their box labels (raw 2018 format) into output_directory."""
    frames = _read_label_frames(labels_path)
    selected_ids = set(select_fixture_image_ids(parse_label_frames(frames), image_count, seed))
    selected_frames = []
    for frame in frames:
        if Path(frame["name"]).stem in selected_ids:
            box_labels = [label for label in frame.get("labels") or [] if "box2d" in label]
            selected_frames.append(dict(frame, labels=box_labels))
    selected_frames.sort(key=lambda frame: frame["name"])

    image_output_directory = Path(output_directory) / "images"
    image_output_directory.mkdir(parents=True, exist_ok=True)
    for frame in selected_frames:
        shutil.copy2(Path(images_directory) / frame["name"], image_output_directory / frame["name"])
    with (Path(output_directory) / "labels.json").open("w", encoding="utf-8") as file:
        json.dump(selected_frames, file, indent=1)
    return sorted(selected_ids)
