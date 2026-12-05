"""Read BDD100K detection labels (2018 release, Scalabel-style JSON list of frames).

Only labels carrying `box2d` are kept (lane / drivable-area polygons are dropped).
2018 category names are renamed to the plan's names (BDD2018_RENAME) so every later
stage sees exactly BDD_CLASSES (I6).
"""

from __future__ import annotations

import json
import random
import shutil
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

from alce.data.classmap import BDD_CLASSES

BDD2018_RENAME = {"person": "pedestrian", "bike": "bicycle", "motor": "motorcycle"}
BDD_IMAGE_SIZE = (1280, 720)  # every BDD100K image (width, height)


@dataclass(frozen=True)
class GTBox:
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
    timeofday: str
    weather: str
    scene: str
    boxes: tuple[GTBox, ...]
    width: int = BDD_IMAGE_SIZE[0]
    height: int = BDD_IMAGE_SIZE[1]

    @property
    def categories(self) -> set[str]:
        return {b.category for b in self.boxes}


def _parse_box(label: dict, image_name: str) -> GTBox:
    cat = BDD2018_RENAME.get(label["category"], label["category"])
    if cat not in BDD_CLASSES:
        raise ValueError(f"{image_name}: unknown box category '{label['category']}'")
    b = label["box2d"]
    attrs = label.get("attributes") or {}
    return GTBox(
        x1=float(b["x1"]),
        y1=float(b["y1"]),
        x2=float(b["x2"]),
        y2=float(b["y2"]),
        category=cat,
        occluded=bool(attrs.get("occluded", False)),
        truncated=bool(attrs.get("truncated", False)),
        label_id=int(label.get("id", -1)),
    )


def parse_frames(frames: Iterable[dict]) -> list[BDDImage]:
    images, seen = [], set()
    for fr in frames:
        name = fr["name"]
        if name in seen:
            raise ValueError(f"duplicate image '{name}' in labels")
        seen.add(name)
        attrs = fr.get("attributes") or {}
        boxes = tuple(_parse_box(lab, name) for lab in fr.get("labels") or [] if "box2d" in lab)
        images.append(
            BDDImage(
                image_id=Path(name).stem,
                file_name=name,
                timeofday=attrs.get("timeofday", "undefined"),
                weather=attrs.get("weather", "undefined"),
                scene=attrs.get("scene", "undefined"),
                boxes=boxes,
            )
        )
    return images


def _read_frames(path: Path) -> list[dict]:
    with Path(path).open(encoding="utf-8") as f:
        return json.load(f)


def load_bdd_labels(path: Path) -> list[BDDImage]:
    return parse_frames(_read_frames(path))


def class_counts(images: Iterable[BDDImage]) -> dict[str, int]:
    c = Counter(b.category for img in images for b in img.boxes)
    return {cls: c.get(cls, 0) for cls in BDD_CLASSES}


def attribute_counts(images: Sequence[BDDImage]) -> dict[str, dict[str, int]]:
    return {
        attr: dict(Counter(getattr(img, attr) for img in images).most_common())
        for attr in ("timeofday", "weather", "scene")
    }


def select_fixture_ids(images: Sequence[BDDImage], n: int, seed: int) -> list[str]:
    """Deterministic small sample: one image per class (rarest first), then round-robin
    over (timeofday, weather) strata."""
    pool = sorted(images, key=lambda im: im.image_id)
    rng = random.Random(seed)
    chosen: list[str] = []

    counts = class_counts(pool)
    for cls in sorted(BDD_CLASSES, key=lambda c: (counts[c], c)):
        if len(chosen) >= n:
            break
        if any(cls in im.categories for im in pool if im.image_id in chosen):
            continue
        cands = [im.image_id for im in pool if cls in im.categories and im.image_id not in chosen]
        if cands:
            chosen.append(rng.choice(cands))

    strata: dict[tuple[str, str], list[str]] = defaultdict(list)
    for im in pool:
        if im.image_id not in chosen:
            strata[(im.timeofday, im.weather)].append(im.image_id)
    keys = sorted(strata)
    while len(chosen) < n and any(strata[k] for k in keys):
        for k in keys:
            if len(chosen) >= n:
                break
            if strata[k]:
                chosen.append(strata[k].pop(rng.randrange(len(strata[k]))))
    return sorted(chosen)


def write_fixtures(
    labels_path: Path, images_dir: Path, out_dir: Path, n: int = 20, seed: int = 0
) -> list[str]:
    """Copy n selected images + their box labels (raw 2018 format) into out_dir."""
    frames = _read_frames(labels_path)
    ids = set(select_fixture_ids(parse_frames(frames), n, seed))
    subset = []
    for fr in frames:
        if Path(fr["name"]).stem in ids:
            fr = dict(fr, labels=[lab for lab in fr.get("labels") or [] if "box2d" in lab])
            subset.append(fr)
    subset.sort(key=lambda fr: fr["name"])

    img_out = Path(out_dir) / "images"
    img_out.mkdir(parents=True, exist_ok=True)
    for fr in subset:
        shutil.copy2(Path(images_dir) / fr["name"], img_out / fr["name"])
    with (Path(out_dir) / "labels.json").open("w", encoding="utf-8") as f:
        json.dump(subset, f, indent=1)
    return sorted(ids)
