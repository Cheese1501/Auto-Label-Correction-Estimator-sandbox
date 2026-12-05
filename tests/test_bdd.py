"""Tests for the BDD100K label reader (P0-T2)."""

import json
from pathlib import Path

import pytest

from alce.config import resolve_path
from alce.data.bdd import (
    BDD2018_RENAME,
    class_counts,
    load_bdd_labels,
    select_fixture_ids,
)
from alce.data.classmap import BDD_CLASSES

FIXTURES = Path(__file__).parent / "fixtures" / "bdd"

# Per-class box2d counts of bdd100k_labels_images_val.json (2018 release), after rename.
# car and pedestrian cross-checked against an independent table (SalienDet, arXiv 2305.06940).
REFERENCE_VAL_2018 = {
    "car": 102506,
    "traffic sign": 34908,
    "traffic light": 26885,
    "pedestrian": 13262,
    "truck": 4245,
    "bus": 1597,
    "bicycle": 1007,
    "rider": 649,
    "motorcycle": 452,
    "train": 15,
}


def write_json(tmp_path, frames):
    p = tmp_path / "labels.json"
    p.write_text(json.dumps(frames), encoding="utf-8")
    return p


def frame(name, labels, **attrs):
    attributes = {"weather": "clear", "scene": "city street", "timeofday": "daytime"} | attrs
    return {"name": name, "attributes": attributes, "timestamp": 10000, "labels": labels}


def box(cat, x1=0, y1=0, x2=10, y2=20, occluded=False, truncated=False, id_=0):
    return {
        "category": cat,
        "id": id_,
        "attributes": {"occluded": occluded, "truncated": truncated, "trafficLightColor": "none"},
        "box2d": {"x1": x1, "y1": y1, "x2": x2, "y2": y2},
    }


# --- parsing -------------------------------------------------------------------------------------


def test_parses_image_and_boxes(tmp_path):
    p = write_json(tmp_path, [frame("abc-123.jpg", [box("car", 1, 2, 30, 40, occluded=True)])])
    [img] = load_bdd_labels(p)
    assert img.image_id == "abc-123"
    assert img.file_name == "abc-123.jpg"
    assert (img.timeofday, img.weather, img.scene) == ("daytime", "clear", "city street")
    assert (img.width, img.height) == (1280, 720)
    [b] = img.boxes
    assert (b.x1, b.y1, b.x2, b.y2) == (1, 2, 30, 40)
    assert b.category == "car" and b.occluded and not b.truncated


def test_2018_names_renamed_to_plan_names(tmp_path):
    p = write_json(tmp_path, [frame("a.jpg", [box("person"), box("bike"), box("motor")])])
    [img] = load_bdd_labels(p)
    assert [b.category for b in img.boxes] == ["pedestrian", "bicycle", "motorcycle"]
    assert set(BDD2018_RENAME.values()) <= set(BDD_CLASSES)


def test_non_box_labels_skipped(tmp_path):
    lane = {"category": "lane", "id": 5, "poly2d": [{"vertices": [[0, 0], [1, 1]]}]}
    area = {"category": "drivable area", "id": 6, "poly2d": [{"vertices": [[0, 0], [1, 1]]}]}
    p = write_json(tmp_path, [frame("a.jpg", [lane, box("car"), area])])
    [img] = load_bdd_labels(p)
    assert [b.category for b in img.boxes] == ["car"]


def test_frame_without_labels_has_no_boxes(tmp_path):
    f = frame("a.jpg", [])
    del f["labels"]
    [img] = load_bdd_labels(write_json(tmp_path, [f]))
    assert img.boxes == ()


def test_unknown_box_category_raises(tmp_path):
    p = write_json(tmp_path, [frame("a.jpg", [box("unicorn")])])
    with pytest.raises(ValueError, match="unicorn"):
        load_bdd_labels(p)


def test_duplicate_image_raises(tmp_path):
    p = write_json(tmp_path, [frame("a.jpg", []), frame("a.jpg", [])])
    with pytest.raises(ValueError, match="duplicate"):
        load_bdd_labels(p)


def test_class_counts_cover_all_classes(tmp_path):
    p = write_json(
        tmp_path, [frame("a.jpg", [box("car"), box("car")]), frame("b.jpg", [box("bus")])]
    )
    counts = class_counts(load_bdd_labels(p))
    assert list(counts) == BDD_CLASSES
    assert counts["car"] == 2 and counts["bus"] == 1 and counts["rider"] == 0


# --- fixture selection ---------------------------------------------------------------------------


def make_pool(tmp_path):
    frames = []
    for i in range(60):
        tod = ["daytime", "night", "dawn/dusk"][i % 3]
        wea = ["clear", "rainy", "snowy", "overcast"][i % 4]
        cats = ["car"] + (["train"] if i == 41 else []) + (["rider"] if i == 17 else [])
        frames.append(frame(f"img{i:03d}.jpg", [box(c) for c in cats], timeofday=tod, weather=wea))
    return load_bdd_labels(write_json(tmp_path, frames))


def test_fixture_selection_is_deterministic_and_covers_rare_classes(tmp_path):
    images = make_pool(tmp_path)
    a = select_fixture_ids(images, n=20, seed=0)
    assert a == select_fixture_ids(list(reversed(images)), n=20, seed=0)
    assert len(a) == len(set(a)) == 20
    assert {"img041", "img017"} <= set(a)  # only images with train / rider
    by_id = {img.image_id: img for img in images}
    assert {by_id[i].timeofday for i in a} == {"daytime", "night", "dawn/dusk"}


def test_fixture_selection_seed_changes_choice(tmp_path):
    images = make_pool(tmp_path)
    assert select_fixture_ids(images, 20, seed=0) != select_fixture_ids(images, 20, seed=1)


# --- committed fixtures --------------------------------------------------------------------------


def test_committed_fixtures():
    images = load_bdd_labels(FIXTURES / "labels.json")
    assert len(images) == 20
    for img in images:
        assert (FIXTURES / "images" / img.file_name).is_file()
    counts = class_counts(images)
    assert all(counts[c] > 0 for c in BDD_CLASSES), counts


# --- full validation set (needs data/, skipped in CI) --------------------------------------------


@pytest.mark.slow
def test_full_val_matches_reference():
    labels = resolve_path("bdd_labels")
    if not labels.is_file():
        pytest.skip(f"BDD labels not found at {labels}")
    images = load_bdd_labels(labels)
    assert len(images) == 10000
    assert class_counts(images) == REFERENCE_VAL_2018
    img_dir = resolve_path("bdd_images")
    assert sum(1 for _ in img_dir.glob("*.jpg")) == 10000
    assert all((img_dir / img.file_name).is_file() for img in images)
