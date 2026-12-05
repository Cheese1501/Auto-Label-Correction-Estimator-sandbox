"""Tests for the BDD100K label reader (P0-T2)."""

import json
from pathlib import Path

import pytest

from alce.configuration import resolve_path
from alce.data.bdd_labels import (
    BDD2018_CATEGORY_RENAMES,
    count_boxes_per_class,
    load_bdd_labels,
    select_fixture_image_ids,
)
from alce.data.class_mapping import BDD_CLASSES

FIXTURE_DIRECTORY = Path(__file__).parent / "fixtures" / "bdd"

# Per-class box2d counts of bdd100k_labels_images_val.json (2018 release), after rename.
# car and pedestrian cross-checked against an independent table (SalienDet, arXiv 2305.06940).
REFERENCE_VALIDATION_COUNTS_2018 = {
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


def write_labels_file(temporary_directory, frames):
    path = temporary_directory / "labels.json"
    path.write_text(json.dumps(frames), encoding="utf-8")
    return path


def make_frame(name, labels, **attribute_overrides):
    attributes = {
        "weather": "clear",
        "scene": "city street",
        "timeofday": "daytime",
    } | attribute_overrides
    return {"name": name, "attributes": attributes, "timestamp": 10000, "labels": labels}


def make_box_label(category, x1=0, y1=0, x2=10, y2=20, occluded=False, truncated=False):
    return {
        "category": category,
        "id": 0,
        "attributes": {"occluded": occluded, "truncated": truncated, "trafficLightColor": "none"},
        "box2d": {"x1": x1, "y1": y1, "x2": x2, "y2": y2},
    }


# --- parsing -------------------------------------------------------------------------------------


def test_parses_image_and_boxes(tmp_path):
    frame = make_frame("abc-123.jpg", [make_box_label("car", 1, 2, 30, 40, occluded=True)])
    [image] = load_bdd_labels(write_labels_file(tmp_path, [frame]))
    assert image.image_id == "abc-123"
    assert image.file_name == "abc-123.jpg"
    assert (image.time_of_day, image.weather, image.scene) == ("daytime", "clear", "city street")
    assert (image.width, image.height) == (1280, 720)
    [box] = image.boxes
    assert (box.x1, box.y1, box.x2, box.y2) == (1, 2, 30, 40)
    assert box.category == "car" and box.occluded and not box.truncated


def test_2018_names_renamed_to_plan_names(tmp_path):
    labels = [make_box_label("person"), make_box_label("bike"), make_box_label("motor")]
    [image] = load_bdd_labels(write_labels_file(tmp_path, [make_frame("a.jpg", labels)]))
    assert [box.category for box in image.boxes] == ["pedestrian", "bicycle", "motorcycle"]
    assert set(BDD2018_CATEGORY_RENAMES.values()) <= set(BDD_CLASSES)


def test_non_box_labels_skipped(tmp_path):
    lane = {"category": "lane", "id": 5, "poly2d": [{"vertices": [[0, 0], [1, 1]]}]}
    area = {"category": "drivable area", "id": 6, "poly2d": [{"vertices": [[0, 0], [1, 1]]}]}
    frame = make_frame("a.jpg", [lane, make_box_label("car"), area])
    [image] = load_bdd_labels(write_labels_file(tmp_path, [frame]))
    assert [box.category for box in image.boxes] == ["car"]


def test_frame_without_labels_has_no_boxes(tmp_path):
    frame = make_frame("a.jpg", [])
    del frame["labels"]
    [image] = load_bdd_labels(write_labels_file(tmp_path, [frame]))
    assert image.boxes == ()


def test_unknown_box_category_raises(tmp_path):
    path = write_labels_file(tmp_path, [make_frame("a.jpg", [make_box_label("unicorn")])])
    with pytest.raises(ValueError, match="unicorn"):
        load_bdd_labels(path)


def test_duplicate_image_raises(tmp_path):
    path = write_labels_file(tmp_path, [make_frame("a.jpg", []), make_frame("a.jpg", [])])
    with pytest.raises(ValueError, match="duplicate"):
        load_bdd_labels(path)


def test_box_counts_cover_all_classes(tmp_path):
    frames = [
        make_frame("a.jpg", [make_box_label("car"), make_box_label("car")]),
        make_frame("b.jpg", [make_box_label("bus")]),
    ]
    counts = count_boxes_per_class(load_bdd_labels(write_labels_file(tmp_path, frames)))
    assert list(counts) == BDD_CLASSES
    assert counts["car"] == 2 and counts["bus"] == 1 and counts["rider"] == 0


# --- fixture selection ---------------------------------------------------------------------------


def make_image_pool(temporary_directory):
    frames = []
    for index in range(60):
        time_of_day = ["daytime", "night", "dawn/dusk"][index % 3]
        weather = ["clear", "rainy", "snowy", "overcast"][index % 4]
        categories = ["car"]
        categories += ["train"] if index == 41 else []
        categories += ["rider"] if index == 17 else []
        frames.append(
            make_frame(
                f"img{index:03d}.jpg",
                [make_box_label(category) for category in categories],
                timeofday=time_of_day,
                weather=weather,
            )
        )
    return load_bdd_labels(write_labels_file(temporary_directory, frames))


def test_fixture_selection_is_deterministic_and_covers_rare_classes(tmp_path):
    images = make_image_pool(tmp_path)
    selected = select_fixture_image_ids(images, image_count=20, seed=0)
    assert selected == select_fixture_image_ids(list(reversed(images)), image_count=20, seed=0)
    assert len(selected) == len(set(selected)) == 20
    assert {"img041", "img017"} <= set(selected)  # only images with train / rider
    images_by_id = {image.image_id: image for image in images}
    selected_times = {images_by_id[image_id].time_of_day for image_id in selected}
    assert selected_times == {"daytime", "night", "dawn/dusk"}


def test_fixture_selection_seed_changes_choice(tmp_path):
    images = make_image_pool(tmp_path)
    assert select_fixture_image_ids(images, 20, seed=0) != select_fixture_image_ids(
        images, 20, seed=1
    )


# --- committed fixtures --------------------------------------------------------------------------


def test_committed_fixtures():
    images = load_bdd_labels(FIXTURE_DIRECTORY / "labels.json")
    assert len(images) == 20
    for image in images:
        assert (FIXTURE_DIRECTORY / "images" / image.file_name).is_file()
    counts = count_boxes_per_class(images)
    assert all(counts[class_name] > 0 for class_name in BDD_CLASSES), counts


# --- full validation set (needs data/, skipped in CI) --------------------------------------------


def _full_validation_images():
    labels_path = resolve_path("bdd_labels")
    if not labels_path.is_file():
        pytest.skip(f"BDD labels not found at {labels_path}")
    return load_bdd_labels(labels_path)


@pytest.mark.slow
def test_full_validation_set_matches_reference():
    images = _full_validation_images()
    assert len(images) == 10000
    assert count_boxes_per_class(images) == REFERENCE_VALIDATION_COUNTS_2018
    images_directory = resolve_path("bdd_images")
    assert sum(1 for _ in images_directory.glob("*.jpg")) == 10000
    assert all((images_directory / image.file_name).is_file() for image in images)


@pytest.mark.slow
def test_committed_fixtures_are_reproducible_from_full_set():
    selected = select_fixture_image_ids(_full_validation_images(), image_count=20, seed=0)
    committed = sorted(path.stem for path in (FIXTURE_DIRECTORY / "images").glob("*.jpg"))
    assert selected == committed
