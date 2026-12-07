"""P2-T2: Set-of-Mark rendering and the reference answer from targets."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from alce.vlm.prompt import Mark
from alce.vlm.render_som import (
    CLASS_COLORS,
    RenderSettings,
    build_marks,
    choose_sample_image_ids,
    count_boxes_per_cell,
    grid_cell_of_point,
    place_tag,
    reference_answer_from_targets,
    render_teacher_images,
)

FIXTURE_IMAGES = Path(__file__).parent / "fixtures" / "bdd" / "images"


def test_build_marks_numbers_boxes_by_box_id():
    rows = pd.DataFrame(
        {
            "box_id": [5, 0, 2],
            "bdd_cls": ["car", "pedestrian", "bus"],
            "cx": [0.1, 0.2, 0.3],
            "cy": [0.5, 0.5, 0.5],
            "w": [0.1, 0.1, 0.1],
            "h": [0.1, 0.1, 0.1],
        }
    )
    marks = build_marks(rows)
    assert [(mark.mark, mark.box_id, mark.bdd_cls) for mark in marks] == [
        (1, 0, "pedestrian"),
        (2, 2, "bus"),
        (3, 5, "car"),
    ]


def test_grid_cells_are_row_major_and_include_far_edges():
    assert grid_cell_of_point(0.0, 0.0) == (0, 0)
    assert grid_cell_of_point(0.99, 0.5) == (1, 2)
    assert grid_cell_of_point(1.0, 1.0) == (2, 2)
    assert grid_cell_of_point(1 / 3, 0.2) == (0, 1)
    assert count_boxes_per_cell([(0.1, 0.9), (0.1, 0.95), (0.5, 0.5)]) == [
        [0, 0, 0],
        [0, 1, 0],
        [2, 0, 0],
    ]


def test_tags_on_the_same_box_do_not_overlap():
    box = (100.0, 100.0, 140.0, 180.0)
    placed: list = []
    for _ in range(3):
        placed.append(place_tag(box, (20.0, 16.0), (1280, 720), placed))
    for index, first in enumerate(placed):
        for second in placed[index + 1 :]:
            overlap_width = min(first[2], second[2]) - max(first[0], second[0])
            overlap_height = min(first[3], second[3]) - max(first[1], second[1])
            assert overlap_width <= 0 or overlap_height <= 0


def test_tag_stays_inside_the_image():
    for box in [(0.0, 0.0, 30.0, 30.0), (1250.0, 690.0, 1280.0, 720.0)]:
        left, top, right, bottom = place_tag(box, (20.0, 16.0), (1280, 720), [])
        assert left >= 0 and right <= 1280 and top >= 0 and bottom <= 720


@pytest.mark.skipif(not FIXTURE_IMAGES.is_dir(), reason="fixtures missing")
def test_render_keeps_size_and_draws_class_colors():
    image_path = sorted(FIXTURE_IMAGES.glob("*.jpg"))[0]
    marks = [Mark(mark=1, box_id=0, bdd_cls="car", cx=0.5, cy=0.5, w=0.2, h=0.2)]
    rendered = render_teacher_images(image_path, marks, RenderSettings())
    original = Image.open(image_path)
    assert rendered.clean.size == rendered.marked.size == original.size
    marked = np.asarray(rendered.marked)
    clean = np.asarray(rendered.clean)
    # left edge of the box (x = 0.4 * width) carries the car colour in the marked image only
    x, y = round(0.4 * original.width), round(0.55 * original.height)
    assert tuple(marked[y, x]) == CLASS_COLORS["car"]
    assert tuple(clean[y, x]) != CLASS_COLORS["car"]


@pytest.mark.skipif(not FIXTURE_IMAGES.is_dir(), reason="fixtures missing")
def test_render_resizes_to_long_side():
    image_path = sorted(FIXTURE_IMAGES.glob("*.jpg"))[0]
    rendered = render_teacher_images(image_path, [], RenderSettings(long_side_pixels=640))
    assert max(rendered.marked.size) == 640


def test_reference_answer_maps_matching_labels_and_fn_cells():
    marks = [
        Mark(mark=1, box_id=3, bdd_cls="car", cx=0.5, cy=0.5, w=0.1, h=0.1),
        Mark(mark=2, box_id=7, bdd_cls="pedestrian", cx=0.1, cy=0.5, w=0.1, h=0.1),
        Mark(mark=3, box_id=9, bdd_cls="car", cx=0.9, cy=0.5, w=0.1, h=0.1),
    ]
    box_labels = json.dumps({"3": ["loc", 0.6], "7": ["ignore", 0.8], "9": ["cls", 0.9]})
    fn_boxes = json.dumps([[0.9, 0.1, 0.05, 0.05, "traffic sign"]])
    reference = reference_answer_from_targets(marks, box_labels, fn_boxes)
    assert [box["verdict"] for box in reference["boxes"]] == [
        "loose_box",
        "correct",
        "wrong_class",
    ]
    assert reference["missed_per_cell"] == [[0, 0, 1], [0, 0, 0], [0, 0, 0]]
    assert reference["missed_classes"] == ["traffic sign"]


def test_sample_includes_busiest_and_empty_image_and_is_deterministic():
    image_ids = [f"image{index:02d}" for index in range(30)]
    counts = {image_id: 3 for image_id in image_ids[1:]}
    counts["image17"] = 40
    first = choose_sample_image_ids(image_ids, counts, 10, seed=0)
    assert first[:2] == ["image17", "image00"]
    assert len(set(first)) == 10
    assert first == choose_sample_image_ids(image_ids, counts, 10, seed=0)


def test_marks_round_trip_through_json(tmp_path):
    from alce.vlm.render_som import load_marks, save_marks

    marks = [Mark(mark=1, box_id=4, bdd_cls="traffic light", cx=0.1, cy=0.2, w=0.01, h=0.03)]
    save_marks(tmp_path / "marks.json", marks)
    assert load_marks(tmp_path / "marks.json") == marks
