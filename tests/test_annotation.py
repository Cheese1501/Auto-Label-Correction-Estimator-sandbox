"""CVAT adapter helpers (no server needed)."""

import json

import pandas as pd
import pytest

from alce.annotation.formats import (
    map_frames_to_jobs,
    plan_routed_tasks,
    rectangle_points,
    shapes_for_frames,
    task_name,
    write_sidecar,
)
from alce.data.schema import BDD_CLASSES

MANIFEST = pd.DataFrame(
    {"image_id": ["a", "b", "c", "d"], "path": ["/i/a.jpg", "/i/b.jpg", "/i/c.jpg", "/i/d.jpg"]}
)
DECISIONS = pd.DataFrame(
    {
        "image_id": ["a", "b", "c", "d"],
        "route": ["ACCEPT", "MANUAL", "CORRECTION", "MANUAL"],
        "quality": [0.99, 0.2, 0.7, 0.1],
        "p_bad": [0.0, 1.0, 0.8, 1.0],
    }
)


def test_task_name_is_the_idempotency_key():
    assert task_name("batch1", "CORRECTION", "v1") == "alce-batch1-correction-v1"
    with pytest.raises(ValueError):
        task_name("batch1", "SKIP", "v1")


def test_routed_plans_and_manual_without_prelabels():
    plans = {plan.route: plan for plan in plan_routed_tasks(DECISIONS, MANIFEST, "b", "v1")}
    assert plans["MANUAL"].image_ids == ("b", "d") and not plans["MANUAL"].import_prelabels
    assert plans["ACCEPT"].import_prelabels and plans["CORRECTION"].import_prelabels


def test_empty_route_creates_no_task():
    only_manual = DECISIONS.assign(route="MANUAL")
    assert [plan.route for plan in plan_routed_tasks(only_manual, MANIFEST, "b", "v1")] == [
        "MANUAL"
    ]


def test_shapes_are_clipped_and_mapped_to_frames():
    label_ids = {name: 100 + index for index, name in enumerate(BDD_CLASSES)}
    prelabels = pd.DataFrame(
        {"image_id": ["c", "c"], "x1": [-5.0, 10.0], "y1": [0.0, 10.0], "x2": [50.0, 10.0],
         "y2": [800.0, 20.0], "class_id": [2, 9]}
    )  # fmt: skip
    shapes = shapes_for_frames(["c"], prelabels, {"c": (1280, 720)}, label_ids)
    assert len(shapes) == 1  # the zero-width box is skipped
    assert shapes[0]["points"] == [0.0, 0.0, 50.0, 720.0]
    assert shapes[0]["label_id"] == 102 and shapes[0]["frame"] == 0
    assert rectangle_points([1, 2, 3, 4], 10, 10) == [1.0, 2.0, 3.0, 4.0]


def test_frames_map_to_exactly_one_job(tmp_path):
    mappings = map_frames_to_jobs(
        7, "MANUAL", ["b.jpg", "d.jpg"], {"b.jpg": "b", "d.jpg": "d"}, [(70, 0, 0), (71, 1, 1)]
    )
    assert [(mapping.image_id, mapping.job_id) for mapping in mappings] == [("b", 70), ("d", 71)]
    assert mappings[0].business_status == "pending_manual"
    write_sidecar(tmp_path / "map.json", mappings, DECISIONS)
    saved = json.loads((tmp_path / "map.json").read_text(encoding="utf-8"))
    assert saved[0]["quality"] == 0.2
    with pytest.raises(ValueError):
        map_frames_to_jobs(7, "MANUAL", ["b.jpg"], {"b.jpg": "b"}, [(70, 0, 0), (71, 0, 1)])
