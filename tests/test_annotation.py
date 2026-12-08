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


CVAT_XML = """<?xml version="1.0" encoding="utf-8"?>
<annotations>
  <version>1.1</version>
  <image id="0" name="b1.jpg" width="1280" height="720">
    <box label="car" source="manual" occluded="0" xtl="10.00" ytl="20.00" xbr="110.00"
         ybr="80.00" z_order="0"/>
    <box label="pedestrian" source="manual" occluded="0" xtl="300.00" ytl="200.00"
         xbr="330.00" ybr="290.00" z_order="0"/>
  </image>
  <image id="1" name="b2.jpg" width="1280" height="720"/>
</annotations>"""


def test_read_cvat_export_from_xml_and_zip(tmp_path):
    import zipfile

    from alce.annotation.formats import read_cvat_export, read_cvat_image_annotations

    boxes = read_cvat_image_annotations(CVAT_XML)
    assert list(boxes["class_name"]) == ["car", "pedestrian"]
    assert boxes.iloc[0][["x1", "y1", "x2", "y2"]].tolist() == [10.0, 20.0, 110.0, 80.0]
    archive = tmp_path / "export.zip"
    with zipfile.ZipFile(archive, "w") as file:
        file.writestr("annotations.xml", CVAT_XML)
    pd.testing.assert_frame_equal(read_cvat_export(archive), boxes)


def test_round_trip_comparison_passes_and_catches_changes():
    from alce.annotation.formats import compare_round_trip, read_cvat_image_annotations

    exported = read_cvat_image_annotations(CVAT_XML)
    sent = exported.iloc[::-1].copy()  # order does not matter
    sent.loc[sent.index[0], "x1"] += 0.004  # CVAT rounds to 2 decimals
    report = compare_round_trip(sent, exported)
    assert report["passed"] and report["boxes_sent"] == 2

    duplicated = pd.concat([sent, sent.iloc[:1]])
    assert compare_round_trip(duplicated, exported)["images_with_count_mismatch"] == ["b1.jpg"]
    relabelled = sent.assign(class_name=["car", "car"])
    assert not compare_round_trip(relabelled, exported)["passed"]
    moved = sent.assign(x2=sent["x2"] + 5)
    assert compare_round_trip(moved, exported)["largest_coordinate_difference"] == 5.0


def test_task_names_of_batch_only_lists_that_batch():
    from types import SimpleNamespace

    from alce.annotation.cvat_adapter import CvatAdapter, CvatSettings

    names = ["alce-demo-accept-v1", "alce-demo-manual-v1", "alce-demo2-manual-v1", "other"]
    client = SimpleNamespace(
        tasks=SimpleNamespace(list=lambda: [SimpleNamespace(name=name) for name in names])
    )
    settings = CvatSettings("http://x", "alce-inference", "alce-sandbox-SIMULATED", 50, 95, 0, 0)
    adapter = CvatAdapter(client, settings)
    assert adapter.task_names_of_batch("demo") == ["alce-demo-accept-v1", "alce-demo-manual-v1"]


def test_cvat_retry_uploads_to_the_task_left_by_an_interrupted_upload(monkeypatch):
    from types import SimpleNamespace

    from alce.annotation.cvat_adapter import CvatAdapter, CvatSettings

    pytest.importorskip("cvat_sdk")
    plan = plan_routed_tasks(DECISIONS.iloc[[1]], MANIFEST, "retry", "v1")[0]
    task = SimpleNamespace(
        id=7,
        name=plan.name,
        data=None,
        get_meta=lambda: SimpleNamespace(frames=[SimpleNamespace(name="b.jpg")]),
        get_jobs=lambda: [SimpleNamespace(id=70, start_frame=0, stop_frame=0)],
    )
    tasks = []
    attempted_uploads = []

    def create_task(spec):
        tasks.append(task)
        return task

    def upload_data(resources, **kwargs):
        attempted_uploads.append(resources)
        if len(attempted_uploads) == 1:
            raise TimeoutError("Upload interrupted")
        task.data = 12

    task.upload_data = upload_data
    client = SimpleNamespace(tasks=SimpleNamespace(list=lambda: tasks, create=create_task))
    settings = CvatSettings("http://x", "alce-inference", "alce-sandbox-SIMULATED", 50, 95, 0, 0)
    adapter = CvatAdapter(client, settings)
    monkeypatch.setattr(adapter, "ensure_project", lambda: SimpleNamespace(id=1))

    with pytest.raises(TimeoutError):
        adapter.create_routed_tasks([plan], pd.DataFrame(), {})
    mappings = adapter.create_routed_tasks([plan], pd.DataFrame(), {})
    assert adapter.create_routed_tasks([plan], pd.DataFrame(), {}) == mappings
    assert len(tasks) == 1 and attempted_uploads == [["/i/b.jpg"], ["/i/b.jpg"]]
    assert mappings[0].task_id == 7 and mappings[0].job_id == 70
