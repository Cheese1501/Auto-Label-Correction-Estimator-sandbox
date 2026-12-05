"""P3-T2: member packages and CVAT task plans (no CVAT server needed)."""

import json
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pytest

from alce.data.schemas import YOLO_PREDICTIONS_SCHEMA
from alce.pilot.cvat_setup import plan_tasks, task_name
from alce.pilot.package import (
    build_annotator_package,
    image_id_from_packaged_file_name,
    packaged_file_name,
    read_package_information,
)

FIXTURE_IMAGES = Path(__file__).parent / "fixtures" / "bdd" / "images"
IMAGE_IDS = sorted(path.stem for path in FIXTURE_IMAGES.glob("*.jpg"))


def _manifest() -> pd.DataFrame:
    rows = []
    for order, image_id in enumerate(IMAGE_IDS[:3], start=1):
        rows.append((image_id, "correct", "hieu", order, False, False, "warmup"))
    for order, image_id in enumerate(reversed(IMAGE_IDS[3:15]), start=1):
        rows.append((image_id, "correct", "hieu", order, False, False, "pilot_train"))
    for order, image_id in enumerate(IMAGE_IDS[15:20], start=1):
        rows.append((image_id, "manual", "hieu", order, False, False, "pilot_test"))
    rows.append((IMAGE_IDS[19], "manual", "huy", 1, False, False, "pilot_test"))
    return pd.DataFrame(
        rows,
        columns=[
            "image_id",
            "branch",
            "annotator",
            "order",
            "is_double",
            "is_both_branch",
            "split",
        ],
    )


def _predictions() -> pa.Table:
    rows = [
        (IMAGE_IDS[3], 0, "o2o", 0.5, 0.5, 0.1, 0.2, 0.9, 2, "car", True),
        (IMAGE_IDS[3], 1, "o2m", 0.5, 0.5, 0.1, 0.2, 0.8, 2, "car", False),
        (IMAGE_IDS[16], 0, "o2o", 0.2, 0.2, 0.1, 0.1, 0.9, 0, "pedestrian", True),  # manual
    ]
    names = [
        "image_id",
        "box_id",
        "head",
        "cx",
        "cy",
        "w",
        "h",
        "conf",
        "coco_cls",
        "bdd_cls",
        "is_prelabel",
    ]
    frame = pd.DataFrame(rows, columns=names)
    frame["top2_margin"] = 0.5
    frame["cls_entropy"] = 0.1
    return pa.Table.from_pandas(frame[YOLO_PREDICTIONS_SCHEMA.names], preserve_index=False).cast(
        YOLO_PREDICTIONS_SCHEMA
    )


@pytest.fixture()
def package(tmp_path) -> Path:
    return build_annotator_package(
        _manifest(), "hieu", FIXTURE_IMAGES, _predictions(), tmp_path, 5, "2.74.1"
    )


def test_file_names_keep_order_and_image_id():
    name = packaged_file_name(7, "b27d5dcb-9230790c")
    assert name == "0007_b27d5dcb-9230790c.jpg"
    assert image_id_from_packaged_file_name(name) == "b27d5dcb-9230790c"


def test_package_layout(package):
    information = read_package_information(package)
    assert information.annotator == "hieu"
    assert information.image_counts == {"warmup": 3, "correct": 12, "manual": 5}
    correct_files = sorted(path.name for path in (package / "correct").glob("*.jpg"))
    assert correct_files[0] == packaged_file_name(1, IMAGE_IDS[14])  # manifest order kept
    assert len(list((package / "manual").glob("*.jpg"))) == 5
    assert len(pd.read_csv(package / "manifest.csv")) == 20  # only this annotator


def test_prelabels_only_for_correct_and_warmup(package):
    prelabels = json.loads((package / "prelabels.json").read_text(encoding="utf-8"))
    assert prelabels[IMAGE_IDS[3]] == [[0.5, 0.5, 0.1, 0.2, "car"]]  # o2o pre-label only
    assert IMAGE_IDS[16] not in prelabels  # manual images start empty
    assert set(prelabels) == set(IMAGE_IDS[:15])


def test_existing_package_is_not_overwritten(package):
    with pytest.raises(FileExistsError):
        build_annotator_package(
            _manifest(), "hieu", FIXTURE_IMAGES, _predictions(), package.parent, 5, "2.74.1"
        )


def test_task_plans(package):
    plans = {plan.kind: plan for plan in plan_tasks(package)}
    assert plans["warmup"].name == "alce-pilot-hieu-warmup"
    assert plans["correct"].job_count == 3  # 12 images, 5 per job
    assert plans["manual"].with_prelabels is False
    assert plans["correct"].with_prelabels is True
    test_plans = plan_tasks(package, limit=2)
    assert all(plan.name.endswith("-test") and len(plan.image_paths) == 2 for plan in test_plans)
    assert task_name("hieu", "manual", test=True) == "alce-pilot-hieu-manual-test"
