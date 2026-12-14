"""Zip handed out by the public demo to open one image in the visitor's own CVAT."""

import io
import json
import zipfile

import pytest

from alce.annotation.formats import read_cvat_image_annotations
from alce.annotation.local_cvat_import import read_package
from alce.annotation.local_cvat_package import build_local_cvat_package, cvat_annotations_xml
from alce.data.schema import BDD_CLASSES

PRELABELS = [
    {"class_name": "car", "confidence": 0.9, "box_xyxy": [10.0, 20.0, 110.0, 80.0]},
    {"class_name": "pedestrian", "confidence": 0.4, "box_xyxy": [-5.0, 30.0, 20.0, 400.0]},
    {"class_name": "car", "confidence": 0.3, "box_xyxy": [50.0, 50.0, 50.0, 90.0]},  # empty
    {"class_name": "unicorn", "confidence": 0.8, "box_xyxy": [1.0, 1.0, 5.0, 5.0]},
]
ANSWER = {
    "route": "CORRECTION",
    "p_bad": 0.87,
    "p_critical_miss": 0.098,
    "effort_index": 0.31,
    "prelabels": PRELABELS,
    "ground_truth": "must not leak",
}


def test_annotations_xml_round_trips_clipped_valid_boxes():
    xml = cvat_annotations_xml("photo.jpg", 200, 300, PRELABELS)
    boxes = read_cvat_image_annotations(xml)
    assert boxes["class_name"].tolist() == ["car", "pedestrian"]
    assert boxes.iloc[1][["x1", "y1", "x2", "y2"]].tolist() == [0.0, 30.0, 20.0, 300.0]
    assert set(boxes["file_name"]) == {"photo.jpg"}
    assert all(f"<name>{name}</name>" in xml for name in BDD_CLASSES)


def test_package_holds_image_guide_script_and_result_without_extra_fields(tmp_path):
    archive = build_local_cvat_package(b"jpeg-bytes", "photo.jpg", 200, 300, ANSWER)
    with zipfile.ZipFile(io.BytesIO(archive)) as opened:
        assert sorted(opened.namelist()) == sorted(
            [
                "photo.jpg",
                "annotations.xml",
                "labels.json",
                "cvat_import.py",
                "alce_result.json",
                "HUONG_DAN.md",
            ]
        )
        assert opened.read("photo.jpg") == b"jpeg-bytes"
        result = json.loads(opened.read("alce_result.json"))
        assert result["route"] == "CORRECTION" and result["prelabel_count"] == 4
        assert "ground_truth" not in result and "prelabels" not in result
        assert "CORRECTION" in opened.read("HUONG_DAN.md").decode("utf-8")
        labels = json.loads(opened.read("labels.json"))
        assert [label["name"] for label in labels] == list(BDD_CLASSES)
        opened.extractall(tmp_path)
    labels, image_path, boxes = read_package(tmp_path)
    assert image_path == tmp_path / "photo.jpg" and labels == list(BDD_CLASSES)
    assert [label for label, _ in boxes] == ["car", "pedestrian"]


@pytest.mark.parametrize("name", ["../photo.jpg", "a/b.jpg", ".hidden.jpg"])
def test_package_rejects_paths_as_image_name(name):
    with pytest.raises(ValueError):
        build_local_cvat_package(b"x", name, 10, 10, ANSWER)


def test_import_script_reports_missing_image(tmp_path):
    (tmp_path / "annotations.xml").write_text(cvat_annotations_xml("gone.jpg", 10, 10, []))
    with pytest.raises(FileNotFoundError):
        read_package(tmp_path)
