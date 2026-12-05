from alce.data.classmap import BDD_CLASSES, COCO_TO_BDD, coco_to_bdd


def test_mapping_targets_are_bdd_classes():
    assert set(COCO_TO_BDD.values()) <= set(BDD_CLASSES)


def test_mapping_matches_plan_section_8():
    assert COCO_TO_BDD == {
        "person": "pedestrian",
        "bicycle": "bicycle",
        "car": "car",
        "motorcycle": "motorcycle",
        "bus": "bus",
        "train": "train",
        "truck": "truck",
        "traffic light": "traffic light",
        "stop sign": "traffic sign",
    }


def test_unmappable_is_none():
    assert coco_to_bdd("dog") is None
    assert coco_to_bdd("person") == "pedestrian"


def test_rider_has_no_coco_source():
    assert "rider" not in COCO_TO_BDD.values()
