"""Scene context targets of the Student from the BDD labels."""

from alce.data.bdd_labels import BDDImage, GroundTruthBox
from alce.data.scene_attributes import (
    SCENE_CATEGORY_VALUES,
    UNDEFINED_CLASS,
    scene_attribute_targets,
)


def make_image(time_of_day="night", weather="rainy", scene="highway", boxes=()):
    return BDDImage("image", "image.jpg", time_of_day, weather, scene, tuple(boxes))


def box(x1, y1, x2, y2, occluded):
    return GroundTruthBox(x1, y1, x2, y2, "car", occluded, False, 0)


def test_categories_follow_the_value_order():
    targets = scene_attribute_targets(make_image(), minimum_side_pixels=10)
    assert targets.category_classes == {
        "time_of_day": SCENE_CATEGORY_VALUES["time_of_day"].index("night"),
        "weather": SCENE_CATEGORY_VALUES["weather"].index("rainy"),
        "scene": SCENE_CATEGORY_VALUES["scene"].index("highway"),
    }


def test_undefined_values_have_no_target():
    image = make_image(time_of_day="undefined", weather="undefined", scene="undefined")
    targets = scene_attribute_targets(image, minimum_side_pixels=10)
    assert set(targets.category_classes.values()) == {UNDEFINED_CLASS}
    assert targets.occluded_fraction is None  # no object at all


def test_occluded_fraction_ignores_objects_below_the_size_limit():
    boxes = [
        box(0, 0, 100, 100, occluded=True),
        box(200, 0, 300, 100, occluded=False),
        box(400, 0, 405, 5, occluded=True),  # 5 px: ignored
    ]
    targets = scene_attribute_targets(make_image(boxes=boxes), minimum_side_pixels=10)
    assert targets.occluded_fraction == 0.5
