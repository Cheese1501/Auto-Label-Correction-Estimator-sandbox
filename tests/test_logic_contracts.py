import numpy as np
import pandas as pd
import pytest

from alce.annotation.formats import compare_round_trip, shapes_for_frames
from alce.data.schema import BDD_CLASSES
from alce.detectors.infer import prediction_rows
from alce.estimators.base import FeaturePreprocessor
from alce.estimators.uncertainty import fit_conformal_interval
from alce.evaluation.binary_v3 import routing_metrics
from alce.judges.questions import normalize_answers
from alce.routing.binary import AI_ASSISTED, MANUAL, BinaryRoutingPolicy
from alce.routing.decide import build_decisions, final_estimates
from alce.simulator.cost import CostProfile, correction_cost


def test_cqr_does_not_produce_reversed_intervals():
    fit = fit_conformal_interval([-100] * 30, [100] * 30, [0] * 30, 0.9)
    low, high = fit([-1.0, 3.0], [1.0, 2.0])
    assert (low <= high).all()


def test_unknown_cvat_class_never_aliases_last_category():
    boxes = pd.DataFrame(
        [["a", -1, 0, 0, 2, 2]],
        columns=[
            "image_id",
            "class_id",
            "x1",
            "y1",
            "x2",
            "y2",
        ],
    )
    with pytest.raises(ValueError, match="class"):
        shapes_for_frames(
            ["a"], boxes, {"a": (8, 6)}, dict(zip(BDD_CLASSES, range(10), strict=True))
        )


@pytest.mark.parametrize("bad", [1.2, -0.01, float("nan"), True, "0.9"])
def test_jev_rejects_invalid_probability(bad):
    with pytest.raises(ValueError):
        normalize_answers({"missing": {"noul": bad}})


def test_feature_contract_rejects_duplicate_missing_unknown_and_infinite_columns():
    processor = FeaturePreprocessor(("box_geometry",), 1, 42)
    frame = pd.DataFrame({"box_geometry__a": [1.0, 2.0], "box_geometry__b": [0.0, 1.0]})
    processor.fit(frame)
    np.testing.assert_array_equal(
        processor.transform(frame), processor.transform(frame.iloc[:, ::-1])
    )
    for invalid in (
        frame[["box_geometry__a"]],
        frame.assign(box_geometry__wrong=0.0),
        frame.assign(box_geometry__a=np.inf),
        frame.iloc[:, [0, 0, 1]],
    ):
        with pytest.raises(ValueError):
            processor.transform(invalid)


def test_evaluation_shape_and_undefined_metrics_are_explicit():
    with pytest.raises(ValueError):
        routing_metrics([AI_ASSISTED, MANUAL], [5.0], [10.0, 3.0])
    row = routing_metrics([AI_ASSISTED], [5.0], [10.0])
    assert row["precision"][MANUAL] is None
    assert row["recall"][MANUAL] is None
    assert row["macro_f1"] == 1
    zero = routing_metrics([MANUAL], [0.0], [0.0])
    assert zero["savings_vs_manual"] is None and zero["additional_savings"] is None


def test_reject_illegal_cost_inputs():
    with pytest.raises(ValueError):
        CostProfile("invalid", 5, -1, 10, 1.5, 4, 2.5)
    profile = CostProfile("test", 5, 2, 10, 1.5, 4, 2.5)
    with pytest.raises(ValueError):
        correction_cost(profile, 2, -1, 0, 0, 0)


def test_prediction_conversion_drops_invalid_boxes_after_clipping():
    rows = prediction_rows(
        "image", [[30, 0, 40, 2], [2, 1, 8, 6]], [0.8, 0.7], [2, 3], 0.25, "model", 20, 10
    )
    assert rows.class_id.tolist() == [3]
    assert rows.is_prelabel.tolist() == [True]
    with pytest.raises(ValueError, match="class"):
        prediction_rows("image", [[2, 1, 8, 6]], [0.7], [3.5], 0.25, "model", 20, 10)


def test_v3_preserves_cost_comparison_on_serialized_decisions():
    row = pd.DataFrame(
        {
            "image_id": ["a"],
            "n_pred": [1],
            "expected_add": [0.0],
            "expected_delete": [0.0],
            "expected_resize": [0.0],
            "expected_relabel": [0.0],
            "quality": [0.9],
            "p_bad": [0.1],
            "cost_correction": [100.000001],
            "cost_manual": [100.000002],
            "delta_low": [-1.0],
            "delta_high": [1.0],
            "ood_score": [0.0],
        }
    )
    result = build_decisions(row, BinaryRoutingPolicy(), "model@v3", "base_v1").iloc[0]
    assert result.cost_correction < result.cost_manual
    assert result.route == AI_ASSISTED


def test_cvat_round_trip_cannot_certify_a_nonfinite_box():
    original = pd.DataFrame(
        [["a.jpg", "car", 1.0, 1.0, 2.0, 2.0]],
        columns=[
            "file_name",
            "class_name",
            "x1",
            "y1",
            "x2",
            "y2",
        ],
    )
    result = compare_round_trip(original, original.assign(x2=np.nan))
    assert not result["passed"]
    assert result["images_with_invalid_coordinates"] == ["a.jpg"]


def test_successful_fusion_recomputes_gap_and_flips_route_only_for_success():
    base = pd.DataFrame(
        {
            "image_id": ["a", "b"],
            "cost_correction": [20.0, 20.0],
            "cost_manual": [100.0, 100.0],
            "delta": [80.0, 80.0],
        }
    )
    fused = base.assign(cost_correction=150.0)
    after = final_estimates(
        base, np.array([True, True]), pd.Series({"a": "ok", "b": "timeout"}), fused
    )
    assert after.delta.tolist() == [-50.0, 80.0]
    assert BinaryRoutingPolicy().decide(after).route.tolist() == [MANUAL, AI_ASSISTED]
