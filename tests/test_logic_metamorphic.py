import json
from dataclasses import replace
from io import BytesIO

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from alce.data.schema import BDD_CLASSES, CLASS_ID_BY_NAME
from alce.detectors.train import yolo_label_lines
from alce.evaluation.binary_v3 import routing_metrics
from alce.evaluation.logic_reference import reference_evaluation
from alce.judges.cache import JudgmentCache, read_records, usage_summary
from alce.judges.jev_adapter import JevClient, JevSettings
from alce.matching.hungarian import assign_with_dummies
from alce.matching.taxonomy import MatchingParameters
from alce.routing.binary import AI_ASSISTED, MANUAL, BinaryRoutingPolicy, cost_route
from alce.service.api import create_app
from alce.service.inference import InferenceEngine, ServingSettings
from alce.simulator.cost import CostProfile, correction_cost
from alce.simulator.targets import build_image_targets

PROFILE = CostProfile("hand_calculated", 5, 2, 10, 1.5, 4, 2.5)
MATCHING = MatchingParameters.from_configuration()
OPS = ("n_add", "n_delete", "n_resize", "n_relabel")


def line(n):
    return np.array([[i * 100, 10, i * 100 + 40, 50] for i in range(n)], dtype=float).reshape(-1, 4)


def target(pred, gt, pred_class=None, gt_class=None):
    return build_image_targets(
        pred,
        [2] * len(pred) if pred_class is None else pred_class,
        gt,
        [2] * len(gt) if gt_class is None else gt_class,
        MATCHING,
        PROFILE,
    )


def test_hand_calculated_synthetic_pipeline():
    gt = line(10)
    partial = np.vstack([gt[:7], [[800, 150, 840, 190], [900, 150, 940, 190]]])
    partial[:2] += [10, 0, 10, 0]
    inputs = [
        (line(10), gt, [2] * 10, (0, 0, 0, 0), (25.0, 105.0, 80.0), AI_ASSISTED),
        (
            line(20) + [0, 200, 0, 200],
            gt[:5],
            [2] * 20,
            (5, 20, 0, 0),
            (125.0, 55.0, -70.0),
            MANUAL,
        ),
        (partial, gt, [2, 2, 1] + [2] * 6, (3, 2, 2, 1), (66.5, 105.0, 38.5), AI_ASSISTED),
        (line(0), gt[:5], [], (5, 0, 0, 0), (55.0, 55.0, 0.0), MANUAL),
    ]
    truth, decision = {}, {}
    for i, (pred, gt, classes, operations, costs, expected) in enumerate(inputs):
        row = target(pred, gt, classes)
        assert tuple(row[op] for op in OPS) == operations
        assert (row["proxy_corr"], row["proxy_manual"], row["proxy_delta"]) == costs
        route = cost_route(row["proxy_corr"], row["proxy_manual"]).item()
        assert route == expected
        assert 0 <= row["quality"] <= 1
        truth[i], decision[i] = costs[:2], route
    optimized = reference_evaluation(truth, decision)
    production = routing_metrics(
        list(decision.values()), [25.0, 125.0, 66.5, 55.0], [105.0, 55.0, 105.0, 55.0]
    )
    assert optimized["total_cost"] == production["total_cost"] == 201.5
    assert optimized["total_regret"] == production["total_regret"] == 0
    assert optimized["confusion"] == production["confusion"] == [[2, 0], [0, 2]]


@pytest.mark.parametrize(
    "operation,change", [("n_add", 10), ("n_delete", 1.5), ("n_resize", 4), ("n_relabel", 2.5)]
)
def test_marginal_cost(operation, change):
    counts = dict.fromkeys(OPS, 0)
    base = correction_cost(PROFILE, 5, *counts.values())
    assert base == 15
    counts[operation] = 1
    assert correction_cost(PROFILE, 5, *counts.values()) - base == change
    assert correction_cost(replace(PROFILE, verify=3), 5, *counts.values()) >= base + change


def test_matching_metamorphisms_and_error_injection():
    gt = line(5)
    changed = gt.copy()
    changed[2] += [10, 0, 10, 0]
    ids = np.array([2, 2, 3, 2, 2])
    baseline = target(changed, gt, ids)
    assert [(key, baseline[key]) for key in OPS] == [
        ("n_add", 0),
        ("n_delete", 0),
        ("n_resize", 1),
        ("n_relabel", 1),
    ]
    rng = np.random.default_rng(44)
    for _ in range(30):
        order, truth_order = rng.permutation(5), rng.permutation(5)
        transformed = target(changed[order] * 2.5, gt[truth_order] * 2.5, 9 - ids[order], [7] * 5)
        for key in (*OPS, "proxy_corr", "proxy_manual", "quality"):
            assert transformed[key] == pytest.approx(baseline[key])
    missing = target(gt[:4], gt)
    extra = target(np.vstack([gt, gt[0]]), gt)
    assert missing["n_add"] == extra["n_delete"] == 1
    assert missing["quality"] < 1 and extra["quality"] < 1
    for prediction, truth in ((gt, line(0)), (line(0), line(0))):
        row = target(prediction, truth)
        assert row["n_delete"] == len(prediction)
        assert np.isfinite(row["quality"])
    scale = np.random.default_rng(9).uniform(0.01, 200.0, 50)
    for factor in scale:
        assert cost_route(20 * factor, 100 * factor).item() == AI_ASSISTED
        assert cost_route(50 * factor, 50 * factor).item() == MANUAL


def test_ambiguous_matching_respects_global_assignment_and_gates():
    iou = np.array([[0.9, 0.7], [0.6, 0.1]])
    matches = assign_with_dummies(iou, [2, 2], [2, 2], 0.2, 0.1, 0.5)
    assert matches.pairs == ((0, 1), (1, 0))


def test_matching_class_vectors_are_positional_even_with_dataframe_index():
    from alce.matching.taxonomy import classify_operations

    gt = line(2)
    classes = pd.Series([2], index=[80])
    truth = pd.Series([2, 0], index=[11, 29])
    ops = classify_operations(gt[:1], classes, gt, truth, MATCHING)
    row = target(gt[:1], gt, classes, truth)
    assert ops.n_keep == row["n_keep"] == 1
    assert ops.n_add == row["n_add_critical"] == 1


def test_all_classes_and_yolo_normalization_round_trip():
    assert len(BDD_CLASSES) == 10 and len(CLASS_ID_BY_NAME) == 10
    boxes = pd.DataFrame(
        [[1.25, 2.5, 1918.75, 1077.5, index] for index in range(10)],
        columns=["x1", "y1", "x2", "y2", "class_id"],
    )
    labels = yolo_label_lines(boxes, 1920, 1080)
    for i, line_ in enumerate(labels):
        cls, cx, cy, width, height = map(float, line_.split())
        assert cls == CLASS_ID_BY_NAME[BDD_CLASSES[i]]
        unpacked = [
            (cx - width / 2) * 1920,
            (cy - height / 2) * 1080,
            (cx + width / 2) * 1920,
            (cy + height / 2) * 1080,
        ]
        np.testing.assert_allclose(unpacked, boxes.iloc[i, :4], atol=0.003)


def test_jev_transport_invalid_responses_and_cache_identity(tmp_path, monkeypatch):
    monkeypatch.setenv("TYPESAFE_API_KEY", "dummy")
    settings = replace(JevSettings.from_configuration(), send_image=False, maximum_retries=0)
    replies = iter(
        [
            b"{bad",
            b"[]",
            b"{}",
            b'{"answers":{"missing":{"noul":1.2}}}',
            json.dumps({"answers": {"missing": {"noul": 0.6}}}).encode(),
        ]
    )
    cache = JudgmentCache(tmp_path / "jev.jsonl")
    client = JevClient(settings, cache, transport=lambda *args: (200, {}, next(replies)))
    for status in (
        "error:invalid_json",
        "error:invalid_answers",
        "error:empty_answers",
        "error:invalid_answers",
        "ok",
    ):
        answer = client.evaluate("first", tmp_path / "unused", "hash", [], [], [])
        assert answer["status"] == status
        if status != "ok":
            assert all(value is None for value in answer["normalized_judgments"].values())
    alias = client.evaluate("second", tmp_path / "unused", "hash", [], [], [])
    assert alias["from_cache"] and alias["image_id"] == "second"
    assert usage_summary(read_records(cache.path))["call_count"] == 5


def test_synthetic_costs_survive_api_serialization():
    from alce.detectors.infer import prediction_rows

    rows = {
        "perfect": (10, (0, 0, 0, 0), 25.0, 105.0, AI_ASSISTED),
        "incorrect": (20, (5, 20, 0, 0), 125.0, 55.0, MANUAL),
        "partial": (9, (3, 2, 2, 1), 66.5, 105.0, AI_ASSISTED),
        "empty": (0, (5, 0, 0, 0), 55.0, 55.0, MANUAL),
    }

    def detector(_, ids):
        return [
            prediction_rows(
                image_id,
                line(rows[image_id][0]),
                [0.9] * rows[image_id][0],
                [2] * rows[image_id][0],
                0.25,
                "fake",
                2048,
                512,
            )
            for image_id in ids
        ]

    class FixtureEstimator:
        feature_groups = ()

        def predict(self, features, profile):
            image_id = features.image_id.iat[0]
            n_pred, operations, *_ = rows[image_id]
            add, delete, resize, relabel = operations
            n_gt = n_pred + add - delete
            assisted = correction_cost(profile, n_pred, *operations)
            manual = profile.scan + profile.add * n_gt
            return pd.DataFrame(
                [
                    {
                        "image_id": image_id,
                        "n_pred": n_pred,
                        "expected_add": add,
                        "expected_delete": delete,
                        "expected_resize": resize,
                        "expected_relabel": relabel,
                        "estimated_gt_count": n_gt,
                        "expected_operations": sum(operations),
                        "quality": 0.5,
                        "p_bad": 0.5,
                        "ood_score": 0.0,
                        "cost_correction": assisted,
                        "cost_manual": manual,
                        "delta": manual - assisted,
                        "delta_low": -5.0,
                        "delta_high": 5.0,
                    }
                ]
            )

    image = BytesIO()
    Image.new("RGB", (2048, 512)).save(image, format="PNG")
    engine = InferenceEngine(
        detector,
        FixtureEstimator(),
        BinaryRoutingPolicy(),
        "synthetic@v3",
        "fake",
        ServingSettings.from_configuration(),
        cost_profile_loader=lambda _: PROFILE,
        density_scale=17.0,
    )
    with TestClient(create_app(lambda: engine, binary=True)) as client:
        for image_id, (_, _, assisted, manual, route) in rows.items():
            response = client.post(
                "/predict",
                data={"image_id": image_id},
                files={"image": (image_id + ".png", image.getvalue(), "image/png")},
            )
            assert response.status_code == 200, response.text
            result = response.json()
            assert (
                result["assisted_cost_seconds"],
                result["manual_cost_seconds"],
                result["cost_difference_seconds"],
                result["route"],
            ) == (
                assisted,
                manual,
                manual - assisted,
                route,
            )
