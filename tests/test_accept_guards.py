"""ACCEPT guards: tune-gate uses the calibrate rule, risk-coverage follows every ACCEPT rule,
and the demo page explains ACCEPT with the locked thresholds."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from alce.data.schema import ROUTE_ACCEPT, ROUTE_CORRECTION
from alce.evaluation.policy_replay import evaluate_routes, meets_quality_constraint
from alce.routing.policy import RoutingPolicy, accept_risk_check

DEMO_PAGE = Path(__file__).resolve().parents[1] / "dashboard" / "demo_page.py"


def _routes(accepted: int, total: int) -> np.ndarray:
    routes = np.full(total, ROUTE_CORRECTION, dtype=object)
    routes[:accepted] = ROUTE_ACCEPT
    return routes


def test_quality_constraint_needs_the_minimum_like_calibrate():
    targets = pd.DataFrame({"bad": np.zeros(100, dtype=bool)})
    routes = _routes(9, 100)  # 9 clean accepts: bound ~0.28
    assert meets_quality_constraint(routes, targets, 0.30, 0.95)  # no minimum: passes
    assert not meets_quality_constraint(routes, targets, 0.30, 0.95, minimum_accepted=30)
    check = accept_risk_check(routes, targets["bad"], 0.30, 0.95, minimum_accepted=30)
    assert not check["accept_kept"]  # calibrate agrees
    # a policy that never accepts still meets the constraint
    assert meets_quality_constraint(_routes(0, 100), targets, 0.05, 0.95, minimum_accepted=30)
    enough = _routes(60, 100)
    assert meets_quality_constraint(enough, targets, 0.05, 0.95, minimum_accepted=30)


def test_evaluate_routes_reports_the_minimum():
    from synthetic import synthetic_dataset

    _, targets, _ = synthetic_dataset(100, seed=3)
    targets = targets.assign(bad=False)
    routes = _routes(9, len(targets))
    assert evaluate_routes("few", routes, targets, 0.30, 0.95)["meets_quality_constraint"]
    row = evaluate_routes("few", routes, targets, 0.30, 0.95, minimum_accepted=30)
    assert row["meets_quality_constraint"] is False


def _estimates() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "image_id": ["a", "b", "c", "d"],
            "quality": [0.9, 0.9, 0.9, 0.5],
            "p_bad": [0.30, 0.20, 0.10, 0.05],
            "p_critical_miss": [0.05, 0.50, 0.05, 0.05],
            "expected_operations": [1.0, 1.0, 1.0, 1.0],
            "ood_score": [0.0, 0.0, 0.0, 0.0],
            "effort": [0.1, 0.1, 0.4, 0.1],
            "fused": [False] * 4,
        }
    )


def test_accept_rules_score_keeps_only_images_every_rule_allows():
    from alce.pipeline import accept_rules_score

    policy = RoutingPolicy(
        bad_probability_maximum=0.01,  # ignored: the risk level chooses the threshold
        quality_minimum=0.8,
        critical_miss_probability_maximum=0.1,
        effort_accept_maximum=0.26,
        accept_base_estimates=False,  # calibrate result ignored as well
    )
    score = accept_rules_score({"policy": policy.to_dict()}, _estimates())
    # b: critical miss, c: effort above Low, d: quality below minimum
    assert score[0] == pytest.approx(0.30)
    assert np.isnan(score[1:]).all()


@pytest.fixture
def demo_page(monkeypatch, tmp_path):
    pytest.importorskip("streamlit")
    pytest.importorskip("requests")
    monkeypatch.setenv("ALCE_PATH_MODELS", str(tmp_path))
    spec = importlib.util.spec_from_file_location("demo_page_under_test", DEMO_PAGE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module, tmp_path


def _write_locked(directory: Path, locked: dict) -> None:
    (directory / "policy").mkdir(parents=True, exist_ok=True)
    (directory / "policy" / "locked_policy.json").write_text(json.dumps(locked), "utf-8")


def test_demo_defaults_without_a_locked_policy(demo_page):
    module, _ = demo_page
    settings = module.locked_accept_settings()
    assert settings["source"] == "default"
    assert settings["effort_low_maximum"] == module.EFFORT_LOW_MAXIMUM
    reasons = module.blocking_accept_reasons(0.5, 0.0, 0.1, settings)
    assert reasons == ["Khả năng có lỗi trên 1%"]


def test_demo_reads_locked_thresholds_and_says_accept_is_off(demo_page):
    module, directory = demo_page
    _write_locked(
        directory,
        {
            "policy": {"bad_probability_maximum": 0.2, "critical_miss_probability_maximum": 0.1},
            "effort_level_cuts": {"low_maximum": 0.3, "medium_maximum": 0.5},
            "accept_checks": {
                "base": {
                    "accept_kept": False,
                    "accepted_count": 79,
                    "upper_bound": 0.319,
                    "limit": 0.05,
                }
            },
        },
    )
    settings = module.locked_accept_settings()
    assert settings["effort_low_maximum"] == 0.3
    assert settings["bad_probability_maximum"] == 0.2
    assert settings["accept_kept"] is False
    assert module.effort_level_details(0.28, settings)[0] == "Ít"  # 0.26 < 0.28 <= 0.3
    reasons = module.blocking_accept_reasons(0.1, 0.0, 0.1, settings)
    assert len(reasons) == 1
    assert "đang tắt cho mọi ảnh" in reasons[0]
    assert "31.9%" in reasons[0] and "5%" in reasons[0]


def test_demo_says_when_policy_is_not_calibrated(demo_page):
    module, directory = demo_page
    _write_locked(directory, {"policy": {"bad_probability_maximum": 0.05}})
    reasons = module.blocking_accept_reasons(0.01, 0.0, 0.1)
    assert "chưa qua bước kiểm tra" in reasons[0]


def test_accept_cost_terms_follow_targets():
    from alce.evaluation.metrics import accept_cost_terms

    assert accept_cost_terms(pd.DataFrame({"proxy_accept": [0.0, 0.0]})) == (0.0, 0.0)
    cost_accept, catch_rate = accept_cost_terms(pd.DataFrame({"proxy_accept": [3.0, 4.5]}))
    assert list(cost_accept) == [3.0, 4.5] and 0.0 <= catch_rate <= 1.0
