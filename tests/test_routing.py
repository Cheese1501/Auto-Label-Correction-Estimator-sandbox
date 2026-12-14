"""Three-branch policy, false-acceptance bound, gate, budget and decision assembly."""

import numpy as np
import pandas as pd
import pytest

from alce.data.schema import DECISIONS_SCHEMA
from alce.routing.budget import CallBudget
from alce.routing.decide import build_decisions, decisions_table, final_estimates
from alce.routing.gate import RuleGate, random_gate
from alce.routing.policy import (
    RoutingPolicy,
    accept_risk_check,
    false_acceptance_upper_bound,
    locked_routing_policy,
)


def estimates(**columns):
    base = {
        "image_id": ["a", "b", "c", "d"],
        "n_pred": [3, 3, 3, 3],
        "quality": [0.99, 0.99, 0.5, 0.5],
        "p_bad": [0.001, 0.5, 0.9, 0.9],
        "p_critical_miss": [0.01, 0.2, 0.5, 0.5],
        "expected_add": [0.0, 1.0, 2.0, 0.0],
        "expected_delete": [0.0] * 4,
        "expected_resize": [0.0] * 4,
        "expected_relabel": [0.0] * 4,
        "expected_operations": [0.01, 1.0, 2.0, 0.0],
        "ood_score": [0.1] * 4,
        "cost_correction": [11.0, 21.0, 30.0, 20.0],
        "cost_manual": [35.0, 45.0, 30.0, 10.0],
        "delta_low_raw": [5.0, -3.0, -10.0, -20.0],
        "delta_high_raw": [30.0, 40.0, 10.0, -5.0],
        "delta_low": [5.0, -3.0, -10.0, -20.0],
        "delta_high": [30.0, 40.0, 10.0, -5.0],
    }
    return pd.DataFrame(base | columns)


def test_policy_routes_and_tie_goes_to_manual():
    decided = RoutingPolicy().decide(estimates())
    assert decided["route"].tolist() == ["ACCEPT", "CORRECTION", "MANUAL", "MANUAL"]
    assert decided["reason"].iloc[0] == "LOW_PREDICTED_RISK"


def test_accept_needs_every_condition():
    policy = RoutingPolicy()
    strict = policy.with_changes(ood_threshold=1.0)
    assert strict.decide(estimates(ood_score=[9.0] * 4))["route"].iloc[0] == "CORRECTION"
    assert policy.with_changes(accept_enabled=False).decide(estimates())["route"].iloc[0] == (
        "CORRECTION"
    )
    many_operations = estimates(expected_operations=[0.5, 1.0, 2.0, 0.0])
    assert policy.decide(many_operations)["route"].iloc[0] == "ACCEPT"  # no limit by default
    limited = policy.with_changes(expected_operations_maximum=0.1)
    assert limited.decide(many_operations)["route"].iloc[0] == "CORRECTION"


def test_possible_pedestrian_miss_blocks_accept():
    policy = RoutingPolicy()
    risky = estimates(p_critical_miss=[0.3, 0.2, 0.5, 0.5])
    assert policy.decide(risky)["route"].iloc[0] == "CORRECTION"
    # no safety estimate at all: never accept
    unknown = estimates().drop(columns="p_critical_miss")
    assert policy.decide(unknown)["route"].iloc[0] == "CORRECTION"
    assert policy.with_changes(critical_miss_probability_maximum=0.5).decide(risky)["route"].iloc[
        0
    ] == ("ACCEPT")


def test_direct_estimates_without_counts_skip_the_operation_condition():
    direct = estimates(expected_operations=[np.nan] * 4)
    assert RoutingPolicy().decide(direct)["route"].iloc[0] == "ACCEPT"


def test_clopper_pearson_upper_bound():
    # zero failures in n: upper bound = 1 - (1 - level)^(1/n)
    assert false_acceptance_upper_bound(0, 100, 0.95) == pytest.approx(1 - 0.05 ** (1 / 100))
    assert false_acceptance_upper_bound(0, 0, 0.95) == 1.0


def test_accept_risk_check_switches_accept_off():
    routes = np.array(["ACCEPT"] * 50 + ["MANUAL"] * 50, dtype=object)
    bad = np.r_[np.ones(10), np.zeros(90)].astype(bool)
    check = accept_risk_check(routes, bad, limit=0.05, confidence_level=0.95, minimum_accepted=30)
    assert check["false_acceptance_rate"] == 0.2 and not check["accept_kept"]
    clean = accept_risk_check(routes, np.zeros(100, bool), 0.1, 0.95, 30)
    assert clean["accept_kept"]
    few = accept_risk_check(routes[:60], np.zeros(60, bool), 0.1, 0.95, minimum_accepted=100)
    assert not few["accept_kept"]


def test_gate_respects_signals_rate_and_budget():
    gate = RuleGate(maximum_call_rate=0.5)
    signals = gate.signal_count(estimates())
    assert signals.tolist() == [0, 1, 1, 0]  # intervals containing 0 for b and c
    assert gate.select(estimates()).sum() == 2
    assert RuleGate(maximum_call_rate=0.25).select(estimates()).sum() == 1
    assert RuleGate(maximum_call_rate=1.0, batch_call_budget=1).select(estimates()).sum() == 1


def test_random_gate_rate():
    assert random_gate(100, 0.3, seed=0).sum() == 30


def test_budget():
    budget = CallBudget(batch_size=10, maximum_call_rate=0.2)
    budget.spend()
    budget.spend()
    assert not budget.available()
    with pytest.raises(RuntimeError):
        budget.spend()


def test_failed_jev_call_falls_back_to_base():
    base = estimates()
    fused = base.copy()
    fused["quality"] = 0.0
    called = np.array([True, True, False, False])
    status = pd.Series({"a": "ok", "b": "timeout"})
    final = final_estimates(base, called, status, fused)
    assert final["fused"].tolist() == [True, False, False, False]
    assert final.loc[1, "quality"] == base.loc[1, "quality"]
    assert final["jev_status"].tolist() == ["ok", "timeout", "not_called", "not_called"]


def test_decisions_match_the_schema():
    final = final_estimates(estimates(), np.zeros(4, bool))
    frame = build_decisions(final, RoutingPolicy(), "B7@test", "base_v1")
    table = decisions_table(frame)
    assert table.schema.names == DECISIONS_SCHEMA.names


def locked_with_checks(**checks):
    locked = {"policy": RoutingPolicy().to_dict()}
    if checks:
        locked["accept_checks"] = {source: {"accept_kept": kept} for source, kept in checks.items()}
    return locked


def test_nothing_is_accepted_before_calibration():
    routes = locked_routing_policy(locked_with_checks()).decide(estimates())["route"]
    assert "ACCEPT" not in set(routes)


def test_accept_follows_the_checked_estimate_source():
    base_only = locked_routing_policy(locked_with_checks(base=True, fused=False))
    fused_only = locked_routing_policy(locked_with_checks(base=False, fused=True))
    plain = estimates()  # no "fused" column: base model estimates (the API)
    assert base_only.decide(plain)["route"].iloc[0] == "ACCEPT"
    assert fused_only.decide(plain)["route"].iloc[0] == "CORRECTION"
    fused_rows = estimates().assign(fused=[True, False, False, False])
    assert fused_only.decide(fused_rows)["route"].iloc[0] == "ACCEPT"
    assert base_only.decide(fused_rows)["route"].iloc[0] == "CORRECTION"
    # a failed Jev call falls back to the base estimate, which needs the base check
    fallback = estimates().assign(fused=[False] * 4, called_jev=[True] * 4)
    assert fused_only.decide(fallback)["route"].iloc[0] == "CORRECTION"


def _effort_estimates(effort):
    count = len(effort)
    return pd.DataFrame(
        {
            "image_id": [f"image-{index}" for index in range(count)],
            "quality": np.full(count, 0.99),
            "p_bad": np.zeros(count),
            "p_critical_miss": np.zeros(count),
            "expected_operations": np.zeros(count),
            "ood_score": np.zeros(count),
            "cost_correction": np.full(count, 10.0),
            "cost_manual": np.full(count, 100.0),
            "effort": effort,
        }
    )


def test_effort_rules_gate_accept_and_force_manual():
    policy = RoutingPolicy(
        quality_minimum=0.9, bad_probability_maximum=0.05,
        effort_accept_maximum=0.2, effort_manual_minimum=0.7,
    )  # fmt: skip
    decision = policy.decide(_effort_estimates([0.1, 0.4, 0.8, np.nan]))
    assert decision["route"].tolist() == ["ACCEPT", "CORRECTION", "MANUAL", "ACCEPT"]
    assert decision["reason"].tolist()[2] == "HIGH_PREDICTED_EFFORT"


def test_effort_rules_are_off_by_default_and_for_old_locked_policies():
    estimates = _effort_estimates([0.95]).drop(columns="effort")
    old_policy = RoutingPolicy(quality_minimum=0.9, bad_probability_maximum=0.05)
    assert old_policy.decide(estimates)["route"].tolist() == ["ACCEPT"]
    assert old_policy.decide(_effort_estimates([0.95]))["route"].tolist() == ["ACCEPT"]
    configured = RoutingPolicy.from_configuration()
    assert configured.effort_accept_maximum == 0.2  # quick review keeps the effort-Low rule
    assert configured.effort_manual_minimum == 0.7
