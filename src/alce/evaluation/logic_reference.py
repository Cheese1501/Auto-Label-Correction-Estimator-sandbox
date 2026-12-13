"""Independent, scalar replay for exact per-image policy/cost cross-checks."""

from __future__ import annotations

import math


def reference_evaluation(truth, decisions) -> dict:
    """truth: {id: (assisted, manual)}, decisions: {id: route}."""
    if not truth or truth.keys() != decisions.keys():
        raise ValueError("oracle and predictions must contain the same unique image IDs")
    charges, oracle, assisted, manual, regrets = [], [], [], [], []
    confusion = [[0, 0], [0, 0]]
    for image_id, (a, m) in truth.items():
        route = decisions[image_id]
        if route not in ("AI_ASSISTED", "MANUAL") or not all(
            math.isfinite(value) and value >= 0 for value in (a, m)
        ):
            raise ValueError(f"invalid route or cost for {image_id}")
        actual = min(a, m)
        selected = a if route == "AI_ASSISTED" else m
        confusion[int(a >= m)][int(route == "MANUAL")] += 1
        assisted.append(a)
        manual.append(m)
        oracle.append(actual)
        charges.append(selected)
        regrets.append(selected - actual)
    total, optimal = math.fsum(charges), math.fsum(oracle)
    totals = [math.fsum(assisted), math.fsum(manual)]
    assert all(optimal <= cost for cost in (total, *totals))
    assert min(regrets) >= 0
    return {
        "confusion": confusion,
        "total_cost": total,
        "oracle_cost": optimal,
        "total_regret": math.fsum(regrets),
        "savings_vs_manual": 1 - total / totals[1] if totals[1] else None,
        "additional_savings": 1 - total / totals[0] if totals[0] else None,
    }
