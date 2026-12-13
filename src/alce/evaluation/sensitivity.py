"""Cost-weight sensitivity without people (PROJECT_PLAN §8.4).

Samples cost profiles between the "fast" and "careful" profiles (independent uniform draws,
plus a share of correlated draws with one speed factor for every weight), and a density
scenario where scan grows with the pre-label count. For each profile, true costs are recomputed
from the GT operation counts, predicted costs from the operation-aware expected counts (no
retraining), the policy re-routes, and savings / regret are measured. A separate sweep varies
the false-acceptance penalty (rework factor) on the default profile, and a "noisy pre-label"
sweep raises the verify / delete weights to find where MANUAL starts to pay off. The relabel
sweep re-prices the (assumed, unmeasured) relabel seconds, both in routing and in the retake
effort index E and its Low / Medium / High levels. A stress test of assumed weights, not a
measured distribution of human behaviour.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from alce.data.schema import ROUTE_ACCEPT, ROUTE_MANUAL
from alce.evaluation.metrics import accept_cost_terms
from alce.routing.policy import RoutingPolicy
from alce.simulator.cost import (
    COST_FIELDS,
    CostProfile,
    correction_cost,
    evaluated_route_cost,
    ground_truth_count_from_operations,
    manual_cost,
    oracle_route,
)
from alce.simulator.effort import EffortParameters, effort_index, effort_level


def sample_profiles(
    lower: CostProfile,
    upper: CostProfile,
    sample_count: int,
    correlated_fraction: float,
    seed: int,
) -> list[CostProfile]:
    random_generator = np.random.default_rng(seed)
    low = np.array([getattr(lower, name) for name in COST_FIELDS])
    high = np.array([getattr(upper, name) for name in COST_FIELDS])
    correlated_count = int(round(sample_count * correlated_fraction))
    profiles = []
    for index in range(sample_count):
        if index < correlated_count:
            fraction = np.full(len(COST_FIELDS), random_generator.random())
        else:
            fraction = random_generator.random(len(COST_FIELDS))
        values = low + fraction * (high - low)
        kind = "correlated" if index < correlated_count else "independent"
        profiles.append(
            CostProfile(f"{kind}_{index:04d}", **dict(zip(COST_FIELDS, values, strict=True)))
        )
    return profiles


def _costs(profile: CostProfile, n_pred, add, delete, resize, relabel, extra_scan):
    corr = correction_cost(profile, n_pred, add, delete, resize, relabel) + extra_scan
    manual = manual_cost(profile, ground_truth_count_from_operations(n_pred, add, delete))
    return corr, manual + extra_scan


def evaluate_profile(
    profile: CostProfile,
    targets: pd.DataFrame,
    estimates: pd.DataFrame,
    policy: RoutingPolicy,
    density_scan_seconds_per_box: float = 0.0,
    false_acceptance_penalty: float = 1.0,
) -> dict:
    """targets and estimates aligned by row. Returns totals per policy for this profile."""
    n_pred = targets["n_pred"].to_numpy(np.float64)
    extra_scan = density_scan_seconds_per_box * n_pred
    true_corr, true_manual = _costs(
        profile,
        n_pred,
        targets["n_add"],
        targets["n_delete"],
        targets["n_resize"],
        targets["n_relabel"],
        extra_scan,
    )
    bad = targets["bad"].to_numpy(bool)
    predicted_corr, predicted_manual = _costs(
        profile,
        estimates["n_pred"].to_numpy(np.float64),
        estimates["expected_add"],
        estimates["expected_delete"],
        estimates["expected_resize"],
        estimates["expected_relabel"],
        density_scan_seconds_per_box * estimates["n_pred"].to_numpy(np.float64),
    )
    routed = policy.decide(
        estimates.assign(cost_correction=predicted_corr, cost_manual=predicted_manual)
    )["route"].to_numpy(object)
    cost_accept, catch_rate = accept_cost_terms(targets)

    def total(routes):
        return float(
            evaluated_route_cost(
                routes, bad, true_corr, true_manual, True, false_acceptance_penalty,
                cost_accept, catch_rate,
            ).sum()
        )  # fmt: skip

    oracle = oracle_route(bad, true_corr, true_manual, cost_accept)
    policy_total = total(routed)
    manual_total = float(true_manual.sum())
    assisted_total = float(true_corr.sum())
    oracle_total = total(oracle)
    return {
        "profile": profile.name,
        **profile.weights(),
        "density_scan_seconds_per_box": density_scan_seconds_per_box,
        "false_acceptance_penalty": false_acceptance_penalty,
        "policy_total": policy_total,
        "manual_total": manual_total,
        "assisted_total": assisted_total,
        "oracle_total": oracle_total,
        "saving_vs_manual_percent": 100 * (manual_total - policy_total) / manual_total,
        "saving_vs_assisted_percent": 100 * (assisted_total - policy_total) / assisted_total,
        "regret_per_image": (policy_total - oracle_total) / len(targets),
        "beats_manual": policy_total < manual_total,
        "beats_assisted": policy_total < assisted_total,
        "manual_share": float((routed == ROUTE_MANUAL).mean()),
        "accept_share": float((routed == ROUTE_ACCEPT).mean()),
        "oracle_manual_share": float((oracle == ROUTE_MANUAL).mean()),
        "oracle_accept_share": float((oracle == ROUTE_ACCEPT).mean()),
    }


def noisy_prelabel_profiles(base: CostProfile, scenarios) -> list[CostProfile]:
    """The base profile with each scenario's verify / delete weights."""
    from dataclasses import replace

    return [
        replace(
            base,
            name=f"noisy_verify{float(item['verify']):g}_delete{float(item['delete']):g}",
            verify=float(item["verify"]),
            delete=float(item["delete"]),
        )
        for item in scenarios
    ]


def relabel_profiles(base: CostProfile, relabel_seconds_grid) -> list[CostProfile]:
    """The base profile with each relabel weight of the grid, other weights unchanged."""
    from dataclasses import replace

    return [
        replace(base, name=f"relabel{float(seconds):g}", relabel=float(seconds))
        for seconds in relabel_seconds_grid
    ]


def relabel_effort_sweep(
    targets: pd.DataFrame, parameters: EffortParameters, relabel_seconds_grid
) -> pd.DataFrame:
    """Effort E and its levels when relabel costs each grid value instead of the profile's.

    Only the relabel term of W_err changes: W_err' = W_err + (r - r_profile) * weighted_relabel.
    Reports the level shares, the share of images whose level moves against the stored target
    and the Spearman rank correlation of E' with the stored E. Offline: reads GT targets.
    """
    reference_effort = targets["effort"].to_numpy(np.float64)
    reference_level = targets["effort_level"].to_numpy(object)
    weighted_relabel = targets["weighted_relabel"].to_numpy(np.float64)
    critical_miss = targets["critical_miss"].to_numpy(bool)
    rows = []
    for seconds in relabel_seconds_grid:
        error_seconds = (
            targets["weighted_error_seconds"].to_numpy(np.float64)
            + (float(seconds) - parameters.profile.relabel) * weighted_relabel
        )
        effort = effort_index(
            np.maximum(error_seconds, 0.0),
            targets["recheck_seconds"].to_numpy(np.float64),
            targets["scratch_seconds"].to_numpy(np.float64),
        )
        levels = effort_level(effort, critical_miss, parameters)
        rows.append(
            {
                "relabel_seconds": float(seconds),
                "effort_mean": float(effort.mean()),
                "share_low": float((levels == "Low").mean()),
                "share_medium": float((levels == "Medium").mean()),
                "share_high": float((levels == "High").mean()),
                "level_changed_share": float((levels != reference_level).mean()),
                "effort_spearman": float(
                    pd.Series(effort).corr(pd.Series(reference_effort), method="spearman")
                ),
                "images_with_relabel": int((weighted_relabel > 0).sum()),
            }
        )
    return pd.DataFrame(rows)


def summarize_sensitivity(results: pd.DataFrame) -> dict:
    summary = {"profile_count": len(results)}
    for column in ("saving_vs_manual_percent", "saving_vs_assisted_percent", "regret_per_image"):
        values = results[column].to_numpy(np.float64)
        summary[column] = {
            "median": float(np.median(values)),
            "p05": float(np.quantile(values, 0.05)),
            "p95": float(np.quantile(values, 0.95)),
        }
    summary["win_rate_vs_manual"] = float(results["beats_manual"].mean())
    summary["win_rate_vs_assisted"] = float(results["beats_assisted"].mean())
    summary["worst_regret_per_image"] = float(results["regret_per_image"].max())
    return summary
