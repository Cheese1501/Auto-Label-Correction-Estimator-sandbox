"""Metrics of PROJECT_PLAN §8.2. Route costs always come from the GT targets of the chosen route,
never from predicted costs."""

from __future__ import annotations

import warnings
from collections.abc import Sequence

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from alce.data.schema import ROUTE_ACCEPT, ROUTES
from alce.simulator.cost import evaluated_route_cost, load_false_acceptance_penalty


def regression_metrics(observed, predicted) -> dict[str, float]:
    observed = np.asarray(observed, dtype=np.float64)
    predicted = np.asarray(predicted, dtype=np.float64)
    error = predicted - observed
    constant = observed.std() == 0 or predicted.std() == 0
    return {
        "mae": float(np.abs(error).mean()),
        "rmse": float(np.sqrt(np.square(error).mean())),
        "mean_bias": float(error.mean()),
        "spearman": None if constant else float(spearmanr(observed, predicted).statistic),
    }


def expected_calibration_error(observed, probability, bin_count: int = 10) -> float:
    observed = np.asarray(observed, dtype=np.float64)
    probability = np.asarray(probability, dtype=np.float64)
    bins = np.clip((probability * bin_count).astype(int), 0, bin_count - 1)
    error = 0.0
    for bin_index in range(bin_count):
        members = bins == bin_index
        if members.any():
            error += members.mean() * abs(observed[members].mean() - probability[members].mean())
    return float(error)


def classification_metrics(observed, probability) -> dict[str, float | None]:
    from sklearn.metrics import average_precision_score, roc_auc_score

    observed = np.asarray(observed, dtype=int)
    probability = np.asarray(probability, dtype=np.float64)
    both_classes = len(np.unique(observed)) == 2
    return {
        "auroc": float(roc_auc_score(observed, probability)) if both_classes else None,
        "auprc": float(average_precision_score(observed, probability)) if both_classes else None,
        "brier": float(np.square(probability - observed).mean()),
        "ece": expected_calibration_error(observed, probability),
        "positive_rate": float(observed.mean()),
    }


def routing_agreement(routes, oracle_routes) -> dict:

    routes = np.asarray(routes, dtype=object).astype(str)
    oracle_routes = np.asarray(oracle_routes, dtype=object).astype(str)
    with warnings.catch_warnings():  # small subsets may hold a single route
        warnings.simplefilter("ignore", UserWarning)
        return _routing_agreement(routes, oracle_routes)


def _routing_agreement(routes: np.ndarray, oracle_routes: np.ndarray) -> dict:
    from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score

    return {
        "accuracy": float((routes == oracle_routes).mean()),
        "balanced_accuracy": float(balanced_accuracy_score(oracle_routes, routes)),
        "macro_f1": float(
            f1_score(oracle_routes, routes, labels=list(ROUTES), average="macro", zero_division=0)
        ),
        "confusion_oracle_rows": confusion_matrix(
            oracle_routes, routes, labels=list(ROUTES)
        ).tolist(),
    }


def policy_outcome(
    routes, targets: pd.DataFrame, false_acceptance_penalty: float | None = None
) -> dict:
    """Cost, acceptance and residual-error figures of one routing on GT targets."""
    routes = np.asarray(routes, dtype=object)
    bad = targets["bad"].to_numpy(bool)
    cost_correction = targets["proxy_corr"].to_numpy(np.float64)
    cost_manual = targets["proxy_manual"].to_numpy(np.float64)
    if false_acceptance_penalty is None:
        false_acceptance_penalty = load_false_acceptance_penalty()
    costs = evaluated_route_cost(
        routes, bad, cost_correction, cost_manual, True, false_acceptance_penalty
    )
    raw_costs = evaluated_route_cost(
        routes, bad, cost_correction, cost_manual, False, false_acceptance_penalty
    )
    oracle_costs = evaluated_route_cost(
        targets["oracle_route"].to_numpy(object), bad, cost_correction, cost_manual,
        True, false_acceptance_penalty,
    )  # fmt: skip
    accepted = routes == ROUTE_ACCEPT
    accepted_count = int(accepted.sum())
    accepted_bad = int((accepted & bad).sum())
    critical_total = int(targets["n_gt_critical"].sum())
    operations = targets[["n_add", "n_delete", "n_resize", "n_relabel"]].sum(axis=1).to_numpy()
    # simulated final labels: ACCEPT keeps P, CORRECTION / MANUAL are assumed to reach GT
    final_f1 = np.where(accepted, targets["f1_50"].to_numpy(np.float64), 1.0)
    return {
        "image_count": len(routes),
        "total_cost": float(costs.sum()),
        "cost_per_image": float(costs.mean()),
        "total_cost_before_rework": float(raw_costs.sum()),
        "regret": float((costs - oracle_costs).mean()),
        "route_shares": {route: float((routes == route).mean()) for route in ROUTES},
        "acceptance_coverage": float(accepted.mean()),
        "false_acceptance_rate": accepted_bad / accepted_count if accepted_count else None,
        "false_acceptance_incidence": accepted_bad / len(routes) if len(routes) else None,
        "residual_operations_before_rework": int(operations[accepted].sum()),
        # minor errors the severe definition lets through (0 under bad_definition "any")
        "accepted_with_minor_errors_fraction": (
            float(targets["bad_any"].to_numpy(bool)[accepted & ~bad].mean())
            if "bad_any" in targets and (accepted & ~bad).any()
            else None
        ),
        "critical_miss_accepted_count": (
            int(targets["critical_miss"].to_numpy(bool)[accepted].sum())
            if "critical_miss" in targets
            else None
        ),
        "critical_objects_missed_by_accept_fraction": (
            float(targets["n_add_critical"].to_numpy()[accepted].sum() / critical_total)
            if critical_total
            else None
        ),
        "simulated_final_f1_mean": float(final_f1.mean()),
        "simulated_final_f1_accepted_mean": (
            float(final_f1[accepted].mean()) if accepted_count else None
        ),
    }


def saving_percent(policy_total: float, baseline_total: float) -> float | None:
    """100 * (baseline - policy) / baseline; undefined (None) when the baseline costs 0."""
    if baseline_total == 0:
        return None
    return 100.0 * (baseline_total - policy_total) / baseline_total


def per_image_route_costs(
    routes, targets: pd.DataFrame, false_acceptance_penalty: float | None = None
) -> np.ndarray:
    return evaluated_route_cost(
        routes,
        targets["bad"].to_numpy(bool),
        targets["proxy_corr"].to_numpy(np.float64),
        targets["proxy_manual"].to_numpy(np.float64),
        True,
        false_acceptance_penalty,
    )


def subgroup_table(
    frame: pd.DataFrame, value_column: str, subgroup_columns: Sequence[str]
) -> pd.DataFrame:
    """Mean of a per-image value and sample size per subgroup value."""
    rows = []
    for column in subgroup_columns:
        for value, members in frame.groupby(column):
            rows.append(
                {
                    "subgroup": column,
                    "value": value,
                    "image_count": len(members),
                    f"{value_column}_mean": float(members[value_column].mean()),
                }
            )
    return pd.DataFrame(rows)
