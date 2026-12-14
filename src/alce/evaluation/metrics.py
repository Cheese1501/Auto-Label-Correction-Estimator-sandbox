"""Metrics of PROJECT_PLAN §8.2. Route costs always come from the GT targets of the chosen route,
never from predicted costs."""

from __future__ import annotations

import warnings
from collections.abc import Sequence

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from alce.data.schema import ROUTE_ACCEPT, ROUTE_MANUAL, ROUTES
from alce.simulator.cost import (
    evaluated_route_cost,
    load_false_acceptance_penalty,
    load_quick_review,
)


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


def correction_time_baselines(train_targets, split_targets) -> dict[str, dict]:
    """MAE of the simulated correction time for two reference predictors fitted on
    estimator_train: one constant (the median) and a line on the number of pre-label boxes.
    Both read only the pre-label count, never ground truth, on the evaluated split."""
    observed = split_targets["proxy_corr"].to_numpy(np.float64)
    train_time = train_targets["proxy_corr"].to_numpy(np.float64)
    train_count = train_targets["n_pred"].to_numpy(np.float64)
    slope, intercept = np.polyfit(train_count, train_time, 1)
    split_count = split_targets["n_pred"].to_numpy(np.float64)
    return {
        "constant_median": regression_metrics(
            observed, np.full_like(observed, np.median(train_time))
        ),
        "prelabel_count_linear": regression_metrics(observed, slope * split_count + intercept),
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


def effort_level_metrics(observed_levels, predicted_levels, probabilities=None) -> dict:
    """Low / Medium / High agreement: accuracy, balanced accuracy, macro F1, per-level recall,
    quadratic-weighted kappa (ordinal: Low vs High counts more than Low vs Medium), the
    confusion matrix (rows = observed) and, with probabilities, the multiclass log loss."""
    from sklearn.metrics import (
        balanced_accuracy_score,
        cohen_kappa_score,
        confusion_matrix,
        f1_score,
        log_loss,
        recall_score,
    )

    from alce.data.schema import EFFORT_LEVELS

    levels = list(EFFORT_LEVELS)
    observed = np.asarray(observed_levels, dtype=object).astype(str)
    predicted = np.asarray(predicted_levels, dtype=object).astype(str)
    with warnings.catch_warnings():  # small subsets may miss a level
        warnings.simplefilter("ignore")
        recalls = recall_score(observed, predicted, labels=levels, average=None, zero_division=0)
        result = {
            "accuracy": float((observed == predicted).mean()),
            "balanced_accuracy": float(balanced_accuracy_score(observed, predicted)),
            "macro_f1": float(
                f1_score(observed, predicted, labels=levels, average="macro", zero_division=0)
            ),
            "quadratic_kappa": float(
                cohen_kappa_score(observed, predicted, labels=levels, weights="quadratic")
            ),
        }
    result |= {
        f"recall_{level.lower()}": float(value)
        for level, value in zip(levels, recalls, strict=True)
    }
    result["observed_share"] = {level: float((observed == level).mean()) for level in levels}
    result["predicted_share"] = {level: float((predicted == level).mean()) for level in levels}
    result["confusion_matrix"] = confusion_matrix(observed, predicted, labels=levels).tolist()
    # predicted below the observed level: work that needs effort sent to a quick review
    rank = {level: position for position, level in enumerate(levels)}
    unknown = (set(observed) | set(predicted)) - set(rank)
    if unknown:
        raise ValueError(f"unknown effort levels {sorted(unknown)}")
    observed_rank = np.array([rank[level] for level in observed])
    predicted_rank = np.array([rank[level] for level in predicted])
    result["underestimate_rate"] = float((predicted_rank < observed_rank).mean())
    result["overestimate_rate"] = float((predicted_rank > observed_rank).mean())
    if probabilities is not None:
        probabilities = np.clip(np.asarray(probabilities, dtype=np.float64), 1e-12, 1.0)
        probabilities = probabilities / probabilities.sum(axis=1, keepdims=True)
        # integer codes keep the probability columns in EFFORT_LEVELS order (string labels
        # would be sorted alphabetically by sklearn)
        codes = np.array([levels.index(level) for level in observed])
        result["log_loss"] = float(log_loss(codes, probabilities, labels=[0, 1, 2]))
    return result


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


def accept_cost_terms(targets: pd.DataFrame) -> tuple[np.ndarray | float, float]:
    """Quick-review cost per image (targets `proxy_accept`) and the catch rate of the review.
    Targets built before the quick review (proxy_accept all 0) keep the earlier ACCEPT with no
    user action, so old results replay unchanged."""
    if "proxy_accept" not in targets:
        return 0.0, 0.0
    cost_accept = targets["proxy_accept"].to_numpy(np.float64)
    if not cost_accept.any():
        return 0.0, 0.0
    return cost_accept, load_quick_review().catch_rate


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
    cost_accept, catch_rate = accept_cost_terms(targets)
    costs = evaluated_route_cost(
        routes, bad, cost_correction, cost_manual, True, false_acceptance_penalty,
        cost_accept, catch_rate,
    )  # fmt: skip
    raw_costs = evaluated_route_cost(
        routes, bad, cost_correction, cost_manual, False, false_acceptance_penalty,
        cost_accept, catch_rate,
    )  # fmt: skip
    oracle_costs = evaluated_route_cost(
        targets["oracle_route"].to_numpy(object), bad, cost_correction, cost_manual,
        True, false_acceptance_penalty, cost_accept, catch_rate,
    )  # fmt: skip
    accepted = routes == ROUTE_ACCEPT
    accept_related = accepted | (targets["oracle_route"].to_numpy(object) == ROUTE_ACCEPT)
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
        # regret = part from ACCEPT decisions (wrong or missed ACCEPT) + part from choosing
        # CORRECTION vs MANUAL where neither the policy nor the oracle accepts
        "regret_accept_decisions": float(((costs - oracle_costs) * accept_related).mean()),
        "regret_correction_manual_choice": float(((costs - oracle_costs) * ~accept_related).mean()),
        "route_shares": {route: float((routes == route).mean()) for route in ROUTES},
        "acceptance_coverage": float(accepted.mean()),
        "false_acceptance_rate": accepted_bad / accepted_count if accepted_count else None,
        "false_acceptance_incidence": accepted_bad / len(routes) if len(routes) else None,
        "residual_operations_before_rework": int(operations[accepted].sum()),
        # object level (mentor plan "error escape rate"): severe errors left on accepted images
        # that the quick review misses, over all GT objects
        "severe_error_escape_rate_objects": (
            float(
                targets["n_severe"].to_numpy(np.float64)[accepted].sum()
                * (1.0 - catch_rate)
                / targets["n_gt"].sum()
            )
            if {"n_severe", "n_gt"} <= set(targets) and targets["n_gt"].sum() > 0
            else None
        ),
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
    cost_accept, catch_rate = accept_cost_terms(targets)
    return evaluated_route_cost(
        routes,
        targets["bad"].to_numpy(bool),
        targets["proxy_corr"].to_numpy(np.float64),
        targets["proxy_manual"].to_numpy(np.float64),
        True,
        false_acceptance_penalty,
        cost_accept,
        catch_rate,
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


def correction_manual_regret_by_predicted_gap(
    routes,
    targets: pd.DataFrame,
    predicted_delta,
    bin_edges: Sequence[float],
    false_acceptance_penalty: float | None = None,
) -> pd.DataFrame:
    """CORRECTION vs MANUAL choices binned by |predicted C_m - C_c| (images neither the policy
    nor the oracle accepts): how often the choice is wrong and what it costs near a tie."""
    routes = np.asarray(routes, dtype=object)
    oracle = targets["oracle_route"].to_numpy(object)
    rows = (routes != ROUTE_ACCEPT) & (oracle != ROUTE_ACCEPT)
    costs = per_image_route_costs(routes, targets, false_acceptance_penalty)
    oracle_costs = per_image_route_costs(oracle, targets, false_acceptance_penalty)
    gap = np.abs(np.asarray(predicted_delta, dtype=np.float64))
    edges = [*map(float, bin_edges), np.inf]
    table = []
    for low, high in zip(edges[:-1], edges[1:], strict=True):
        members = rows & (gap >= low) & (gap < high)
        count = int(members.sum())
        table.append(
            {
                "predicted_gap_from": low,
                "predicted_gap_to": high,
                "image_count": count,
                "policy_manual_share": float((routes[members] == ROUTE_MANUAL).mean())
                if count
                else None,
                "oracle_manual_share": float((oracle[members] == ROUTE_MANUAL).mean())
                if count
                else None,
                "wrong_choice_share": float((routes[members] != oracle[members]).mean())
                if count
                else None,
                "regret_mean": float((costs - oracle_costs)[members].mean()) if count else None,
            }
        )
    return pd.DataFrame(table)
