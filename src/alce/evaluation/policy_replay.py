"""Replay routing policies on frozen predictions and GT targets (PROJECT_PLAN §8.1).

Baselines without an estimator:
  B0  always MANUAL              B1  always CORRECTION        B1a always ACCEPT
  B2  mean pre-label confidence thresholds (tuned on estimator_val)
  B3  linear regression of Delta on pre-label count + confidence, CORRECTION / MANUAL
  B11 GT oracle (not deployable)
Estimator rows (B4-B10) come from routing.policy.RoutingPolicy on their predictions; B1b is the
same policy with ACCEPT disabled.
A policy meets the quality constraint when the one-sided upper bound of its false acceptance
rate is within the locked limit (or it never accepts).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from alce.data.schema import ROUTE_ACCEPT, ROUTE_CORRECTION, ROUTE_MANUAL
from alce.evaluation.metrics import policy_outcome, routing_agreement
from alce.routing.policy import false_acceptance_upper_bound

CONFIDENCE_COLUMN = "yolo_confidence__confidence_mean"
COUNT_COLUMN = "box_geometry__prelabel_count"


def constant_routes(route: str, image_count: int) -> np.ndarray:
    return np.full(image_count, route, dtype=object)


@dataclass(frozen=True)
class ConfidenceThresholdBaseline:
    """B2: ACCEPT if mean confidence >= accept threshold, CORRECTION if >= correction threshold,
    MANUAL otherwise (and always MANUAL without pre-labels)."""

    accept_threshold: float
    correction_threshold: float

    def routes(self, features: pd.DataFrame) -> np.ndarray:
        confidence = features[CONFIDENCE_COLUMN].to_numpy(np.float64)
        confidence = np.nan_to_num(confidence, nan=-1.0)
        return np.where(
            confidence >= self.accept_threshold,
            ROUTE_ACCEPT,
            np.where(confidence >= self.correction_threshold, ROUTE_CORRECTION, ROUTE_MANUAL),
        ).astype(object)


def meets_quality_constraint(
    routes, targets: pd.DataFrame, limit: float, confidence_level: float
) -> bool:
    accepted = np.asarray(routes, dtype=object) == ROUTE_ACCEPT
    if not accepted.any():
        return True
    bad = int((accepted & targets["bad"].to_numpy(bool)).sum())
    return false_acceptance_upper_bound(bad, int(accepted.sum()), confidence_level) <= limit


def tune_confidence_baseline(
    features: pd.DataFrame,
    targets: pd.DataFrame,
    grid: Sequence[float],
    limit: float,
    confidence_level: float,
) -> ConfidenceThresholdBaseline:
    """Cheapest thresholds on validation among those meeting the quality constraint."""
    best, best_cost = None, np.inf
    for accept_threshold in [*grid, np.inf]:
        for correction_threshold in grid:
            if correction_threshold > accept_threshold:
                continue
            baseline = ConfidenceThresholdBaseline(accept_threshold, correction_threshold)
            routes = baseline.routes(features)
            if not meets_quality_constraint(routes, targets, limit, confidence_level):
                continue
            cost = policy_outcome(routes, targets)["total_cost"]
            if cost < best_cost:
                best, best_cost = baseline, cost
    if best is None:
        raise ValueError("no confidence threshold meets the quality constraint")
    return best


@dataclass
class CountConfidenceRegression:
    """B3: Delta ~ prelabel_count + mean confidence (+ empty flag); route by sign of Delta."""

    coefficients: np.ndarray | None = None

    @staticmethod
    def _design(features: pd.DataFrame) -> np.ndarray:
        confidence = features[CONFIDENCE_COLUMN].to_numpy(np.float64)
        empty = np.isnan(confidence).astype(float)
        return np.column_stack(
            [
                np.ones(len(features)),
                features[COUNT_COLUMN].to_numpy(np.float64),
                np.nan_to_num(confidence, nan=0.0),
                empty,
            ]
        )

    def fit(self, features: pd.DataFrame, targets: pd.DataFrame) -> CountConfidenceRegression:
        self.coefficients, *_ = np.linalg.lstsq(
            self._design(features), targets["proxy_delta"].to_numpy(np.float64), rcond=None
        )
        return self

    def predict_delta(self, features: pd.DataFrame) -> np.ndarray:
        return self._design(features) @ self.coefficients

    def routes(self, features: pd.DataFrame) -> np.ndarray:
        return np.where(self.predict_delta(features) > 0, ROUTE_CORRECTION, ROUTE_MANUAL).astype(
            object
        )


def evaluate_routes(
    name: str,
    routes,
    targets: pd.DataFrame,
    limit: float,
    confidence_level: float,
    call_rate: float = 0.0,
) -> dict:
    outcome = policy_outcome(routes, targets)
    return {
        "method": name,
        **outcome,
        **{
            f"routing_{key}": value
            for key, value in routing_agreement(routes, targets["oracle_route"]).items()
        },
        "meets_quality_constraint": meets_quality_constraint(
            routes, targets, limit, confidence_level
        ),
        "call_rate": call_rate,
    }


def add_savings(results: pd.DataFrame) -> pd.DataFrame:
    """Saving vs always-manual (B0) and always-assisted (B1), absolute and percent."""
    totals = results.set_index("method")["total_cost"]
    for baseline, label in (("B0_always_manual", "manual"), ("B1_always_correction", "assisted")):
        if baseline not in totals:
            continue
        reference = totals[baseline]
        results[f"saving_vs_{label}"] = reference - results["total_cost"]
        results[f"saving_vs_{label}_percent"] = (
            100 * (reference - results["total_cost"]) / reference if reference else np.nan
        )
    return results
