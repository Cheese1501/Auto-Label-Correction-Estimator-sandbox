"""Replay routing policies on frozen predictions and GT targets (PROJECT_PLAN §8.1).

Baselines without an estimator:
  B0  always MANUAL              B1  always CORRECTION        B1a always ACCEPT
  B2  mean pre-label confidence thresholds (tuned on estimator_val)
  B2b per-class calibrated confidence: each class maps box confidence to P(box correct) by an
      isotonic fit on estimator_train boxes; image risk = 1 - product over its pre-labels;
      thresholds tuned on estimator_val (the strongest estimator-free baseline)
  B3  linear regression of Delta on pre-label count + confidence, CORRECTION / MANUAL
  B11 GT oracle (not deployable)
Estimator rows (B4-B10) come from routing.policy.RoutingPolicy on their predictions; B1b is the
same policy with ACCEPT disabled.
A policy meets the quality constraint when it never accepts, or when it accepts at least
`minimum_accepted` images and the one-sided upper bound of its false acceptance rate is within
the locked limit: the same rule `calibrate` applies (routing.policy.accept_risk_check), so
tune-gate cannot lock a policy that calibrate would always switch off.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from alce.data.schema import ROUTE_ACCEPT, ROUTE_CORRECTION, ROUTE_MANUAL
from alce.estimators.probability_calibration import (
    IsotonicCalibration,
    fit_isotonic_calibration,
)
from alce.evaluation.metrics import policy_outcome, routing_agreement
from alce.routing.policy import accept_risk_check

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
    routes,
    targets: pd.DataFrame,
    limit: float,
    confidence_level: float,
    minimum_accepted: int = 0,
    guarantee: str = "per_image",
    catch_rate: float = 0.0,
) -> bool:
    """True when nothing is accepted, or when the ACCEPT guarantee holds (the same check as
    `calibrate`, routing.policy.accept_risk_check): per_image needs >= `minimum_accepted`
    accepted images and a false-acceptance bound within `limit`; batch_escape needs the bound
    of the share of all images escaping with a bad pre-label within `limit`."""
    accepted = np.asarray(routes, dtype=object) == ROUTE_ACCEPT
    if not accepted.any():
        return True
    return accept_risk_check(
        routes, targets["bad"].to_numpy(bool), limit, confidence_level, minimum_accepted,
        guarantee, catch_rate,
    )["accept_kept"]  # fmt: skip


def tune_confidence_baseline(
    features: pd.DataFrame,
    targets: pd.DataFrame,
    grid: Sequence[float],
    limit: float,
    confidence_level: float,
    minimum_accepted: int = 0,
    guarantee: str = "per_image",
    catch_rate: float = 0.0,
) -> ConfidenceThresholdBaseline:
    """Cheapest thresholds on validation among those meeting the quality constraint."""
    best, best_cost = None, np.inf
    for accept_threshold in [*grid, np.inf]:
        for correction_threshold in grid:
            if correction_threshold > accept_threshold:
                continue
            baseline = ConfidenceThresholdBaseline(accept_threshold, correction_threshold)
            routes = baseline.routes(features)
            if not meets_quality_constraint(
                routes, targets, limit, confidence_level, minimum_accepted, guarantee, catch_rate
            ):
                continue
            cost = policy_outcome(routes, targets)["total_cost"]
            if cost < best_cost:
                best, best_cost = baseline, cost
    if best is None:
        raise ValueError("no confidence threshold meets the quality constraint")
    return best


@dataclass
class ClassCalibratedConfidenceBaseline:
    """B2b: ACCEPT if image risk <= accept_threshold, CORRECTION if the mean calibrated box
    correctness >= correction_threshold, MANUAL otherwise (and without pre-labels).

    Box confidences cannot see missed objects: the risk only covers the boxes that exist."""

    calibrations: dict[int, IsotonicCalibration]
    pooled_calibration: IsotonicCalibration
    accept_threshold: float = -np.inf
    correction_threshold: float = np.inf

    @classmethod
    def fit(
        cls, boxes: pd.DataFrame, minimum_boxes_per_class: int = 50
    ) -> ClassCalibratedConfidenceBaseline:
        """boxes: class_id, confidence, correct (pre-labels of estimator_train). A class with
        fewer boxes than the minimum uses the map fitted on all classes."""
        if boxes.empty:
            raise ValueError("no training boxes for the class-calibrated baseline")
        pooled = fit_isotonic_calibration(boxes["confidence"], boxes["correct"].astype(float))
        calibrations = {
            int(class_id): fit_isotonic_calibration(
                members["confidence"], members["correct"].astype(float)
            )
            for class_id, members in boxes.groupby("class_id")
            if len(members) >= minimum_boxes_per_class
        }
        return cls(calibrations, pooled)

    def box_correctness(self, boxes: pd.DataFrame) -> np.ndarray:
        probability = self.pooled_calibration(boxes["confidence"].to_numpy(np.float64))
        class_ids = boxes["class_id"].to_numpy(int)
        for class_id, calibration in self.calibrations.items():
            rows = class_ids == class_id
            if rows.any():
                probability[rows] = calibration(boxes["confidence"].to_numpy(np.float64)[rows])
        return np.clip(probability, 0.0, 1.0)

    def image_scores(self, prelabels: pd.DataFrame, image_ids) -> pd.DataFrame:
        """risk = P(at least one pre-label box is wrong); NaN for images without pre-labels."""
        boxes = prelabels.assign(p_correct=self.box_correctness(prelabels))
        boxes["log_correct"] = np.log(boxes["p_correct"].clip(1e-9, 1.0))
        grouped = boxes.groupby("image_id")
        scores = pd.DataFrame(
            {
                "risk": 1.0 - np.exp(grouped["log_correct"].sum()),
                "mean_correct": grouped["p_correct"].mean(),
            }
        )
        return scores.reindex(pd.Index(list(image_ids), name="image_id")).reset_index()

    def routes(self, scores: pd.DataFrame) -> np.ndarray:
        risk = scores["risk"].to_numpy(np.float64)
        mean_correct = scores["mean_correct"].to_numpy(np.float64)
        accept = np.nan_to_num(risk, nan=np.inf) <= self.accept_threshold
        correction = np.nan_to_num(mean_correct, nan=-np.inf) >= self.correction_threshold
        return np.where(
            accept, ROUTE_ACCEPT, np.where(correction, ROUTE_CORRECTION, ROUTE_MANUAL)
        ).astype(object)


def tune_class_calibrated_baseline(
    baseline: ClassCalibratedConfidenceBaseline,
    scores: pd.DataFrame,
    targets: pd.DataFrame,
    limit: float,
    confidence_level: float,
    minimum_accepted: int = 0,
    guarantee: str = "per_image",
    catch_rate: float = 0.0,
) -> ClassCalibratedConfidenceBaseline:
    """Cheapest thresholds on validation under the quality constraint. Candidate thresholds are
    quantiles of the validation scores, so the grid follows the detector's confidence scale."""
    from dataclasses import replace

    risk = scores["risk"].dropna().to_numpy(np.float64)
    mean_correct = scores["mean_correct"].dropna().to_numpy(np.float64)
    accept_grid = [-np.inf]
    if len(risk):
        accept_grid += np.quantile(risk, [0.01, 0.02, 0.05, 0.1, 0.2, 0.3]).tolist()
    correction_grid = [np.inf]
    if len(mean_correct):
        correction_grid += np.quantile(mean_correct, np.linspace(0.0, 0.9, 10)).tolist()
    best, best_cost = baseline, np.inf
    for accept_threshold in accept_grid:
        for correction_threshold in correction_grid:
            candidate = replace(
                baseline,
                accept_threshold=float(accept_threshold),
                correction_threshold=float(correction_threshold),
            )
            routes = candidate.routes(scores)
            if not meets_quality_constraint(
                routes, targets, limit, confidence_level, minimum_accepted, guarantee, catch_rate
            ):
                continue
            cost = policy_outcome(routes, targets)["total_cost"]
            if cost < best_cost:
                best, best_cost = candidate, cost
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
    minimum_accepted: int = 0,
    guarantee: str = "per_image",
    catch_rate: float = 0.0,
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
            routes, targets, limit, confidence_level, minimum_accepted, guarantee, catch_rate
        ),
        "call_rate": call_rate,
    }


def add_gap_closed(
    results: pd.DataFrame,
    reference: str = "B2b_class_calibrated_confidence",
    oracle: str = "B11_oracle",
) -> pd.DataFrame:
    """gap_closed = (cost(reference) - cost(method)) / (cost(reference) - cost(oracle)): the share
    of the reference-to-oracle gap a method closes. Only for methods meeting the quality
    constraint (else a reckless ACCEPT could look good); NaN when the gap is empty."""
    totals = results.set_index("method")["total_cost"]
    results["gap_closed"] = np.nan
    if reference not in totals or oracle not in totals:
        return results
    gap = totals[reference] - totals[oracle]
    if gap <= 0:
        return results
    # the oracle is the reference point itself (on few images its bound may still be wide)
    valid = results["meets_quality_constraint"].astype(bool) | (results["method"] == oracle)
    results.loc[valid, "gap_closed"] = (totals[reference] - results.loc[valid, "total_cost"]) / gap
    return results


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
