"""Three-branch cost-sensitive policy (PROJECT_PLAN §6.7).

ACCEPT only if enabled, not OOD, Q >= quality_minimum, p_bad <= bad_probability_maximum,
expected operations <= expected_operations_maximum (skipped when the estimator has no counts,
i.e. the direct baseline) and p_critical_miss <= critical_miss_probability_maximum (safety rule:
an image that may miss a pedestrian / rider is never accepted; a missing p_critical_miss blocks
ACCEPT). Otherwise CORRECTION if predicted C_m - C_c > margin, else MANUAL (a tie goes to
MANUAL). p_bad is never derived from 1 - Q.

Retake effort rules (both off by default, so policies locked before the effort head behave as
before): ACCEPT also needs predicted effort E <= effort_accept_maximum, and an image goes to
MANUAL whatever its predicted saving when E >= effort_manual_minimum (tau_manual). Keeping a
correct box always saves seconds, so many missed objects never make MANUAL cheaper on their own:
this is a declared workflow rule, and evaluate reports its cost. An estimator without an effort
head (E missing) skips both rules, like the expected-operations check of the direct baseline.

ACCEPT is also tied to the source of each estimate: base model or fused with Jev (column
`fused`). `calibrate` checks the one-sided upper bound of the false acceptance rate for each
source separately on the calibration split, and `locked_routing_policy` keeps ACCEPT on only
for the sources that passed. A failed Jev call (base fallback) or the API (base model only)
therefore never relies on a bound measured on fused estimates, and nothing is accepted before
calibration.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace

import numpy as np
import pandas as pd
from scipy.stats import beta

from alce.configuration import load_configuration
from alce.data.schema import ROUTE_ACCEPT, ROUTE_CORRECTION, ROUTE_MANUAL

REASON_ACCEPT = "LOW_PREDICTED_RISK"
REASON_POSITIVE_SAVING = "POSITIVE_EXPECTED_SAVING"
REASON_MANUAL_CHEAPER = "MANUAL_NOT_MORE_EXPENSIVE"
REASON_HIGH_EFFORT = "HIGH_PREDICTED_EFFORT"


def optional_limit(value) -> float:
    """A YAML limit where null means no limit."""
    return float("inf") if value is None else float(value)


@dataclass(frozen=True)
class RoutingPolicy:
    accept_enabled: bool = True
    quality_minimum: float = 0.95
    bad_probability_maximum: float = 0.01
    expected_operations_maximum: float = float("inf")
    critical_miss_probability_maximum: float = 0.1
    ood_threshold: float = float("inf")
    accept_base_estimates: bool = True
    accept_fused_estimates: bool = True
    correction_margin: float = 0.0
    effort_accept_maximum: float = float("inf")
    effort_manual_minimum: float = float("inf")

    @classmethod
    def from_configuration(cls, ood_threshold: float = float("inf")) -> RoutingPolicy:
        values = load_configuration("routing")
        accept = values["accept"]
        return cls(
            accept_enabled=bool(accept["enabled"]),
            quality_minimum=float(accept["quality_minimum"]),
            bad_probability_maximum=float(accept["bad_probability_maximum"]),
            expected_operations_maximum=optional_limit(accept["expected_operations_maximum"]),
            critical_miss_probability_maximum=float(accept["critical_miss_probability_maximum"]),
            ood_threshold=ood_threshold,
            correction_margin=float(values["correction_margin"]),
            effort_accept_maximum=optional_limit(accept.get("effort_maximum")),
            effort_manual_minimum=optional_limit(values.get("manual_effort_minimum")),
        )

    def with_changes(self, **changes) -> RoutingPolicy:
        return replace(self, **changes)

    def to_dict(self) -> dict:
        return asdict(self)

    def accept_mask(self, estimates: pd.DataFrame) -> np.ndarray:
        if not self.accept_enabled:
            return np.zeros(len(estimates), dtype=bool)
        if "fused" in estimates:
            fused = estimates["fused"].to_numpy(bool)
        else:
            fused = np.zeros(len(estimates), dtype=bool)
        source_allowed = np.where(fused, self.accept_fused_estimates, self.accept_base_estimates)
        operations = estimates["expected_operations"].to_numpy(np.float64)
        operations_ok = np.isnan(operations) | (operations <= self.expected_operations_maximum)
        effort = self._effort(estimates)
        effort_ok = np.isnan(effort) | (effort <= self.effort_accept_maximum)
        if "p_critical_miss" in estimates:
            critical_miss = estimates["p_critical_miss"].to_numpy(np.float64)
        else:
            critical_miss = np.full(len(estimates), np.nan)
        return (
            source_allowed
            & (critical_miss <= self.critical_miss_probability_maximum)
            & (estimates["ood_score"].to_numpy() <= self.ood_threshold)
            & (estimates["quality"].to_numpy() >= self.quality_minimum)
            & (estimates["p_bad"].to_numpy() <= self.bad_probability_maximum)
            & operations_ok
            & effort_ok
        )

    @staticmethod
    def _effort(estimates: pd.DataFrame) -> np.ndarray:
        if "effort" not in estimates:
            return np.full(len(estimates), np.nan)
        return estimates["effort"].to_numpy(np.float64)

    def decide(self, estimates: pd.DataFrame) -> pd.DataFrame:
        """estimates: quality, p_bad, expected_operations, ood_score, cost_correction,
        cost_manual. Returns image_id, route, reason."""
        accept = self.accept_mask(estimates)
        saving = estimates["cost_manual"].to_numpy() - estimates["cost_correction"].to_numpy()
        effort = self._effort(estimates)
        high_effort = ~accept & ~np.isnan(effort) & (effort >= self.effort_manual_minimum)
        correction = ~high_effort & (saving > self.correction_margin)
        routes = np.where(
            accept, ROUTE_ACCEPT, np.where(correction, ROUTE_CORRECTION, ROUTE_MANUAL)
        )
        reasons = np.where(
            accept,
            REASON_ACCEPT,
            np.where(
                correction,
                REASON_POSITIVE_SAVING,
                np.where(high_effort, REASON_HIGH_EFFORT, REASON_MANUAL_CHEAPER),
            ),
        )
        return pd.DataFrame(
            {"image_id": estimates["image_id"].to_numpy(), "route": routes, "reason": reasons}
        )


ESTIMATE_SOURCES = ("base", "fused")


def locked_routing_policy(locked: dict) -> RoutingPolicy:
    """The policy of locked_policy.json with ACCEPT limited to the estimate sources whose
    false acceptance bound `calibrate` accepted. No check (not calibrated yet) = no ACCEPT."""
    checks = locked.get("accept_checks") or {}

    def kept(source: str) -> bool:
        return bool((checks.get(source) or {}).get("accept_kept", False))

    policy = RoutingPolicy(**locked["policy"])
    return policy.with_changes(
        accept_base_estimates=policy.accept_base_estimates and kept("base"),
        accept_fused_estimates=policy.accept_fused_estimates and kept("fused"),
    )


def false_acceptance_upper_bound(
    accepted_bad_count: int, accepted_count: int, confidence_level: float
) -> float:
    """One-sided Clopper-Pearson upper bound of P(bad | ACCEPT); 1.0 when nothing accepted."""
    if accepted_count == 0:
        return 1.0
    if accepted_bad_count >= accepted_count:
        return 1.0
    return float(
        beta.ppf(confidence_level, accepted_bad_count + 1, accepted_count - accepted_bad_count)
    )


def accept_risk_check(
    routes, bad, limit: float, confidence_level: float, minimum_accepted: int
) -> dict:
    """Decide whether ACCEPT may stay on, from routes and GT `bad` on an independent set."""
    routes = np.asarray(routes, dtype=object)
    accepted = routes == ROUTE_ACCEPT
    accepted_count = int(accepted.sum())
    accepted_bad = int((np.asarray(bad, dtype=bool) & accepted).sum())
    upper = false_acceptance_upper_bound(accepted_bad, accepted_count, confidence_level)
    keep = accepted_count >= minimum_accepted and upper <= limit
    return {
        "accepted_count": accepted_count,
        "accepted_bad_count": accepted_bad,
        "false_acceptance_rate": accepted_bad / accepted_count if accepted_count else None,
        "upper_bound": upper,
        "confidence_level": confidence_level,
        "limit": limit,
        "accept_kept": bool(keep),
    }
