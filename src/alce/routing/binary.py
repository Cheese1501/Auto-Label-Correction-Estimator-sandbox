"""V3 decisions from simulated costs. No annotation or external judge is required."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from alce.estimators.uncertainty import ConformalInterval

AI_ASSISTED = "AI_ASSISTED"
MANUAL = "MANUAL"
ROUTES = (AI_ASSISTED, MANUAL)
EXPERIMENT_VERSION = "v3"


def cost_route(assisted, manual) -> np.ndarray:
    assisted, manual = np.broadcast_arrays(
        np.asarray(assisted, dtype=float), np.asarray(manual, dtype=float)
    )
    if not (np.isfinite(assisted).all() and np.isfinite(manual).all()):
        raise ValueError("routing requires finite costs")
    if (assisted < 0).any() or (manual < 0).any():
        raise ValueError("routing requires nonnegative costs")
    return np.where(assisted < manual, AI_ASSISTED, MANUAL)


def uncertainty_status(low, high):
    low, high = np.asarray(low, dtype=float), np.asarray(high, dtype=float)
    return np.select(
        [~np.isfinite(low) | ~np.isfinite(high) | (low > high), low > 0, high < 0],
        ["unavailable", "assisted_advantage", "manual_advantage"],
        default="crosses_zero",
    )


@dataclass(frozen=True)
class BinaryRoutingPolicy:
    def decide(self, estimates: pd.DataFrame) -> pd.DataFrame:
        assisted, manual = estimates["cost_correction"], estimates["cost_manual"]
        routes = cost_route(assisted, manual)
        return pd.DataFrame(
            {
                "image_id": estimates["image_id"].to_numpy(),
                "route": routes,
                "reason": np.select(
                    [assisted < manual, assisted > manual],
                    ["ASSISTED_LOWER_COST", "MANUAL_LOWER_COST"],
                    default="EQUAL_COST_MANUAL",
                ),
            }
        )


def interval_for(estimates: pd.DataFrame, calibration: ConformalInterval) -> pd.DataFrame:
    result = estimates.copy()
    result["delta_low"], result["delta_high"] = calibration(
        result["delta_low_raw"], result["delta_high_raw"]
    )
    return result
