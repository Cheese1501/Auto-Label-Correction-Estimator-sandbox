"""Gate: should this image be sent to Jev? (PROJECT_PLAN §6.5)

MVP rule gate: call when the raw (uncalibrated, so fixed once the gate is locked) delta
quantile interval contains 0 (route between CORRECTION and MANUAL is
uncertain), when p_bad is near the ACCEPT threshold, or when the OOD score is high. Candidates
are ranked by how many of these signals fire, then by interval width, and capped by the call
rate and the batch budget. A random gate with the same call rate is the ablation control.
Nothing assumes every uncertain image benefits from Jev: the gate is tuned on validation.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from alce.configuration import load_configuration


@dataclass(frozen=True)
class RuleGate:
    call_when_interval_contains_zero: bool = True
    bad_probability_low: float = 0.002
    bad_probability_high: float = 0.05
    ood_threshold: float = float("inf")
    maximum_call_rate: float = 0.3
    batch_call_budget: int | None = None

    @classmethod
    def from_configuration(cls, ood_threshold: float = float("inf")) -> RuleGate:
        gate = load_configuration("routing")["gate"]
        low, high = gate["bad_probability_band"]
        return cls(
            call_when_interval_contains_zero=bool(gate["call_when_interval_contains_zero"]),
            bad_probability_low=float(low),
            bad_probability_high=float(high),
            ood_threshold=ood_threshold,
            maximum_call_rate=float(gate["maximum_call_rate"]),
            batch_call_budget=int(gate["batch_call_budget"]),
        )

    def to_dict(self) -> dict:
        return asdict(self)

    def signal_count(self, estimates: pd.DataFrame) -> np.ndarray:
        low = estimates["delta_low_raw"].to_numpy(np.float64)
        high = estimates["delta_high_raw"].to_numpy(np.float64)
        contains_zero = (low <= 0) & (high >= 0)
        if not self.call_when_interval_contains_zero:
            contains_zero = np.zeros(len(estimates), dtype=bool)
        p_bad = estimates["p_bad"].to_numpy(np.float64)
        near_accept = (p_bad >= self.bad_probability_low) & (p_bad <= self.bad_probability_high)
        unusual = estimates["ood_score"].to_numpy(np.float64) > self.ood_threshold
        return contains_zero.astype(int) + near_accept.astype(int) + unusual.astype(int)

    def select(self, estimates: pd.DataFrame) -> np.ndarray:
        """Boolean mask of images to send, respecting call rate and budget."""
        signals = self.signal_count(estimates)
        width = np.nan_to_num(
            estimates["delta_high_raw"].to_numpy(np.float64)
            - estimates["delta_low_raw"].to_numpy(np.float64),
            nan=0.0,
            posinf=1e12,
        )
        capacity = int(np.floor(self.maximum_call_rate * len(estimates)))
        if self.batch_call_budget is not None:
            capacity = min(capacity, self.batch_call_budget)
        order = np.lexsort((-width, -signals))  # most signals first, then widest interval
        chosen = [index for index in order[:capacity] if signals[index] > 0]
        mask = np.zeros(len(estimates), dtype=bool)
        mask[chosen] = True
        return mask


def random_gate(image_count: int, call_rate: float, seed: int) -> np.ndarray:
    """Ablation control: same call rate, images chosen at random."""
    random_generator = np.random.default_rng(seed)
    mask = np.zeros(image_count, dtype=bool)
    chosen = random_generator.choice(image_count, size=int(call_rate * image_count), replace=False)
    mask[chosen] = True
    return mask
