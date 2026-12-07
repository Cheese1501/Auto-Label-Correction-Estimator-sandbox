"""Consistency of expected operation counts (PROJECT_PLAN §6.4).

Counts stay real-valued expectations (never rounded before costing):
  0 <= delete <= N_pred
  0 <= resize, relabel <= expected matched = N_pred - delete
  add >= 0
Manual count follows the identity N_G = N_pred - delete + add; no separate head.
"""

from __future__ import annotations

import numpy as np

from alce.data.schema import OPERATION_NAMES


def enforce_count_consistency(counts: dict[str, np.ndarray], n_pred) -> dict[str, np.ndarray]:
    missing = set(OPERATION_NAMES) - set(counts)
    if missing:
        raise ValueError(f"missing counts {sorted(missing)}")
    n_pred = np.asarray(n_pred, dtype=np.float64)
    delete = np.clip(np.asarray(counts["delete"], np.float64), 0.0, n_pred)
    expected_matched = n_pred - delete
    return {
        "add": np.clip(np.asarray(counts["add"], np.float64), 0.0, None),
        "delete": delete,
        "resize": np.clip(np.asarray(counts["resize"], np.float64), 0.0, expected_matched),
        "relabel": np.clip(np.asarray(counts["relabel"], np.float64), 0.0, expected_matched),
    }


def expected_operations(counts: dict[str, np.ndarray]) -> np.ndarray:
    return sum(np.asarray(counts[name], np.float64) for name in OPERATION_NAMES)
