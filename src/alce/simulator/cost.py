"""Cost simulator and three-branch oracle (PROJECT_PLAN §4.3, §4.4).

    C_c = scan + verify * N_P + add * N_add + delete * N_delete + resize * N_resize
          + relabel * N_relabel
    C_m = scan + add * N_G,   N_G = N_P - N_delete + N_add
    C_a = 0 (ACCEPT has no user action); evaluated with rework:
        C_a + bad * penalty * min(C_c, C_m),   penalty = false_acceptance_penalty_factor >= 1
    (with penalty 1 a wrong ACCEPT costs what the oracle pays, so always-ACCEPT would tie it)

Functions accept scalars or numpy arrays, and real-valued expected counts: predicted counts
are never rounded before costing. All values are simulated, never measured human time.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass

import numpy as np

from alce.configuration import load_configuration
from alce.data.schema import ROUTE_ACCEPT, ROUTE_CORRECTION, ROUTE_MANUAL

COST_FIELDS = ("scan", "verify", "add", "delete", "resize", "relabel")


@dataclass(frozen=True)
class CostProfile:
    name: str
    scan: float
    verify: float
    add: float
    delete: float
    resize: float
    relabel: float

    def __post_init__(self) -> None:
        values = np.asarray(list(self.weights().values()), dtype=np.float64)
        if not np.isfinite(values).all() or (values < 0).any():
            raise ValueError("cost weights must be finite and nonnegative")

    def weights(self) -> dict[str, float]:
        values = asdict(self)
        values.pop("name")
        return values

    @classmethod
    def from_mapping(cls, name: str, values: Mapping[str, float]) -> CostProfile:
        missing = set(COST_FIELDS) - set(values)
        if missing:
            raise ValueError(f"cost profile '{name}' misses {sorted(missing)}")
        return cls(name=name, **{field: float(values[field]) for field in COST_FIELDS})


def load_cost_profile(name: str | None = None) -> CostProfile:
    configuration = load_configuration("cost_profiles")
    name = name or configuration["default_profile"]
    if name not in configuration["profiles"]:
        raise KeyError(f"unknown cost profile '{name}'; have {sorted(configuration['profiles'])}")
    return CostProfile.from_mapping(name, configuration["profiles"][name])


def cost_profile_mismatch(profile_names, expected: str, source: str) -> str | None:
    """Message when `source` was made with another cost profile than `expected`, else None.
    Seconds of different profiles must not be mixed in one tuning or report."""
    found = sorted({str(name) for name in profile_names})
    if found == [expected]:
        return None
    return (
        f"{source} uses cost profile {', '.join(found) or 'none'} but the default is {expected}: "
        "run `alce build-targets` and `alce train-estimator` again (or set default_profile)"
    )


def nonnegative_counts(*counts):
    values = [np.asarray(count, dtype=np.float64) for count in counts]
    if any(not np.isfinite(value).all() or (value < 0).any() for value in values):
        raise ValueError("operation and object counts must be finite and nonnegative")
    return values


def correction_cost(profile: CostProfile, n_pred, n_add, n_delete, n_resize, n_relabel):
    n_pred, n_add, n_delete, n_resize, n_relabel = nonnegative_counts(
        n_pred, n_add, n_delete, n_resize, n_relabel
    )
    return (
        profile.scan
        + profile.verify * n_pred
        + profile.add * n_add
        + profile.delete * n_delete
        + profile.resize * n_resize
        + profile.relabel * n_relabel
    )


def ground_truth_count_from_operations(n_pred, n_add, n_delete):
    return np.asarray(n_pred, dtype=np.float64) - np.asarray(n_delete) + np.asarray(n_add)


def manual_cost(profile: CostProfile, n_gt):
    (count,) = nonnegative_counts(n_gt)
    return profile.scan + profile.add * count


def oracle_route(bad, cost_correction, cost_manual) -> np.ndarray:
    """ACCEPT without errors; else CORRECTION if strictly cheaper, ties go to MANUAL."""
    bad = np.asarray(bad, dtype=bool)
    cheaper_correction = np.asarray(cost_correction) < np.asarray(cost_manual)
    return np.where(
        ~bad, ROUTE_ACCEPT, np.where(cheaper_correction, ROUTE_CORRECTION, ROUTE_MANUAL)
    ).astype(object)


def load_false_acceptance_penalty() -> float:
    penalty = float(load_configuration("cost_profiles")["false_acceptance_penalty_factor"])
    if penalty < 1.0:
        raise ValueError("false_acceptance_penalty_factor must be >= 1")
    return penalty


def evaluated_route_cost(
    routes,
    bad,
    cost_correction,
    cost_manual,
    with_rework: bool = True,
    false_acceptance_penalty: float | None = None,
):
    """Cost of the chosen routes from GT targets (never from predicted costs).

    A wrong ACCEPT costs penalty x min(C_c, C_m) of rework when `with_rework`, else 0 (raw
    cost). penalty None = false_acceptance_penalty_factor of cost_profiles.yaml."""
    if false_acceptance_penalty is None:
        false_acceptance_penalty = load_false_acceptance_penalty()
    routes = np.asarray(routes, dtype=object)
    unknown = set(routes.tolist()) - {ROUTE_ACCEPT, ROUTE_CORRECTION, ROUTE_MANUAL}
    if unknown:
        raise ValueError(f"unknown routes {sorted(unknown)}")
    cost_correction = np.asarray(cost_correction, dtype=np.float64)
    cost_manual = np.asarray(cost_manual, dtype=np.float64)
    rework = (
        false_acceptance_penalty
        * np.asarray(bad, dtype=bool)
        * np.minimum(cost_correction, cost_manual)
    )
    accept_cost = rework if with_rework else np.zeros_like(cost_correction)
    return np.where(
        routes == ROUTE_ACCEPT,
        accept_cost,
        np.where(routes == ROUTE_CORRECTION, cost_correction, cost_manual),
    )
