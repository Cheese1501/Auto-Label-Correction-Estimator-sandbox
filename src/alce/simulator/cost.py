"""Cost simulator and three-branch oracle (PROJECT_PLAN §4.3, §4.4).

    C_c = scan + verify * N_P + add * N_add + delete * N_delete + resize * N_resize
          + relabel * N_relabel
    C_m = scan + add * N_G,   N_G = N_P - N_delete + N_add
    ACCEPT = quick review (retake 2026-12-14): a person glances at the pre-labels and either
    confirms them or sends the image to correction.
        C_a = image_seconds + box_seconds * N_P            (quick_review in cost_profiles.yaml)
    evaluated with what happens to an image that is `bad` (a severe error or a missed person):
        C_a + bad * min(C_c, C_m) * (catch_rate + (1 - catch_rate) * penalty)
    the glance catches the error with probability catch_rate and the image is then fixed now;
    otherwise the error escapes and is fixed later at penalty x the cost (penalty =
    false_acceptance_penalty_factor >= 1). With C_a = 0 and catch_rate = 0 this is the earlier
    "no user action" ACCEPT (with penalty 1 always-ACCEPT would then tie the oracle).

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


@dataclass(frozen=True)
class QuickReview:
    """The ACCEPT branch as a quick review (assumptions until the timing pilot measures them)."""

    image_seconds: float = 0.0
    box_seconds: float = 0.0
    catch_rate: float = 0.0

    def __post_init__(self) -> None:
        if min(self.image_seconds, self.box_seconds) < 0:
            raise ValueError("quick review seconds must be nonnegative")
        if not 0.0 <= self.catch_rate <= 1.0:
            raise ValueError("quick review catch_rate must be within [0, 1]")

    def cost(self, n_pred):
        (count,) = nonnegative_counts(n_pred)
        return self.image_seconds + self.box_seconds * count


def load_quick_review() -> QuickReview:
    values = load_configuration("cost_profiles").get("quick_review") or {}
    return QuickReview(
        image_seconds=float(values.get("image_seconds", 0.0)),
        box_seconds=float(values.get("box_seconds", 0.0)),
        catch_rate=float(values.get("catch_rate", 0.0)),
    )


def oracle_route(bad, cost_correction, cost_manual, cost_accept=0.0) -> np.ndarray:
    """ACCEPT for an image without errors when the quick review is not dearer than fixing it
    (always with cost_accept 0); else CORRECTION if strictly cheaper, ties go to MANUAL."""
    bad = np.asarray(bad, dtype=bool)
    cost_correction = np.asarray(cost_correction, dtype=np.float64)
    cost_manual = np.asarray(cost_manual, dtype=np.float64)
    accept = ~bad & (np.asarray(cost_accept) <= np.minimum(cost_correction, cost_manual))
    cheaper_correction = cost_correction < cost_manual
    return np.where(
        accept, ROUTE_ACCEPT, np.where(cheaper_correction, ROUTE_CORRECTION, ROUTE_MANUAL)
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
    cost_accept=0.0,
    catch_rate: float = 0.0,
):
    """Cost of the chosen routes from GT targets (never from predicted costs).

    ACCEPT costs the quick review `cost_accept`; on a bad image the review catches the error
    with probability `catch_rate` (fixed now at min(C_c, C_m)), else it escapes and costs
    penalty x min(C_c, C_m) of rework when `with_rework` (dropped from the raw cost). penalty
    None = false_acceptance_penalty_factor of cost_profiles.yaml. The defaults (cost_accept 0,
    catch_rate 0) are the earlier ACCEPT without any user action."""
    if false_acceptance_penalty is None:
        false_acceptance_penalty = load_false_acceptance_penalty()
    routes = np.asarray(routes, dtype=object)
    unknown = set(routes.tolist()) - {ROUTE_ACCEPT, ROUTE_CORRECTION, ROUTE_MANUAL}
    if unknown:
        raise ValueError(f"unknown routes {sorted(unknown)}")
    cost_correction = np.asarray(cost_correction, dtype=np.float64)
    cost_manual = np.asarray(cost_manual, dtype=np.float64)
    if not 0.0 <= catch_rate <= 1.0:
        raise ValueError("catch_rate must be within [0, 1]")
    fix_cost = np.asarray(bad, dtype=bool) * np.minimum(cost_correction, cost_manual)
    caught = catch_rate * fix_cost
    escaped = (1.0 - catch_rate) * false_acceptance_penalty * fix_cost
    accept_cost = np.asarray(cost_accept, dtype=np.float64) + caught
    if with_rework:
        accept_cost = accept_cost + escaped
    accept_cost = np.broadcast_to(accept_cost, cost_correction.shape)
    return np.where(
        routes == ROUTE_ACCEPT,
        accept_cost,
        np.where(routes == ROUTE_CORRECTION, cost_correction, cost_manual),
    )
