"""Retake effort index: how much of drawing the image from scratch the correction costs.

    W_err = add * sum_ADD w + delete * sum_DELETE w + resize * sum_RESIZE w
            + relabel * sum_RELABEL w                    (w = severity weight of each error)
    R     = scan if N_add / N_GT > recheck_missing_fraction
                  or (N_relabel_cross / N_GT > recheck_relabel_fraction
                      and N_GT >= recheck_relabel_minimum_objects) else 0
                                                         (re-check the whole image)

N_relabel_cross counts wrong classes outside one similar class group (car -> pedestrian, not
car -> truck): when most boxes carry such a class the annotator stops trusting the pre-label
and re-checks the whole image, as when most objects are missed. With one or two objects there
is no "whole image" to re-check beyond the boxes themselves, hence the minimum object count.
Both fractions and the minimum are assumptions.
    S     = scan + add * sum_GT w                        (weighted from-scratch cost)
    E     = min(1, (W_err + R) / S)

Unlike the old C_c, the numerator has no scan and no verify-per-box term, which grow with the
number of objects: a perfect pre-label gives E = 0 whatever the object count, and an empty
pre-label (every object missed) gives E = 1 exactly, whatever the weights. Levels: Low for
E <= low_maximum, Medium for E <= medium_maximum, else High; a critical miss is at least
`critical_miss_minimum_level`. All values are simulated from GT, never measured human time.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from alce.configuration import load_configuration
from alce.data.schema import EFFORT_LEVELS
from alce.matching.taxonomy import WeightedErrors
from alce.simulator.cost import CostProfile, load_cost_profile, nonnegative_counts


@dataclass(frozen=True)
class EffortParameters:
    profile: CostProfile
    recheck_missing_fraction: float = 0.5
    recheck_relabel_fraction: float = 0.5
    recheck_relabel_minimum_objects: int = 3
    low_maximum: float = 0.2
    medium_maximum: float = 0.5
    critical_miss_minimum_level: str = "Medium"

    def __post_init__(self):
        if not 0.0 <= self.recheck_missing_fraction <= 1.0:
            raise ValueError("recheck_missing_fraction must be in [0, 1]")
        if not 0.0 <= self.recheck_relabel_fraction <= 1.0:
            raise ValueError("recheck_relabel_fraction must be in [0, 1]")
        if self.recheck_relabel_minimum_objects < 1:
            raise ValueError("recheck_relabel_minimum_objects must be at least 1")
        if not 0.0 < self.low_maximum < self.medium_maximum < 1.0:
            raise ValueError("effort thresholds must satisfy 0 < low_maximum < medium_maximum < 1")
        if self.critical_miss_minimum_level not in EFFORT_LEVELS:
            raise ValueError(f"critical_miss_minimum_level must be one of {EFFORT_LEVELS}")
        if self.profile.add <= 0 or self.profile.scan <= 0:
            raise ValueError("effort needs positive scan and add seconds")

    @classmethod
    def from_configuration(cls, profile_name: str | None = None) -> EffortParameters:
        values = load_configuration("cost_profiles")["effort"]
        return cls(
            profile=load_cost_profile(profile_name or values["profile"]),
            recheck_missing_fraction=float(values["recheck_missing_fraction"]),
            recheck_relabel_fraction=float(values["recheck_relabel_fraction"]),
            recheck_relabel_minimum_objects=int(values["recheck_relabel_minimum_objects"]),
            low_maximum=float(values["low_maximum"]),
            medium_maximum=float(values["medium_maximum"]),
            critical_miss_minimum_level=str(values["critical_miss_minimum_level"]),
        )


def weighted_error_seconds(
    profile: CostProfile, weighted_add, weighted_delete, weighted_resize, weighted_relabel
):
    weighted_add, weighted_delete, weighted_resize, weighted_relabel = nonnegative_counts(
        weighted_add, weighted_delete, weighted_resize, weighted_relabel
    )
    return (
        profile.add * weighted_add
        + profile.delete * weighted_delete
        + profile.resize * weighted_resize
        + profile.relabel * weighted_relabel
    )


def recheck_seconds(parameters: EffortParameters, n_add, n_gt, n_relabel_cross=0):
    """One extra whole-image scan when most objects are missed, or carry a wrong class in an
    image with at least `recheck_relabel_minimum_objects` objects."""
    n_add, n_gt, n_relabel_cross = nonnegative_counts(n_add, n_gt, n_relabel_cross)
    has_objects = n_gt > 0
    missing_fraction = np.divide(n_add, n_gt, out=np.zeros_like(n_add), where=has_objects)
    relabel_fraction = np.divide(
        n_relabel_cross, n_gt, out=np.zeros_like(n_relabel_cross), where=has_objects
    )
    mostly_relabeled = (relabel_fraction > parameters.recheck_relabel_fraction) & (
        n_gt >= parameters.recheck_relabel_minimum_objects
    )
    recheck = (missing_fraction > parameters.recheck_missing_fraction) | mostly_relabeled
    return np.where(recheck, parameters.profile.scan, 0.0)


def scratch_seconds(profile: CostProfile, weighted_ground_truth):
    (weighted_ground_truth,) = nonnegative_counts(weighted_ground_truth)
    return profile.scan + profile.add * weighted_ground_truth


def effort_index(error_seconds, recheck, scratch):
    error_seconds, recheck, scratch = nonnegative_counts(error_seconds, recheck, scratch)
    if (scratch <= 0).any():
        raise ValueError("from-scratch seconds must be positive")
    return np.minimum(1.0, (error_seconds + recheck) / scratch)


def effort_level(effort, critical_miss, parameters: EffortParameters) -> np.ndarray:
    """Low / Medium / High from E; a critical miss lifts the level to the configured minimum."""
    effort = np.asarray(effort, dtype=np.float64)
    if not np.isfinite(effort).all() or ((effort < 0) | (effort > 1)).any():
        raise ValueError("effort must be in [0, 1]")
    rank = np.where(
        effort <= parameters.low_maximum, 0, np.where(effort <= parameters.medium_maximum, 1, 2)
    )
    minimum_rank = EFFORT_LEVELS.index(parameters.critical_miss_minimum_level)
    rank = np.where(np.asarray(critical_miss, dtype=bool), np.maximum(rank, minimum_rank), rank)
    return np.asarray(EFFORT_LEVELS, dtype=object)[rank]


def predicted_effort_level(
    predicted_effort,
    p_critical_miss,
    parameters: EffortParameters,
    critical_miss_probability_maximum: float,
    decision_cuts: tuple[float, float] | None = None,
) -> np.ndarray:
    """Level of a predicted E, without GT: the target level rule with the observed critical miss
    replaced by p_critical_miss above the policy's safety threshold. A missing probability counts
    as a possible critical miss, as the policy blocks ACCEPT without it.

    decision_cuts (low_maximum, medium_maximum) replace the target thresholds on the predicted
    scale: a regression shrinks its predictions toward the mean, so cuts of the definition
    (0.2 / 0.5) put almost every image in Medium. They are chosen on estimator_val
    (tune_effort_level_cuts) and locked with the policy; the target levels never change."""
    if not 0.0 <= critical_miss_probability_maximum <= 1.0:
        raise ValueError("critical_miss_probability_maximum must be in [0, 1]")
    predicted_effort = np.clip(np.asarray(predicted_effort, dtype=np.float64), 0.0, 1.0)
    if not np.isfinite(predicted_effort).all():
        raise ValueError("predicted effort must be finite")
    if decision_cuts is not None:
        low_maximum, medium_maximum = (float(cut) for cut in decision_cuts)
        parameters = replace(parameters, low_maximum=low_maximum, medium_maximum=medium_maximum)
    probability = np.asarray(p_critical_miss, dtype=np.float64)
    possible_miss = ~(probability <= critical_miss_probability_maximum)  # NaN -> True
    return effort_level(predicted_effort, possible_miss, parameters)


def tune_effort_level_cuts(
    observed_levels,
    predicted_effort,
    p_critical_miss,
    parameters: EffortParameters,
    critical_miss_probability_maximum: float,
    low_cut_grid,
    medium_cut_grid,
) -> dict:
    """Decision cuts on predicted E that maximise the quadratic weighted kappa with the observed
    levels (validation rows only). Ties keep the lowest cuts, which send fewer images to Low."""
    from sklearn.metrics import cohen_kappa_score

    order = {level: rank for rank, level in enumerate(EFFORT_LEVELS)}
    observed = np.array([order[str(level)] for level in observed_levels])
    best = None
    for low_cut in sorted(float(value) for value in low_cut_grid):
        for medium_cut in sorted(float(value) for value in medium_cut_grid):
            if not 0.0 < low_cut < medium_cut < 1.0:
                continue
            levels = predicted_effort_level(
                predicted_effort, p_critical_miss, parameters,
                critical_miss_probability_maximum, (low_cut, medium_cut),
            )  # fmt: skip
            predicted = np.array([order[level] for level in levels])
            kappa = float(cohen_kappa_score(observed, predicted, weights="quadratic"))
            if best is None or kappa > best["quadratic_weighted_kappa"] + 1e-12:
                best = {
                    "low_maximum": low_cut,
                    "medium_maximum": medium_cut,
                    "quadratic_weighted_kappa": kappa,
                }
    if best is None:
        raise ValueError("no valid pair of effort cuts in the grids")
    return best


@dataclass(frozen=True)
class ImageEffort:
    weighted_error_seconds: float
    recheck_seconds: float
    scratch_seconds: float
    effort: float
    effort_level: str


def image_effort(
    weighted: WeightedErrors,
    n_add: int,
    n_gt: int,
    critical_miss: bool,
    parameters: EffortParameters,
    n_relabel: int = 0,
) -> ImageEffort:
    """E for one image; `n_relabel` counts every RELABEL, the similar-class ones are dropped."""
    profile = parameters.profile
    error_seconds = float(
        weighted_error_seconds(
            profile,
            weighted.weighted_add,
            weighted.weighted_delete,
            weighted.weighted_resize,
            weighted.weighted_relabel,
        )
    )
    n_relabel_cross = max(0, n_relabel - weighted.n_relabel_similar)
    recheck = float(recheck_seconds(parameters, n_add, n_gt, n_relabel_cross))
    scratch = float(scratch_seconds(profile, weighted.weighted_ground_truth))
    effort = float(effort_index(error_seconds, recheck, scratch))
    level = str(np.asarray(effort_level(effort, critical_miss, parameters)).reshape(-1)[0])
    return ImageEffort(error_seconds, recheck, scratch, effort, level)
