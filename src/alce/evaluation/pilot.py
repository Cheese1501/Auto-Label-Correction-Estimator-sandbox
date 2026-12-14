"""Small timing pilot: choose the images, then fit per-operation seconds from the timed log.

Plan (`pilot_plan`): images from a non-test split, stratified by the locked policy's route and
risk so the pilot sees easy, mixed and hard images. Each image gets one task:
- `correction`: fix the pre-labels (times C_c),
- `manual`: draw from scratch (times C_m),
- `quick_review`: glance and answer "OK" or "needs fixing" (times C_a; on bad images it also
  measures the catch rate). Bad images are over-sampled into quick review so the catch rate
  has enough cases. Tasks rotate over annotators so no one does only one kind.
The plan reads targets offline (as build-controlled-sets does) to stratify and to over-sample
bad images; it never runs on final_test.

Log (`fit_pilot_seconds`): one row per timed task with image_id, annotator, task, seconds and,
for quick review, flagged (1 = the reviewer sent the image to correction). Operation counts
come from the targets. The fit is a non-negative least squares on all correction and manual
rows together (shared `add`), with one offset per annotator (centred on zero) so a slow or
fast person does not bias the weights; the quick-review rows give image_seconds and
box_seconds. Intervals: bootstrap over images.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from scipy.optimize import nnls

from alce.evaluation.slices import wilson_interval
from alce.simulator.cost import COST_FIELDS

TASKS = ("correction", "manual", "quick_review")
LOG_COLUMNS = ("image_id", "annotator", "task", "seconds")


def pilot_plan(
    decisions: pd.DataFrame,
    targets: pd.DataFrame,
    image_count: int,
    annotators: Sequence[str],
    task_shares: dict[str, float],
    bad_share_in_quick_review: float = 0.5,
    seed: int = 0,
) -> pd.DataFrame:
    """Pilot images and their task. `decisions` (image_id, route, p_bad) and `targets`
    (image_id, bad) cover the same candidate images."""
    if set(task_shares) - set(TASKS):
        raise ValueError(f"unknown tasks {set(task_shares) - set(TASKS)}")
    if not annotators:
        raise ValueError("at least one annotator is needed")
    random_generator = np.random.default_rng(seed)
    frame = decisions[["image_id", "route", "p_bad"]].merge(
        targets[["image_id", "bad"]], on="image_id", how="inner"
    )
    if image_count > len(frame):
        raise ValueError(f"{image_count} pilot images asked, {len(frame)} candidates")
    frame["risk_tercile"] = pd.qcut(
        frame["p_bad"].rank(method="first"), 3, labels=["low", "middle", "high"]
    ).astype(str)
    total_share = sum(task_shares.values())
    counts = {
        task: int(round(image_count * share / total_share)) for task, share in task_shares.items()
    }
    counts[max(counts, key=counts.get)] += image_count - sum(counts.values())

    chosen = []
    available = frame.copy()
    quick = counts.get("quick_review", 0)
    if quick:
        bad_wanted = int(round(quick * bad_share_in_quick_review))
        bad_pool = available[available["bad"] == 1]
        good_pool = available[available["bad"] == 0]
        bad_pick = bad_pool.sample(min(bad_wanted, len(bad_pool)), random_state=seed)
        good_pick = good_pool.sample(min(quick - len(bad_pick), len(good_pool)), random_state=seed)
        picked = pd.concat([bad_pick, good_pick]).assign(task="quick_review")
        chosen.append(picked)
        available = available[~available["image_id"].isin(picked["image_id"])]
    for task in ("correction", "manual"):
        if not counts.get(task):
            continue
        # stratified by route and risk tercile, proportional to the candidates
        # (a loop, not groupby.apply, which drops the grouping columns in recent pandas)
        fraction = counts[task] / len(available)
        picked = pd.concat(
            members.sample(int(np.ceil(len(members) * fraction)), random_state=seed)
            for _, members in available.groupby(["route", "risk_tercile"])
        )
        picked = picked.sample(min(counts[task], len(picked)), random_state=seed)
        chosen.append(picked.assign(task=task))
        available = available[~available["image_id"].isin(picked["image_id"])]
    plan = pd.concat(chosen, ignore_index=True)
    plan = plan.iloc[random_generator.permutation(len(plan))].reset_index(drop=True)
    plan["annotator"] = [annotators[index % len(annotators)] for index in range(len(plan))]
    plan["order"] = plan.groupby("annotator").cumcount() + 1
    return plan[["annotator", "order", "image_id", "task", "route", "risk_tercile"]]


def _design(rows: pd.DataFrame) -> np.ndarray:
    """Columns = COST_FIELDS. Correction: scan + verify N_P + operations; manual: scan + add N_G."""
    is_correction = (rows["task"] == "correction").to_numpy(float)
    is_manual = 1.0 - is_correction
    return np.column_stack(
        [
            np.ones(len(rows)),
            is_correction * rows["n_pred"].to_numpy(float),
            is_correction * rows["n_add"].to_numpy(float)
            + is_manual * rows["n_gt"].to_numpy(float),
            is_correction * rows["n_delete"].to_numpy(float),
            is_correction * rows["n_resize"].to_numpy(float),
            is_correction * rows["n_relabel"].to_numpy(float),
        ]
    )


def _fit_with_annotator_offsets(rows: pd.DataFrame, iterations: int = 20) -> np.ndarray:
    """Non-negative weights; annotator offsets (mean residual per annotator, centred) are
    removed from the seconds and the fit repeated."""
    design = _design(rows)
    seconds = rows["seconds"].to_numpy(float)
    annotators = rows["annotator"].to_numpy(object)
    offsets = np.zeros(len(rows))
    weights = np.zeros(design.shape[1])
    for _ in range(iterations):
        weights, _ = nnls(design, seconds - offsets)
        residuals = pd.Series(seconds - design @ weights)
        by_annotator = residuals.groupby(annotators).mean()
        by_annotator -= by_annotator.mean()
        offsets = by_annotator.reindex(annotators).to_numpy(float)
    return weights


def _fit_quick_review(rows: pd.DataFrame) -> tuple[float, float]:
    design = np.column_stack([np.ones(len(rows)), rows["n_pred"].to_numpy(float)])
    weights, _ = nnls(design, rows["seconds"].to_numpy(float))
    return float(weights[0]), float(weights[1])


def fit_pilot_seconds(
    log: pd.DataFrame, targets: pd.DataFrame, resamples: int = 1000, seed: int = 0
) -> dict:
    """Per-operation seconds, quick-review cost and catch rate from the timed pilot log."""
    missing = set(LOG_COLUMNS) - set(log.columns)
    if missing:
        raise ValueError(f"pilot log misses columns {sorted(missing)}")
    unknown = set(log["task"]) - set(TASKS)
    if unknown:
        raise ValueError(f"unknown tasks in the pilot log: {sorted(unknown)}")
    columns = ["image_id", "n_pred", "n_gt", "n_add", "n_delete", "n_resize", "n_relabel", "bad"]
    rows = log.merge(targets[columns], on="image_id", how="left", validate="many_to_one")
    if rows["n_pred"].isna().any():
        raise ValueError("pilot log has images without targets")
    result: dict = {"tasks": rows["task"].value_counts().to_dict()}
    random_generator = np.random.default_rng(seed)

    timed = rows[rows["task"].isin(["correction", "manual"])].reset_index(drop=True)
    if len(timed) >= len(COST_FIELDS) and (timed["task"] == "correction").any():
        weights = _fit_with_annotator_offsets(timed)
        positions = list(timed.groupby("image_id").indices.values())
        draws = []
        for _ in range(resamples):
            picked = random_generator.integers(0, len(positions), size=len(positions))
            sample = timed.iloc[np.concatenate([positions[index] for index in picked])]
            draws.append(_fit_with_annotator_offsets(sample.reset_index(drop=True), 5))
        draws = np.array(draws)
        result["operation_seconds"] = {
            field: {
                "estimate": float(weights[index]),
                "lower": float(np.quantile(draws[:, index], 0.025)),
                "upper": float(np.quantile(draws[:, index], 0.975)),
            }
            for index, field in enumerate(COST_FIELDS)
        }

    review = rows[rows["task"] == "quick_review"].reset_index(drop=True)
    if len(review) >= 2:
        image_seconds, box_seconds = _fit_quick_review(review)
        result["quick_review"] = {"image_seconds": image_seconds, "box_seconds": box_seconds}
        if "flagged" in review and (review["bad"] == 1).any():
            bad_rows = review[review["bad"] == 1]
            caught = int(bad_rows["flagged"].astype(int).sum())
            low, high = wilson_interval(caught, len(bad_rows))
            result["quick_review"] |= {
                "catch_rate": caught / len(bad_rows),
                "catch_rate_lower": low,
                "catch_rate_upper": high,
                "bad_images_reviewed": len(bad_rows),
            }
            good_rows = review[review["bad"] == 0]
            if len(good_rows):
                result["quick_review"]["false_flag_rate"] = float(
                    good_rows["flagged"].astype(int).mean()
                )
    return result


def cost_profile_snippet(fit: dict, profile_name: str = "pilot_measured") -> str:
    """YAML lines to paste into configs/cost_profiles.yaml (reviewed by the team lead)."""
    lines = [
        "# from alce fit-pilot-seconds (measured seconds; 95% bootstrap intervals in the json)"
    ]
    if "operation_seconds" in fit:
        values = ", ".join(
            f"{field}: {fit['operation_seconds'][field]['estimate']:.2f}" for field in COST_FIELDS
        )
        lines.append(f"profiles:\n  {profile_name}: {{{values}}}")
    if "quick_review" in fit:
        review = fit["quick_review"]
        lines.append("quick_review:")
        lines.append(f"  image_seconds: {review['image_seconds']:.2f}")
        lines.append(f"  box_seconds: {review['box_seconds']:.2f}")
        if "catch_rate" in review:
            lines.append(f"  catch_rate: {review['catch_rate']:.2f}")
    return "\n".join(lines) + "\n"
