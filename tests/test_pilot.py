import numpy as np
import pandas as pd
import pytest

from alce.evaluation.pilot import cost_profile_snippet, fit_pilot_seconds, pilot_plan

TRUE_SECONDS = {"scan": 7.8, "verify": 1.6, "add": 10.0, "delete": 2.6, "resize": 5.7,
                "relabel": 3.1}  # fmt: skip


def synthetic_targets(count: int, seed: int = 0) -> pd.DataFrame:
    random_generator = np.random.default_rng(seed)
    frame = pd.DataFrame(
        {
            "image_id": [f"image{index:04d}" for index in range(count)],
            "n_pred": random_generator.integers(1, 30, count),
            "n_add": random_generator.integers(0, 6, count),
            "n_delete": random_generator.integers(0, 4, count),
            "n_resize": random_generator.integers(0, 5, count),
            "n_relabel": random_generator.integers(0, 3, count),
            "bad": random_generator.random(count) < 0.4,
        }
    )
    frame["n_gt"] = frame["n_pred"] - frame["n_delete"] + frame["n_add"]
    frame["bad"] = frame["bad"].astype(int)
    return frame


def test_pilot_plan_mixes_tasks_and_annotators():
    targets = synthetic_targets(300)
    decisions = targets[["image_id"]].assign(
        route=np.where(targets["n_add"] > 3, "MANUAL", "CORRECTION"),
        p_bad=np.linspace(0, 1, len(targets)),
    )
    plan = pilot_plan(
        decisions, targets, 60, ["a", "b", "c"],
        {"correction": 0.5, "manual": 0.15, "quick_review": 0.35},
    )  # fmt: skip
    assert len(plan) == 60 and plan["image_id"].is_unique
    assert plan["task"].value_counts().to_dict() == {
        "correction": 30, "quick_review": 21, "manual": 9
    }  # fmt: skip
    assert plan.groupby("annotator")["task"].nunique().min() >= 2
    assert plan["route"].notna().all() and plan["risk_tercile"].notna().all()
    review = plan[plan["task"] == "quick_review"].merge(targets, on="image_id")
    assert review["bad"].mean() == pytest.approx(0.5, abs=0.05)
    with pytest.raises(ValueError):
        pilot_plan(decisions, targets, 1000, ["a"], {"correction": 1.0})


def test_fit_pilot_seconds_recovers_weights_and_catch_rate():
    targets = synthetic_targets(240, seed=1)
    random_generator = np.random.default_rng(2)
    annotator_offset = {"a": -3.0, "b": 0.0, "c": 3.0}
    rows = []
    for index, target in targets.iterrows():
        task = ("correction", "manual", "quick_review")[index % 3]
        annotator = "abc"[index % 3 - 1 if index % 2 else index % 3]
        if task == "correction":
            seconds = (
                TRUE_SECONDS["scan"]
                + TRUE_SECONDS["verify"] * target["n_pred"]
                + sum(
                    TRUE_SECONDS[name] * target[f"n_{name}"]
                    for name in ("add", "delete", "resize", "relabel")
                )
            )
        elif task == "manual":
            seconds = TRUE_SECONDS["scan"] + TRUE_SECONDS["add"] * target["n_gt"]
        else:
            seconds = 3.0 + 0.5 * target["n_pred"]
        flagged = bool(target["bad"]) and random_generator.random() < 0.6
        rows.append(
            {"image_id": target["image_id"], "annotator": annotator, "task": task,
             "seconds": seconds + annotator_offset[annotator] + random_generator.normal(0, 1),
             "flagged": int(flagged)}
        )  # fmt: skip
    fit = fit_pilot_seconds(pd.DataFrame(rows), targets, resamples=50)
    for name, value in TRUE_SECONDS.items():
        if name != "scan":
            assert fit["operation_seconds"][name]["estimate"] == pytest.approx(value, abs=0.6)
    review = fit["quick_review"]
    assert review["box_seconds"] == pytest.approx(0.5, abs=0.2)
    assert review["catch_rate_lower"] < 0.6 < review["catch_rate_upper"]
    snippet = cost_profile_snippet(fit)
    assert "pilot_measured" in snippet and "catch_rate" in snippet


def test_fit_pilot_seconds_rejects_bad_logs():
    targets = synthetic_targets(5)
    with pytest.raises(ValueError, match="misses columns"):
        fit_pilot_seconds(pd.DataFrame({"image_id": ["image0000"]}), targets)
    log = pd.DataFrame(
        {"image_id": ["image0000"], "annotator": ["a"], "task": ["typing"], "seconds": [1.0]}
    )
    with pytest.raises(ValueError, match="unknown tasks"):
        fit_pilot_seconds(log, targets)
