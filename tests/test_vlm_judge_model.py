import pandas as pd
import pytest

from alce.judges.vlm_judge_data import format_target, parse_judge_answer
from alce.judges.vlm_judge_model import (
    EFFORT_KEY,
    PERSON_MISSED_KEY,
    SIGNIFICANT_ERROR_KEY,
    VisionJudgeSettings,
    branch_answer,
    marginal_scores,
    read_vision_judge_scores,
    scoring_branches,
    select_training_samples,
    value_token_indices,
)


def test_branch_answer_matches_the_target_layout() -> None:
    target = format_target("high", True, False, "manual", ["ok"], [])
    answer = branch_answer("yes", "no")
    assert target.startswith(answer)
    assert parse_judge_answer(answer + " high")["effort"] == "high"
    assert scoring_branches() == [("yes", "yes"), ("yes", "no"), ("no", "yes"), ("no", "no")]


def test_value_token_indices_find_the_token_after_each_key() -> None:
    answer = branch_answer("yes", "no")
    # character-level "tokens": every character is one token
    offsets = [(index, index + 1) for index in range(len(answer))]
    indices = value_token_indices(answer, offsets)
    assert answer[indices[SIGNIFICANT_ERROR_KEY]] == " "
    assert answer[indices[SIGNIFICANT_ERROR_KEY] + 1 : indices[SIGNIFICANT_ERROR_KEY] + 4] == "yes"
    assert answer[indices[PERSON_MISSED_KEY] + 1 : indices[PERSON_MISSED_KEY] + 3] == "no"
    assert indices[EFFORT_KEY] == len(offsets)


def test_marginal_scores_are_exact_mixtures() -> None:
    scores = marginal_scores(
        0.25,
        {"yes": 0.8, "no": 0.1},
        {
            ("yes", "yes"): [0.0, 0.0, 1.0],
            ("yes", "no"): [0.0, 1.0, 0.0],
            ("no", "yes"): [0.0, 1.0, 0.0],
            ("no", "no"): [1.0, 0.0, 0.0],
        },
    )
    assert scores["p_significant_error"] == pytest.approx(0.25)
    assert scores["p_person_missed"] == pytest.approx(0.25 * 0.8 + 0.75 * 0.1)
    assert scores["p_effort_high"] == pytest.approx(0.25 * 0.8)
    assert scores["p_effort_medium"] == pytest.approx(0.25 * 0.2 + 0.75 * 0.1)
    assert scores["p_effort_low"] == pytest.approx(0.75 * 0.9)
    total = scores["p_effort_low"] + scores["p_effort_medium"] + scores["p_effort_high"]
    assert total == pytest.approx(1.0)
    assert scores["effort_score"] == pytest.approx(
        0.5 * scores["p_effort_medium"] + scores["p_effort_high"]
    )


def test_select_training_samples_is_seeded() -> None:
    samples = pd.DataFrame({"sample_id": [f"s{index}" for index in range(50)]})
    first = select_training_samples(samples, 10, seed=3)
    second = select_training_samples(samples, 10, seed=3)
    assert first["sample_id"].tolist() == second["sample_id"].tolist()
    assert len(first) == 10
    assert len(select_training_samples(samples, None, seed=3)) == 50
    assert len(select_training_samples(samples, 500, seed=3)) == 50


def test_settings_from_configuration_and_overrides() -> None:
    configuration = {
        "model": {"repository": "a/b", "image_maximum_side": 512, "load_in_4bit": False},
        "lora": {"rank": 8},
        "training": {"learning_rate": 5e-5, "gradient_accumulation": 4},
    }
    settings = VisionJudgeSettings.from_configuration(
        configuration, repository="c/d", load_in_4bit=True, epochs=None
    )
    assert settings.repository == "c/d"
    assert settings.image_maximum_side == 512
    assert settings.lora_rank == 8
    assert settings.load_in_4bit is True
    assert settings.epochs == 1.0
    assert settings.gradient_accumulation == 4


def test_read_vision_judge_scores_merges_parts(tmp_path) -> None:
    assert read_vision_judge_scores(tmp_path).empty
    pd.DataFrame(
        {"sample_id": ["a", "b"], "image_id": ["a", "b"], "p_significant_error": [0.1, 0.2]}
    ).to_parquet(tmp_path / "part-a.parquet")
    pd.DataFrame({"sample_id": ["b"], "image_id": ["b"], "p_significant_error": [0.3]}).to_parquet(
        tmp_path / "part-b.parquet"
    )
    merged = read_vision_judge_scores(tmp_path).set_index("sample_id")
    assert merged.loc["b", "p_significant_error"] == pytest.approx(0.3)
    assert len(merged) == 2


def test_vlm_judge_report_compares_runs_on_common_images() -> None:
    import numpy as np

    from alce.evaluation.vlm_judge_report import judge_raw_metrics, vlm_judge_report

    generator = np.random.default_rng(0)
    count = 120
    image_ids = [f"image{index:03d}" for index in range(count)]
    bad = generator.integers(0, 2, count)
    critical = (generator.random(count) < 0.3).astype(int)
    effort = np.clip(bad * 0.5 + generator.random(count) * 0.4, 0, 1)
    targets = pd.DataFrame(
        {
            "image_id": image_ids,
            "bad": bad,
            "critical_miss": critical,
            "effort": effort,
            "effort_level": np.where(
                effort <= 0.2, "Low", np.where(effort <= 0.5, "Medium", "High")
            ),
        }
    )
    base = pd.DataFrame(
        {
            "image_id": image_ids,
            "p_bad": np.clip(0.3 + 0.4 * bad + 0.1 * generator.random(count), 0.01, 0.99),
            "p_critical_miss": np.clip(0.2 + 0.3 * critical, 0.01, 0.99),
            "effort": effort + 0.05 * generator.standard_normal(count),
        }
    )

    def judge(noise: float, rows: int) -> pd.DataFrame:
        low = np.clip(1 - effort + noise * generator.random(count), 0.01, 0.98)
        high = np.clip(effort * 0.5, 0.01, 0.98)
        frame = pd.DataFrame(
            {
                "sample_id": image_ids,
                "image_id": image_ids,
                "p_significant_error": np.clip(
                    0.5 * bad + noise * generator.random(count), 0.01, 0.99
                ),
                "p_person_missed": np.clip(
                    0.5 * critical + noise * generator.random(count), 0.01, 0.99
                ),
                "p_effort_low": low / (low + high + 0.1),
                "p_effort_medium": 0.1 / (low + high + 0.1),
                "p_effort_high": high / (low + high + 0.1),
            }
        )
        frame["effort_score"] = 0.5 * frame["p_effort_medium"] + frame["p_effort_high"]
        return frame.head(rows)

    raw = judge_raw_metrics(judge(0.1, count), targets)
    assert raw["bad"]["auroc"] > 0.9
    assert raw["images"] == count
    report = vlm_judge_report(
        {"sharp": judge(0.1, count), "noisy": judge(2.0, 100)}, base, targets, folds=3, repeats=2
    )
    assert report["images"] == 100
    assert set(report["runs"]) == {"sharp", "noisy"}
    sharp = report["runs"]["sharp"]
    assert sharp["raw"]["bad"]["auroc"] > report["runs"]["noisy"]["raw"]["bad"]["auroc"]
    assert "base_plus_openjev" in sharp["stacking"]["gain_over_base"]
