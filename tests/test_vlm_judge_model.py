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


def test_shard_samples_cover_everything_once_in_proportion() -> None:
    from alce.judges.vlm_judge_model import parse_worker_weights, shard_samples

    samples = pd.DataFrame({"sample_id": [f"s{index}" for index in range(1000)]})
    weights = parse_worker_weights("air:0.4,pro:0.4,zephyrus:0.2")
    assert list(weights) == ["air", "pro", "zephyrus"]
    shards = {name: shard_samples(samples, weights, name, seed=13) for name in weights}
    sizes = {name: len(shard) for name, shard in shards.items()}
    assert sizes == {"air": 400, "pro": 400, "zephyrus": 200}
    combined = pd.concat(shards.values())["sample_id"]
    assert combined.is_unique and len(combined) == 1000
    again = shard_samples(samples, weights, "pro", seed=13)
    assert again["sample_id"].tolist() == shards["pro"]["sample_id"].tolist()
    with pytest.raises(KeyError):
        shard_samples(samples, weights, "other", seed=13)


def test_parse_worker_weights_defaults_to_one() -> None:
    from alce.judges.vlm_judge_model import parse_worker_weights

    assert parse_worker_weights("air,pro:2") == {"air": 1.0, "pro": 2.0}
    with pytest.raises(ValueError):
        parse_worker_weights(" , ")


def test_average_adapter_states_weights_by_samples() -> None:
    torch = pytest.importorskip("torch")
    from alce.judges.vlm_judge_model import average_adapter_states

    first = {"a": torch.ones(2, dtype=torch.bfloat16), "b": torch.zeros(1)}
    second = {"a": torch.full((2,), 3.0), "b": torch.ones(1)}
    merged = average_adapter_states([first, second], [3, 1])
    assert torch.allclose(merged["a"], torch.full((2,), 1.5))
    assert torch.allclose(merged["b"], torch.full((1,), 0.25))
    with pytest.raises(ValueError):
        average_adapter_states([first, {"a": torch.ones(2)}], [1, 1])


def test_merge_rounds_averages_workers_until_all_finish(tmp_path) -> None:
    import json
    import threading

    torch = pytest.importorskip("torch")
    safetensors_torch = pytest.importorskip("safetensors.torch")
    from alce.judges.vlm_judge_model import FINAL_MERGED_FILE, MERGED_FILE, merge_rounds

    sync = tmp_path / "sync"
    sync.mkdir()
    for worker in ("air", "zephyrus"):
        (sync / f"started_{worker}.json").write_text(
            json.dumps({"worker": worker, "start_round": 0})
        )

    def submit(round_index, worker, value, samples, finished):
        directory = sync / f"round_{round_index:05d}"
        directory.mkdir(exist_ok=True)
        safetensors_torch.save_file(
            {"weight": torch.full((2,), float(value))},
            str(directory / f"worker_{worker}.safetensors"),
        )
        (directory / f"worker_{worker}.json").write_text(
            json.dumps({"worker": worker, "samples": samples, "finished": finished})
        )

    submit(0, "air", 1.0, 30, False)
    submit(0, "zephyrus", 3.0, 10, False)
    submit(1, "air", 2.0, 10, True)
    submit(1, "zephyrus", 4.0, 10, True)
    thread = threading.Thread(
        target=merge_rounds, args=(sync, ["air", "zephyrus"]), kwargs={"poll_seconds": 0.01}
    )
    thread.start()
    thread.join(timeout=20)
    assert not thread.is_alive()
    round_zero = safetensors_torch.load_file(str(sync / "round_00000" / MERGED_FILE))
    assert torch.allclose(round_zero["weight"], torch.full((2,), 1.5))
    final = safetensors_torch.load_file(str(sync / FINAL_MERGED_FILE))
    assert torch.allclose(final["weight"], torch.full((2,), 3.0))


def _start_merge_test(tmp_path, workers):
    import json
    import threading

    torch = pytest.importorskip("torch")
    safetensors_torch = pytest.importorskip("safetensors.torch")
    sync = tmp_path / "sync"
    sync.mkdir()
    for worker in workers:
        (sync / f"started_{worker}.json").write_text(
            json.dumps({"worker": worker, "start_round": 0})
        )

    def submit(round_index, worker, value, samples, finished):
        directory = sync / f"round_{round_index:05d}"
        directory.mkdir(exist_ok=True)
        safetensors_torch.save_file(
            {"weight": torch.full((2,), float(value))},
            str(directory / f"worker_{worker}.safetensors"),
        )
        (directory / f"worker_{worker}.json").write_text(
            json.dumps({"worker": worker, "samples": samples, "finished": finished})
        )

    def run(**options):
        from alce.judges.vlm_judge_model import merge_rounds

        thread = threading.Thread(
            target=merge_rounds,
            args=(sync, list(workers)),
            kwargs={"poll_seconds": 0.01, "log": lambda message: None, **options},
            daemon=True,
        )
        thread.start()
        return thread

    return torch, safetensors_torch, sync, submit, run


def _wait_for(path, timeout_seconds=20.0):
    import time

    deadline = time.time() + timeout_seconds
    while not path.exists():
        assert time.time() < deadline, f"{path} never appeared"
        time.sleep(0.01)


def test_merge_rounds_waits_for_everyone_when_every_arrival_has_finished(tmp_path) -> None:
    import time

    torch, safetensors_torch, sync, submit, run = _start_merge_test(tmp_path, ["air", "zephyrus"])
    from alce.judges.vlm_judge_model import FINAL_MERGED_FILE, MERGED_FILE

    submit(0, "air", 1.0, 10, True)
    thread = run(straggler_minutes=0.0)
    time.sleep(0.3)
    assert not (sync / "round_00000" / MERGED_FILE).exists()
    submit(0, "zephyrus", 3.0, 10, True)
    thread.join(timeout=20)
    assert not thread.is_alive()
    final = safetensors_torch.load_file(str(sync / FINAL_MERGED_FILE))
    assert torch.allclose(final["weight"], torch.full((2,), 2.0))


def test_merge_rounds_folds_a_late_submission_into_the_next_round(tmp_path) -> None:
    import json

    torch, safetensors_torch, sync, submit, run = _start_merge_test(tmp_path, ["air", "zephyrus"])
    from alce.judges.vlm_judge_model import (
        FINAL_MERGED_FILE,
        MERGED_FILE,
        MERGED_INFORMATION_FILE,
    )

    submit(0, "air", 1.0, 10, False)
    thread = run(straggler_minutes=0.0)
    _wait_for(sync / "round_00000" / MERGED_FILE)
    round_zero = json.loads((sync / "round_00000" / MERGED_INFORMATION_FILE).read_text())
    assert round_zero["workers"] == ["air"]
    # zephyrus submits its last round after round 0 was merged without it
    submit(0, "zephyrus", 5.0, 10, True)
    submit(1, "air", 2.0, 10, True)
    thread.join(timeout=20)
    assert not thread.is_alive()
    round_one = json.loads((sync / "round_00001" / MERGED_INFORMATION_FILE).read_text())
    assert round_one["late"] == [[0, "zephyrus"]]
    final = safetensors_torch.load_file(str(sync / FINAL_MERGED_FILE))
    assert torch.allclose(final["weight"], torch.full((2,), 3.5))


def test_merge_rounds_resumes_without_reusing_merged_submissions(tmp_path) -> None:
    import json

    torch, safetensors_torch, sync, submit, run = _start_merge_test(tmp_path, ["air", "zephyrus"])
    from alce.judges.vlm_judge_model import FINAL_MERGED_FILE, MERGED_FILE

    submit(0, "air", 1.0, 10, False)
    submit(0, "zephyrus", 3.0, 10, False)
    thread = run()
    _wait_for(sync / "round_00000" / MERGED_FILE)
    submit(1, "air", 2.0, 10, True)
    submit(1, "zephyrus", 4.0, 30, True)
    thread.join(timeout=20)
    assert not thread.is_alive()
    # a restarted coordinator finds nothing left to do and reuses nothing
    (sync / FINAL_MERGED_FILE).unlink()
    restarted = run()
    restarted.join(timeout=5)
    assert not restarted.is_alive()
    assert not (sync / FINAL_MERGED_FILE).exists()
    assert json.loads((sync / "round_00001" / "merged.json").read_text())["late"] == []
    final_round = safetensors_torch.load_file(str(sync / "round_00001" / MERGED_FILE))
    assert torch.allclose(final_round["weight"], torch.full((2,), 3.5))


def test_round_synchronizer_reports_when_merged_weights_are_loaded(tmp_path) -> None:
    torch = pytest.importorskip("torch")
    safetensors_torch = pytest.importorskip("safetensors.torch")
    from alce.judges.vlm_judge_model import MERGED_FILE, RoundSynchronizer

    model = {"weight": torch.zeros(2)}
    synchronizer = RoundSynchronizer(tmp_path, "air", round_minutes=0, poll_seconds=0.01)
    synchronizer._peft_functions = lambda: (
        lambda current: dict(current),
        lambda current, state: current.update(state),
    )
    synchronizer.start(model)
    (tmp_path / "round_00000").mkdir()
    safetensors_torch.save_file(
        {"weight": torch.ones(2)}, str(tmp_path / "round_00000" / MERGED_FILE)
    )
    synchronizer.record(8)
    assert synchronizer.after_step(model) is True
    assert torch.equal(model["weight"], torch.ones(2))
    assert synchronizer.round_index == 1
    assert synchronizer.after_step(model, finished=True) is False
    assert (tmp_path / "round_00001" / "worker_air.json").exists()


def test_remaining_shard_samples_are_what_the_worker_has_not_trained() -> None:
    from alce.judges.decision_training import batched_indices
    from alce.judges.vlm_judge_model import (
        VisionJudgeSettings,
        remaining_shard_samples,
        shard_samples,
    )

    samples = pd.DataFrame({"sample_id": [f"s{index}" for index in range(300)]})
    weights = {"air": 0.4, "pro": 0.6}
    settings = VisionJudgeSettings(repository="x", gradient_accumulation=8, seed=13)
    rest, share = remaining_shard_samples(samples, weights, "air", 5, settings)
    shard = shard_samples(samples, weights, "air", 13)
    order = [index for batch in batched_indices(len(shard), 1, 13) for index in batch]
    assert share == len(shard) == 120
    assert rest["sample_id"].tolist() == shard["sample_id"].iloc[order[40:]].tolist()
    trained = set(shard["sample_id"].iloc[order[:40]])
    assert trained.isdisjoint(rest["sample_id"]) and len(trained) + len(rest) == share


def test_takeover_learning_rate_continues_the_decay() -> None:
    from alce.judges.decision_training import learning_rate_factor
    from alce.judges.vlm_judge_model import (
        TAKEOVER_RAMP_STEPS,
        parse_takeover,
        step_learning_rate_factor,
    )

    assert step_learning_rate_factor(3, 100, 10) == learning_rate_factor(3, 100, 10)
    late = TAKEOVER_RAMP_STEPS + 5
    assert step_learning_rate_factor(late, 100, 10, 300) == pytest.approx(1 - (late + 300) / 400)
    assert step_learning_rate_factor(0, 100, 10, 300) == pytest.approx(
        (1 - 300 / 400) / TAKEOVER_RAMP_STEPS
    )
    assert step_learning_rate_factor(99, 100, 10, 300) > 0
    assert parse_takeover("air:1480, zephyrus:1040") == {"air": 1480, "zephyrus": 1040}


def test_read_stop_step(tmp_path) -> None:
    from alce.judges.vlm_judge_model import STOP_FILE, read_stop_step

    assert read_stop_step(tmp_path) is None
    (tmp_path / STOP_FILE).write_text("1480\n")
    assert read_stop_step(tmp_path) == 1480
    (tmp_path / STOP_FILE).write_text("soon")
    assert read_stop_step(tmp_path) is None
