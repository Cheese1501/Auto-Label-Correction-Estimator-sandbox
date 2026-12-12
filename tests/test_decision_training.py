from alce.judges.decision_training import (
    DecisionTrainingSettings,
    batched_indices,
    learning_rate_factor,
)


def test_learning_rate_factor_warms_up_then_decays_to_zero():
    factors = [learning_rate_factor(step, 10, 2) for step in range(10)]
    assert factors[0] == 0.5
    assert factors[1] == 1.0
    assert factors[2] == 1.0
    assert all(later <= earlier for earlier, later in zip(factors[2:], factors[3:], strict=False))
    assert learning_rate_factor(10, 10, 2) == 0.0
    assert learning_rate_factor(0, 0, 0) == 0.0


def test_batched_indices_cover_every_row_once():
    batches = batched_indices(10, 4, seed=1)
    assert [len(batch) for batch in batches] == [4, 4, 2]
    assert sorted(index for batch in batches for index in batch) == list(range(10))
    assert batched_indices(5, 2, seed=None) == [[0, 1], [2, 3], [4]]
    assert batched_indices(10, 4, seed=1) == batches


def test_settings_read_training_and_lora_sections_and_overrides():
    configuration = {
        "repository": "repo",
        "maximum_length": 256,
        "training": {"learning_rate": 1e-4, "batch_size": 8},
        "lora": {"rank": 8, "alpha": 16},
    }
    settings = DecisionTrainingSettings.from_configuration(
        configuration, "checkpoint", learning_rate=None, epochs=2.0
    )
    assert settings.maximum_length == 256
    assert settings.learning_rate == 1e-4
    assert settings.batch_size == 8
    assert settings.lora_rank == 8
    assert settings.lora_alpha == 16
    assert settings.epochs == 2.0
