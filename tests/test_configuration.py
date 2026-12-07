from pathlib import Path

import pytest

from alce import configuration

EXPECTED_CONFIGURATIONS = {
    "paths",
    "dataset",
    "detector",
    "dinov3",
    "matching",
    "cost_profiles",
    "estimator",
    "routing",
    "jev",
    "cvat",
}


def test_all_repository_configurations_parse():
    names = set(configuration.list_configuration_names())
    assert names >= EXPECTED_CONFIGURATIONS
    for name in names:
        assert isinstance(configuration.load_configuration(name), dict)


def test_missing_configuration_raises():
    with pytest.raises(FileNotFoundError, match="nope"):
        configuration.load_configuration("nope")


def test_matching_and_cost_values_follow_the_plan():
    matching = configuration.load_configuration("matching")
    assert matching["operation_matching"]["minimum_iou"] == 0.2  # PROJECT_PLAN §4.1
    assert matching["operation_matching"]["class_mismatch_penalty"] == 0.1
    assert matching["operation_matching"]["keep_iou"] == 0.85
    assert matching["quality_matching"]["minimum_iou"] == 0.5  # §4.2
    base = configuration.load_configuration("cost_profiles")["profiles"]["base_v1"]
    assert base == {"scan": 5, "verify": 2, "add": 10, "delete": 1.5, "resize": 4, "relabel": 2.5}


def test_split_shares_sum_to_one():
    shares = configuration.load_configuration("dataset")["splits"]["official_train_shares"]
    assert abs(sum(shares.values()) - 1.0) < 1e-4


def test_environment_defaults_to_local(monkeypatch):
    monkeypatch.delenv("ALCE_ENV", raising=False)
    assert configuration.current_environment() == "local"


def test_environment_variable_switches_profile(monkeypatch):
    monkeypatch.setenv("ALCE_ENV", "kaggle")
    assert configuration.environment_paths()["data"].as_posix() == "/kaggle/working/data"


def test_unknown_environment_raises(monkeypatch):
    monkeypatch.setenv("ALCE_ENV", "mars")
    with pytest.raises(ValueError, match="mars"):
        configuration.environment_paths()


def test_relative_path_resolves_against_alce_root(monkeypatch, tmp_path):
    monkeypatch.setenv("ALCE_ENV", "local")
    monkeypatch.setenv("ALCE_ROOT", str(tmp_path))
    assert configuration.resolve_path("data") == tmp_path / "data"


def test_unknown_path_key_raises(monkeypatch):
    monkeypatch.setenv("ALCE_ENV", "local")
    with pytest.raises(KeyError, match="bogus"):
        configuration.resolve_path("bogus")


def test_configuration_directory_override(monkeypatch, tmp_path):
    (tmp_path / "only.yaml").write_text("value: 1\n", encoding="utf-8")
    monkeypatch.setenv("ALCE_CONFIG_DIR", str(tmp_path))
    assert configuration.configuration_directory() == Path(tmp_path)
    assert configuration.load_configuration("only") == {"value": 1}


def test_environment_variable_overrides_a_path(monkeypatch, tmp_path):
    from alce.configuration import resolve_path

    monkeypatch.setenv("ALCE_PATH_PRETRAINED_WEIGHTS", str(tmp_path))
    assert resolve_path("pretrained_weights") == tmp_path
    monkeypatch.delenv("ALCE_PATH_PRETRAINED_WEIGHTS")
    assert resolve_path("pretrained_weights") != tmp_path
