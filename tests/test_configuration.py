from pathlib import Path

import pytest

from alce import configuration

EXPECTED_CONFIGURATIONS = {"paths", "data", "routing", "student", "train_stage1", "train_stage2"}


def test_all_repository_configurations_parse():
    names = set(configuration.list_configuration_names())
    assert names >= EXPECTED_CONFIGURATIONS
    for name in names:
        assert isinstance(configuration.load_configuration(name), dict)


def test_missing_configuration_raises():
    with pytest.raises(FileNotFoundError, match="nope"):
        configuration.load_configuration("nope")


def test_data_configuration_core_values():
    data = configuration.load_configuration("data")
    assert data["tau_pre"] == 0.25  # I5
    assert data["minimum_side_pixels"] == 10  # I6
    assert data["matching"] == {"iou_match_threshold": 0.5, "iou_localization_threshold": 0.75}


def test_environment_defaults_to_local(monkeypatch):
    monkeypatch.delenv("ALCE_ENV", raising=False)
    assert configuration.current_environment() == "local"


def test_environment_variable_switches_profile(monkeypatch):
    monkeypatch.setenv("ALCE_ENV", "kaggle")
    assert configuration.environment_paths()["outputs"].as_posix() == "/kaggle/working/outputs"


def test_unknown_environment_raises(monkeypatch):
    monkeypatch.setenv("ALCE_ENV", "mars")
    with pytest.raises(ValueError, match="mars"):
        configuration.environment_paths()


def test_relative_path_resolves_against_alce_root(monkeypatch, tmp_path):
    monkeypatch.setenv("ALCE_ENV", "local")
    monkeypatch.setenv("ALCE_ROOT", str(tmp_path))
    assert configuration.resolve_path("outputs") == tmp_path / "outputs"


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

    monkeypatch.setenv("ALCE_PATH_WEIGHTS", str(tmp_path))
    assert resolve_path("weights") == tmp_path
    monkeypatch.delenv("ALCE_PATH_WEIGHTS")
    assert resolve_path("weights") != tmp_path
