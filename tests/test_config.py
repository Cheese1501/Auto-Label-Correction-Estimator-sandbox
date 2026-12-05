from pathlib import Path

import pytest

from alce import config

EXPECTED = {"paths", "data", "routing", "student", "train_stage1", "train_stage2"}


def test_all_repo_configs_parse():
    names = set(config.list_configs())
    assert names >= EXPECTED
    for name in names:
        assert isinstance(config.load_config(name), dict)


def test_missing_config_raises():
    with pytest.raises(FileNotFoundError, match="nope"):
        config.load_config("nope")


def test_data_config_core_values():
    data = config.load_config("data")
    assert data["tau_pre"] == 0.25  # I5
    assert data["min_side_px"] == 10  # I6
    assert data["matching"] == {"iou_match": 0.5, "iou_loc": 0.75}


def test_env_defaults_to_local(monkeypatch):
    monkeypatch.delenv("ALCE_ENV", raising=False)
    assert config.current_env() == "local"


def test_env_switches_profile(monkeypatch):
    monkeypatch.setenv("ALCE_ENV", "kaggle")
    assert config.get_paths()["outputs"].as_posix() == "/kaggle/working/outputs"


def test_unknown_env_raises(monkeypatch):
    monkeypatch.setenv("ALCE_ENV", "mars")
    with pytest.raises(ValueError, match="mars"):
        config.get_paths()


def test_relative_path_resolves_against_alce_root(monkeypatch, tmp_path):
    monkeypatch.setenv("ALCE_ENV", "local")
    monkeypatch.setenv("ALCE_ROOT", str(tmp_path))
    assert config.resolve_path("outputs") == tmp_path / "outputs"


def test_unknown_path_key_raises(monkeypatch):
    monkeypatch.setenv("ALCE_ENV", "local")
    with pytest.raises(KeyError, match="bogus"):
        config.resolve_path("bogus")


def test_config_dir_override(monkeypatch, tmp_path):
    (tmp_path / "only.yaml").write_text("x: 1\n", encoding="utf-8")
    monkeypatch.setenv("ALCE_CONFIG_DIR", str(tmp_path))
    assert config.config_dir() == Path(tmp_path)
    assert config.load_config("only") == {"x": 1}
