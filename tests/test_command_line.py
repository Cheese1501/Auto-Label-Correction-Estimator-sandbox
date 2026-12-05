from typer.testing import CliRunner

from alce import __version__
from alce.command_line import app

command_runner = CliRunner()


def test_help_lists_command_groups():
    result = command_runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    for group in ("config", "bdd", "yolo", "targets", "splits", "features", "baseline"):
        assert group in result.output


def test_version():
    result = command_runner.invoke(app, ["version"])
    assert result.exit_code == 0
    assert __version__ in result.output


def test_show_configuration():
    result = command_runner.invoke(app, ["config", "show", "data"])
    assert result.exit_code == 0
    assert "tau_pre" in result.output


def test_show_missing_configuration_fails():
    result = command_runner.invoke(app, ["config", "show", "nope"])
    assert result.exit_code != 0


def test_environment_paths_for_kaggle(monkeypatch):
    monkeypatch.setenv("ALCE_ENV", "kaggle")
    result = command_runner.invoke(app, ["config", "paths"])
    assert result.exit_code == 0
    assert "/kaggle/working/outputs" in result.output
