from typer.testing import CliRunner

from alce import __version__
from alce.cli import app

runner = CliRunner()


def test_help():
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    assert "config" in result.output


def test_version():
    result = runner.invoke(app, ["version"])
    assert result.exit_code == 0
    assert __version__ in result.output


def test_config_show():
    result = runner.invoke(app, ["config", "show", "data"])
    assert result.exit_code == 0
    assert "tau_pre" in result.output


def test_config_show_missing():
    result = runner.invoke(app, ["config", "show", "nope"])
    assert result.exit_code != 0


def test_config_paths(monkeypatch):
    monkeypatch.setenv("ALCE_ENV", "kaggle")
    result = runner.invoke(app, ["config", "paths"])
    assert result.exit_code == 0
    assert "/kaggle/working/outputs" in result.output
