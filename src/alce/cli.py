"""Command-line entry point: `alce <command>`."""

from __future__ import annotations

import typer
import yaml

from alce import __version__, config

app = typer.Typer(no_args_is_help=True, help="ALCE — Auto-Label Correction Estimator.")
config_app = typer.Typer(no_args_is_help=True, help="Inspect configs in configs/*.yaml.")
app.add_typer(config_app, name="config")


@app.command()
def version() -> None:
    """Print the package version."""
    typer.echo(__version__)


@config_app.command("list")
def config_list() -> None:
    """List available config names."""
    typer.echo(f"dir: {config.config_dir()}")
    for name in config.list_configs():
        typer.echo(name)


@config_app.command("show")
def config_show(name: str) -> None:
    """Print a loaded config as YAML."""
    try:
        data = config.load_config(name)
    except FileNotFoundError as e:
        typer.echo(str(e), err=True)
        raise typer.Exit(code=1) from e
    typer.echo(yaml.safe_dump(data, sort_keys=False, allow_unicode=True).rstrip())


@config_app.command("paths")
def config_paths() -> None:
    """Print resolved paths for the current ALCE_ENV profile."""
    try:
        paths = config.get_paths()
    except ValueError as e:
        typer.echo(str(e), err=True)
        raise typer.Exit(code=1) from e
    typer.echo(f"env: {config.current_env()}")
    for key, path in paths.items():
        typer.echo(f"{key}: {path.as_posix()}")


if __name__ == "__main__":
    app()
