"""Load YAML configuration files and resolve per-environment paths.

Lookup order for the configuration directory:
  1. environment variable ALCE_CONFIG_DIR
  2. <repository>/configs   (source checkout / editable install)
  3. alce/_configs          (shipped inside the wheel, e.g. on Kaggle)

The environment profile in paths.yaml is chosen by ALCE_ENV (default "local").
Relative paths resolve against ALCE_ROOT, else the current working directory.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml

CONFIGURATION_DIRECTORY_VARIABLE = "ALCE_CONFIG_DIR"
ENVIRONMENT_VARIABLE = "ALCE_ENV"
ROOT_DIRECTORY_VARIABLE = "ALCE_ROOT"
DEFAULT_ENVIRONMENT = "local"

_PACKAGE_DIRECTORY = Path(__file__).resolve().parent


def configuration_directory() -> Path:
    override = os.environ.get(CONFIGURATION_DIRECTORY_VARIABLE)
    if override:
        return Path(override)
    for candidate in (_PACKAGE_DIRECTORY.parents[1] / "configs", _PACKAGE_DIRECTORY / "_configs"):
        if candidate.is_dir():
            return candidate
    raise FileNotFoundError(f"No configs directory found; set {CONFIGURATION_DIRECTORY_VARIABLE}.")


def list_configuration_names() -> list[str]:
    return sorted(path.stem for path in configuration_directory().glob("*.yaml"))


def load_configuration(name: str) -> dict[str, Any]:
    path = configuration_directory() / f"{name}.yaml"
    if not path.is_file():
        raise FileNotFoundError(
            f"Configuration '{name}' not found in {configuration_directory()}; "
            f"available: {list_configuration_names()}"
        )
    with path.open(encoding="utf-8") as file:
        return yaml.safe_load(file) or {}


def current_environment() -> str:
    return os.environ.get(ENVIRONMENT_VARIABLE, DEFAULT_ENVIRONMENT)


def _resolve_raw_path(raw_path: str) -> Path:
    # Treat POSIX-absolute paths ("/kaggle/...") as absolute on every operating system.
    if raw_path.startswith("/") or Path(raw_path).is_absolute():
        return Path(raw_path)
    return Path(os.environ.get(ROOT_DIRECTORY_VARIABLE, os.getcwd())) / raw_path


def environment_paths(environment: str | None = None) -> dict[str, Path]:
    environment = environment or current_environment()
    profiles = load_configuration("paths")
    if environment not in profiles:
        raise ValueError(
            f"Unknown {ENVIRONMENT_VARIABLE}='{environment}'; expected one of {sorted(profiles)}"
        )
    return {key: _resolve_raw_path(str(value)) for key, value in profiles[environment].items()}


PATH_OVERRIDE_PREFIX = "ALCE_PATH_"


def resolve_path(key: str, environment: str | None = None) -> Path:
    """paths.yaml entry; environment variable ALCE_PATH_<KEY> wins (e.g. ALCE_PATH_WEIGHTS on
    Kaggle, where attached datasets mount under paths that depend on the owner)."""
    override = os.environ.get(PATH_OVERRIDE_PREFIX + key.upper())
    if override:
        return _resolve_raw_path(override)
    paths = environment_paths(environment)
    if key not in paths:
        raise KeyError(f"Path key '{key}' not in paths.yaml; available: {sorted(paths)}")
    return paths[key]
