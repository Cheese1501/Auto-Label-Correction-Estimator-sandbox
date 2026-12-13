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


SKIP_ENVIRONMENT_FILE_VARIABLE = "ALCE_SKIP_ENV_FILE"  # set by the test suite


def read_environment_file(path: Path | None = None) -> list[str]:
    """Load KEY=VALUE lines of `.env` into os.environ and return the keys loaded.

    Looks at the given path, else the repository root, else the working directory. Variables
    already set in the environment win; empty values are ignored; values are never printed.
    """
    if path is None and os.environ.get(SKIP_ENVIRONMENT_FILE_VARIABLE):
        return []
    candidates = [path] if path else [_PACKAGE_DIRECTORY.parents[1] / ".env", Path.cwd() / ".env"]
    found = next((Path(item) for item in candidates if item and Path(item).is_file()), None)
    if found is None:
        return []
    loaded = []
    for line in found.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key, value = key.strip(), value.strip().strip('"').strip("'")
        if value and key not in os.environ:
            os.environ[key] = value
            loaded.append(key)
    return loaded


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
