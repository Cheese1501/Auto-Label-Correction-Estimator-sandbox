"""Load YAML configs and resolve per-environment paths.

Lookup order for the config directory:
  1. env ALCE_CONFIG_DIR
  2. <repo>/configs        (source checkout / editable install)
  3. alce/_configs         (shipped inside the wheel, e.g. on Kaggle)

Environment profile in paths.yaml is chosen by env ALCE_ENV (default "local").
Relative paths resolve against env ALCE_ROOT, else the current working directory.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml

CONFIG_DIR_ENV = "ALCE_CONFIG_DIR"
PROFILE_ENV = "ALCE_ENV"
ROOT_ENV = "ALCE_ROOT"
DEFAULT_PROFILE = "local"

_PKG_DIR = Path(__file__).resolve().parent


def config_dir() -> Path:
    override = os.environ.get(CONFIG_DIR_ENV)
    if override:
        return Path(override)
    for candidate in (_PKG_DIR.parents[1] / "configs", _PKG_DIR / "_configs"):
        if candidate.is_dir():
            return candidate
    raise FileNotFoundError(f"No configs directory found; set {CONFIG_DIR_ENV}.")


def list_configs() -> list[str]:
    return sorted(p.stem for p in config_dir().glob("*.yaml"))


def load_config(name: str) -> dict[str, Any]:
    path = config_dir() / f"{name}.yaml"
    if not path.is_file():
        raise FileNotFoundError(
            f"Config '{name}' not found in {config_dir()}; available: {list_configs()}"
        )
    with path.open(encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def current_env() -> str:
    return os.environ.get(PROFILE_ENV, DEFAULT_PROFILE)


def _resolve(raw: str) -> Path:
    # Treat POSIX-absolute paths ("/kaggle/...") as absolute on every OS.
    if raw.startswith("/") or Path(raw).is_absolute():
        return Path(raw)
    return Path(os.environ.get(ROOT_ENV, os.getcwd())) / raw


def get_paths(env: str | None = None) -> dict[str, Path]:
    env = env or current_env()
    profiles = load_config("paths")
    if env not in profiles:
        raise ValueError(f"Unknown {PROFILE_ENV}='{env}'; expected one of {sorted(profiles)}")
    return {key: _resolve(str(value)) for key, value in profiles[env].items()}


def resolve_path(key: str, env: str | None = None) -> Path:
    paths = get_paths(env)
    if key not in paths:
        raise KeyError(f"Path key '{key}' not in paths.yaml; available: {sorted(paths)}")
    return paths[key]
