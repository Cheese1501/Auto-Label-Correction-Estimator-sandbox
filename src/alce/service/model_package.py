"""Model package: the locked serving artifacts as one zip, shared outside Git.

The zip holds files at the paths the server reads (relative to the repository root, e.g.
`models/estimator/B5c_context/estimator.pkl`) and `models/model_package.json`, which lists the
size and SHA-256 of every file. Unzip it at the repository root, then `alce check-model-package`.
"""

from __future__ import annotations

import hashlib
import json
import zipfile
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path

MANIFEST_PATH = "models/model_package.json"
CHUNK_BYTES = 1 << 20


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as file:
        while chunk := file.read(CHUNK_BYTES):
            digest.update(chunk)
    return digest.hexdigest()


def serving_package_entries(
    models_directory: Path,
    detector_weights: Path,
    judge_directory: Path | None = None,
) -> dict[str, Path]:
    """Package path -> source file: detector weights, the locked policy, the estimator of the
    variant it names, and optionally a fine-tuned VLM judge run (adapter + run.json)."""
    models_directory = Path(models_directory)
    policy = models_directory / "policy" / "locked_policy.json"
    if not policy.is_file():
        raise FileNotFoundError(f"{policy} missing: run tune-gate and calibrate first")
    variant = json.loads(policy.read_text(encoding="utf-8"))["variant"]
    estimator = models_directory / "estimator" / variant
    entries = {
        "models/detector/yolo26s_bdd/weights/best.pt": Path(detector_weights),
        "models/policy/locked_policy.json": policy,
        f"models/estimator/{variant}/estimator.pkl": estimator / "estimator.pkl",
        f"models/estimator/{variant}/metrics.json": estimator / "metrics.json",
    }
    if judge_directory is not None:
        judge_directory = Path(judge_directory)
        run_name = judge_directory.name
        entries[f"models/vlm_judge/{run_name}/run.json"] = judge_directory / "run.json"
        adapter = judge_directory / "adapter"
        for path in sorted(adapter.iterdir()) if adapter.is_dir() else []:
            if path.is_file():
                entries[f"models/vlm_judge/{run_name}/adapter/{path.name}"] = path
        if not any(name.endswith("adapter_model.safetensors") for name in entries):
            raise FileNotFoundError(f"{adapter} has no adapter_model.safetensors")
    for package_path, source in entries.items():
        if not source.is_file():
            raise FileNotFoundError(f"{source} missing (for {package_path})")
    return entries


def write_model_package(
    entries: Mapping[str, Path], output: Path, metadata: Mapping[str, object]
) -> dict:
    """Write the zip (stored, not compressed: the weights do not compress) with its manifest."""
    if MANIFEST_PATH in entries:
        raise ValueError(f"{MANIFEST_PATH} is written by the package itself")
    manifest = {
        **metadata,
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "files": {
            package_path: {"bytes": source.stat().st_size, "sha256": file_sha256(source)}
            for package_path, source in sorted(entries.items())
        },
    }
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.name + ".tmp")
    with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_STORED) as archive:
        for package_path, source in sorted(entries.items()):
            archive.write(source, package_path)
        archive.writestr(MANIFEST_PATH, json.dumps(manifest, indent=1, ensure_ascii=False))
    temporary.replace(output)
    return manifest


def check_model_package(root: Path) -> tuple[dict, list[str]]:
    """Compare the files under `root` with the manifest; returns (manifest, problems)."""
    root = Path(root)
    manifest_path = root / MANIFEST_PATH
    if not manifest_path.is_file():
        return {}, [f"{MANIFEST_PATH} missing: unzip the model package at the repository root"]
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    problems = []
    for package_path, expected in manifest["files"].items():
        path = root / package_path
        if not path.is_file():
            problems.append(f"missing {package_path}")
        elif path.stat().st_size != expected["bytes"] or file_sha256(path) != expected["sha256"]:
            problems.append(f"changed {package_path} (size or SHA-256 differs)")
    return manifest, problems
