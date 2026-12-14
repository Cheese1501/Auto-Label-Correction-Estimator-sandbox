"""Put the web demo online as a Hugging Face Space (free CPU, no credit card).

Run from the repository root after `pip install huggingface_hub` and `hf auth login`:

    python deploy/huggingface_space.py --space alce-demo

It uploads the models (deploy/artifacts/models, see deploy/collect_artifacts.sh) to a private
model repository, uploads the code and deploy/huggingface/ to a public Docker Space, and sets
the Space secrets: the demo password (asked here, never printed) and the token the Space uses
to read the private models. `--bundle-only DIR` only writes the Space folder, without upload.
"""

from __future__ import annotations

import argparse
import getpass
import os
import shutil
import sys
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
SPACE_TEMPLATE = REPOSITORY_ROOT / "deploy" / "huggingface"
REQUIRED_MODEL_FILES = (
    "policy/locked_policy.json",
    "web_bundle/summary.json",
    "web_bundle/residuals.json",
    "detector/yolo26s_bdd/weights/best.pt",
)
IGNORED = shutil.ignore_patterns("__pycache__", "*.pyc", "node_modules", "dist", ".vite")


def check_models(models_directory: Path) -> None:
    missing = [name for name in REQUIRED_MODEL_FILES if not (models_directory / name).is_file()]
    if not list(models_directory.glob("estimator/*/estimator.pkl")):
        missing.append("estimator/<variant>/estimator.pkl")
    if missing:
        sys.exit(f"missing in {models_directory}: {', '.join(missing)}")


def write_space_folder(target: Path, models_directory: Path | None) -> Path:
    """Copy what the Space image builds from into `target` (models only when given)."""
    if target.exists():
        shutil.rmtree(target)
    target.mkdir(parents=True)
    for name in ("Dockerfile", "README.md", "start.sh"):
        shutil.copy2(SPACE_TEMPLATE / name, target / name)
    shutil.copy2(REPOSITORY_ROOT / "pyproject.toml", target / "pyproject.toml")
    for name in ("src", "configs", "frontend"):
        shutil.copytree(REPOSITORY_ROOT / name, target / name, ignore=IGNORED)
    labels = target / "tests" / "fixtures" / "bdd"
    labels.mkdir(parents=True)
    shutil.copy2(REPOSITORY_ROOT / "tests" / "fixtures" / "bdd" / "labels.json", labels)
    if models_directory is None:
        (target / "models").mkdir()
        (target / "models" / ".keep").write_text("models are downloaded at start-up\n")
    else:
        shutil.copytree(models_directory, target / "models")
    return target


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--space", default="alce-demo", help="Space name (in your account)")
    parser.add_argument("--models", type=Path, default=REPOSITORY_ROOT / "deploy/artifacts/models")
    parser.add_argument("--model-repository", default=None, help="default: <space>-models")
    parser.add_argument("--bundle-only", type=Path, default=None, help="write the folder only")
    arguments = parser.parse_args()
    models_directory = arguments.models.resolve()
    check_models(models_directory)

    if arguments.bundle_only is not None:
        folder = write_space_folder(arguments.bundle_only.resolve(), models_directory)
        print(f"Space folder written to {folder}")
        return

    from huggingface_hub import HfApi, get_token

    token = get_token()
    if not token:
        sys.exit("not logged in: run `hf auth login` first (paste the token there, not in chat)")
    api = HfApi(token=token)
    user = api.whoami()["name"]
    space_id = f"{user}/{arguments.space}"
    model_id = f"{user}/{arguments.model_repository or arguments.space + '-models'}"
    password = os.environ.get("ALCE_DEMO_PASSWORD") or getpass.getpass(
        "Password for the demo web page: "
    )
    if len(password) < 6:
        sys.exit("choose a password of at least 6 characters")

    print(f"1/3 uploading models to the private repository {model_id}")
    api.create_repo(model_id, repo_type="model", private=True, exist_ok=True)
    api.upload_folder(repo_id=model_id, repo_type="model", folder_path=models_directory)

    print(f"2/3 creating the Space {space_id} and its secrets")
    api.create_repo(space_id, repo_type="space", space_sdk="docker", exist_ok=True)
    api.add_space_secret(space_id, "ALCE_DEMO_PASSWORD", password)
    api.add_space_secret(space_id, "HF_TOKEN", token)
    api.add_space_variable(space_id, "ALCE_MODEL_REPO", model_id)

    print("3/3 uploading the code (the Space then builds for about 10-20 minutes)")
    staging = REPOSITORY_ROOT / "deploy" / "artifacts" / "space_upload"
    folder = write_space_folder(staging, models_directory=None)
    api.upload_folder(repo_id=space_id, repo_type="space", folder_path=folder)
    shutil.rmtree(staging)

    subdomain = space_id.replace("/", "-").replace("_", "-").lower()
    print(f"Build log: https://huggingface.co/spaces/{space_id}")
    print(f"Demo link (open this one, it asks for the password): https://{subdomain}.hf.space")


if __name__ == "__main__":
    main()
