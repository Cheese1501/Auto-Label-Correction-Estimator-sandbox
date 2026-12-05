"""Create a member's pilot tasks in their own local CVAT from a package (P3-T2).

Each member runs CVAT 2.74.1 with analytics locally (decision P0-T5). Tasks:
  alce-pilot-<annotator>-warmup / -correct / -manual
each split into jobs of `images_per_job` images in manifest order; warm-up and correct
get the YOLO pre-label boxes, manual starts empty; every job is assigned to the
logged-in user. `--limit N` builds "-test" tasks of N images for a dry run.

Credentials: environment or `.env` at the repository root (gitignored):
  ALCE_CVAT_URL, and ALCE_CVAT_ACCESS_TOKEN (not read-only) or
  ALCE_CVAT_USERNAME + ALCE_CVAT_PASSWORD.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

from alce.data.bdd_labels import BDD_IMAGE_SIZE
from alce.data.class_mapping import BDD_CLASSES
from alce.pilot.package import (
    PRELABELS_FILE_NAME,
    TASK_KINDS,
    image_id_from_packaged_file_name,
    read_package_information,
)

TASK_NAME_PREFIX = "alce-pilot"
DEFAULT_CVAT_URL = "http://localhost:8080"
REPOSITORY_ROOT = Path(__file__).resolve().parents[3]


@dataclass(frozen=True)
class TaskPlan:
    name: str
    kind: str
    image_paths: tuple[Path, ...]
    with_prelabels: bool
    images_per_job: int

    @property
    def job_count(self) -> int:
        return -(-len(self.image_paths) // self.images_per_job)


def task_name(annotator: str, kind: str, test: bool = False) -> str:
    return f"{TASK_NAME_PREFIX}-{annotator}-{kind}" + ("-test" if test else "")


def plan_tasks(package_directory: Path, limit: int | None = None) -> list[TaskPlan]:
    information = read_package_information(package_directory)
    plans = []
    for kind in TASK_KINDS:
        image_paths = tuple(sorted((Path(package_directory) / kind).glob("*.jpg")))
        if limit:
            image_paths = image_paths[:limit]
        if not image_paths:
            continue
        plans.append(
            TaskPlan(
                name=task_name(information.annotator, kind, test=bool(limit)),
                kind=kind,
                image_paths=image_paths,
                with_prelabels=kind != "manual",
                images_per_job=information.images_per_job,
            )
        )
    return plans


# --- CVAT ----------------------------------------------------------------------------------------


def read_environment_file(path: Path | None = None) -> None:
    """Load `.env` from the given path, else the repository root, else the working directory."""
    candidates = [path] if path else [REPOSITORY_ROOT / ".env", Path.cwd() / ".env"]
    path = next((candidate for candidate in candidates if Path(candidate).is_file()), None)
    if path is None:
        return
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            if value.strip():
                os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def connect_to_cvat():
    from cvat_sdk import make_client

    read_environment_file()
    url = os.environ.get("ALCE_CVAT_URL", DEFAULT_CVAT_URL)
    token = os.environ.get("ALCE_CVAT_ACCESS_TOKEN")
    if token:
        return make_client(url, access_token=token)
    username = os.environ.get("ALCE_CVAT_USERNAME")
    password = os.environ.get("ALCE_CVAT_PASSWORD")
    if not (username and password):
        raise RuntimeError(
            "CVAT credentials missing: set ALCE_CVAT_ACCESS_TOKEN (not read-only) or "
            "ALCE_CVAT_USERNAME / ALCE_CVAT_PASSWORD in .env"
        )
    return make_client(url, credentials=(username, password))


def check_cvat_server(client, expected_version: str) -> list[str]:
    """Problems that would make the pilot unmeasurable (empty list = ready)."""
    problems = []
    version = client.api_client.server_api.retrieve_about()[0].version
    if str(version) != str(expected_version):
        problems.append(f"CVAT version {version}, expected {expected_version}")
    plugins = client.api_client.server_api.retrieve_plugins()[0]
    if not plugins.get("analytics"):
        problems.append("analytics is off: no event log, so no time measurement")
    return problems


def find_tasks(client, names: set[str]) -> list:
    return [task for task in client.tasks.list() if task.name in names]


def _prelabel_shapes(task, prelabels: dict[str, list]) -> list:
    from cvat_sdk.api_client import models

    label_ids = {label.name: label.id for label in task.get_labels()}
    width, height = BDD_IMAGE_SIZE
    shapes = []
    for frame_index, frame in enumerate(task.get_meta().frames):
        image_id = image_id_from_packaged_file_name(Path(frame.name).name)
        for center_x, center_y, box_width, box_height, class_name in prelabels.get(image_id, []):
            shapes.append(
                models.LabeledShapeRequest(
                    type="rectangle",
                    frame=frame_index,
                    label_id=label_ids[class_name],
                    points=[
                        (center_x - box_width / 2) * width,
                        (center_y - box_height / 2) * height,
                        (center_x + box_width / 2) * width,
                        (center_y + box_height / 2) * height,
                    ],
                )
            )
    return shapes


def create_pilot_tasks(client, package_directory: Path, limit: int | None = None) -> list[str]:
    """Create the planned tasks; refuses if any of them already exists. Returns report lines."""
    from cvat_sdk.api_client import models
    from cvat_sdk.core.proxies.tasks import ResourceType

    plans = plan_tasks(package_directory, limit)
    existing = find_tasks(client, {plan.name for plan in plans})
    if existing:
        raise RuntimeError(
            f"tasks already exist: {sorted(task.name for task in existing)}; delete them first"
        )
    prelabels = json.loads(
        (Path(package_directory) / PRELABELS_FILE_NAME).read_text(encoding="utf-8")
    )
    current_user = client.api_client.users_api.retrieve_self()[0]
    host = client.api_map.host
    report = []
    for plan in plans:
        task = client.tasks.create_from_data(
            spec=models.TaskWriteRequest(
                name=plan.name,
                labels=[
                    models.PatchedLabelRequest(name=name, type="rectangle") for name in BDD_CLASSES
                ],
                segment_size=plan.images_per_job,
            ),
            resource_type=ResourceType.LOCAL,
            resources=[str(path) for path in plan.image_paths],
            data_params={"sorting_method": "lexicographical", "image_quality": 95},
        )
        box_count = 0
        if plan.with_prelabels:
            shapes = _prelabel_shapes(task, prelabels)
            box_count = len(shapes)
            if shapes:
                task.update_annotations(models.PatchedLabeledDataRequest(shapes=shapes))
        jobs = sorted(task.get_jobs(), key=lambda job: job.start_frame)
        for job in jobs:
            client.jobs.retrieve(job.id).update({"assignee": current_user.id})
        report.append(
            f"{plan.name}: task {task.id}, {len(plan.image_paths)} images, {len(jobs)} jobs, "
            f"{box_count} pre-label boxes"
        )
        report += [
            f"  job {position}: {host}/tasks/{task.id}/jobs/{job.id}"
            for position, job in enumerate(jobs, start=1)
        ]
    return report


def delete_pilot_tasks(client, annotator: str, test: bool) -> list[str]:
    """Delete only this annotator's pilot tasks (or only its -test tasks)."""
    names = {task_name(annotator, kind, test=test) for kind in TASK_KINDS}
    deleted = []
    for task in find_tasks(client, names):
        task.remove()
        deleted.append(task.name)
    return deleted
