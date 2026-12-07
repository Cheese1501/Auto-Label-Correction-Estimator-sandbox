"""CVAT adapter: routed tasks, pre-label import, status sync, export (PROJECT_PLAN §9.2).

* One project with the 10 BDD rectangle labels; one task per non-empty route of a batch.
* Idempotent: the task name holds batch id + route + model version; an existing task is reused,
  and pre-labels are imported only if the task has no annotations yet (no duplicated boxes).
* GT never goes to the inference project. Only the sandbox project (name ends "SIMULATED") may
  receive GT, for round-trip checks; nothing is ever marked completed or accepted, and no task
  with edits is deleted or overwritten.

Credentials: environment or `.env` at the repository root (gitignored):
  ALCE_CVAT_URL, and ALCE_CVAT_ACCESS_TOKEN or ALCE_CVAT_USERNAME + ALCE_CVAT_PASSWORD.
"""

from __future__ import annotations

import os
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from alce.annotation.formats import (
    TASK_NAME_PREFIX,
    FrameMapping,
    RoutedTaskPlan,
    map_frames_to_jobs,
    shapes_for_frames,
)
from alce.data.schema import BDD_CLASSES

REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
SIMULATED_MARKER = "SIMULATED"


@dataclass(frozen=True)
class CvatSettings:
    default_url: str
    project_name: str
    sandbox_project_name: str
    segment_size: int
    image_quality: int
    maximum_retries: int
    backoff_seconds: float

    @classmethod
    def from_configuration(cls) -> CvatSettings:
        from alce.configuration import load_configuration

        values = load_configuration("cvat")
        return cls(**{name: values[name] for name in cls.__dataclass_fields__})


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


def connect_to_cvat(default_url: str):
    from cvat_sdk import make_client

    read_environment_file()
    url = os.environ.get("ALCE_CVAT_URL", default_url)
    token = os.environ.get("ALCE_CVAT_ACCESS_TOKEN")
    if token:
        return make_client(url, access_token=token)
    username = os.environ.get("ALCE_CVAT_USERNAME")
    password = os.environ.get("ALCE_CVAT_PASSWORD")
    if not (username and password):
        raise RuntimeError(
            "CVAT credentials missing: set ALCE_CVAT_ACCESS_TOKEN or "
            "ALCE_CVAT_USERNAME / ALCE_CVAT_PASSWORD in .env"
        )
    return make_client(url, credentials=(username, password))


def with_retries(action: Callable, maximum_retries: int, backoff_seconds: float):
    for attempt in range(maximum_retries + 1):
        try:
            return action()
        except (ConnectionError, TimeoutError, OSError):
            if attempt == maximum_retries:
                raise
            time.sleep(backoff_seconds * 2**attempt)
    raise AssertionError("unreachable")


class CvatAdapter:
    def __init__(self, client, settings: CvatSettings, project_name: str | None = None):
        self.client = client
        self.settings = settings
        self.project_name = project_name or settings.project_name

    @property
    def is_sandbox(self) -> bool:
        return self.project_name.endswith(SIMULATED_MARKER)

    def ensure_project(self):
        from cvat_sdk.api_client import models

        for project in self.client.projects.list():
            if project.name == self.project_name:
                names = {label.name for label in project.get_labels()}
                if names != set(BDD_CLASSES):
                    raise RuntimeError(
                        f"project {self.project_name} labels {sorted(names)} differ from BDD"
                    )
                return project
        return self.client.projects.create(
            models.ProjectWriteRequest(
                name=self.project_name,
                labels=[
                    models.PatchedLabelRequest(name=name, type="rectangle") for name in BDD_CLASSES
                ],
            )
        )

    def find_task(self, name: str):
        matches = [task for task in self.client.tasks.list() if task.name == name]
        if len(matches) > 1:
            raise RuntimeError(f"several CVAT tasks named {name}: resolve by hand")
        return matches[0] if matches else None

    def create_routed_tasks(
        self,
        plans: list[RoutedTaskPlan],
        prelabels: pd.DataFrame,
        image_sizes: dict[str, tuple[int, int]],
    ) -> list[FrameMapping]:
        """Create (or reuse) each task, import pre-labels once, return the frame mapping."""
        from cvat_sdk.api_client import models
        from cvat_sdk.core.proxies.tasks import ResourceType

        project = self.ensure_project()
        mappings: list[FrameMapping] = []
        for plan in plans:
            task = self.find_task(plan.name)
            if task is None:
                task = with_retries(
                    lambda plan=plan: self.client.tasks.create_from_data(
                        spec=models.TaskWriteRequest(
                            name=plan.name,
                            project_id=project.id,
                            segment_size=self.settings.segment_size,
                        ),
                        resource_type=ResourceType.LOCAL,
                        resources=list(plan.image_paths),
                        data_params={
                            "sorting_method": "lexicographical",
                            "image_quality": self.settings.image_quality,
                        },
                    ),
                    self.settings.maximum_retries,
                    self.settings.backoff_seconds,
                )
            frame_names = [frame.name for frame in task.get_meta().frames]
            image_id_by_file_name = {
                Path(path).name: image_id
                for image_id, path in zip(plan.image_ids, plan.image_paths, strict=True)
            }
            frame_image_ids = [image_id_by_file_name[Path(name).name] for name in frame_names]
            if plan.import_prelabels:
                self.import_predictions(task, frame_image_ids, prelabels, image_sizes)
            job_ranges = [(job.id, job.start_frame, job.stop_frame) for job in task.get_jobs()]
            mappings += map_frames_to_jobs(
                task.id, plan.route, frame_names, image_id_by_file_name, job_ranges
            )
        return mappings

    def import_predictions(
        self,
        task,
        frame_image_ids: list[str],
        boxes: pd.DataFrame,
        image_sizes: dict[str, tuple[int, int]],
        ground_truth: bool = False,
    ) -> int:
        """Import rectangles only into a task without annotations; returns boxes imported."""
        from cvat_sdk.api_client import models

        if ground_truth and not self.is_sandbox:
            raise PermissionError("GT may only be uploaded to the SIMULATED sandbox project")
        existing = task.get_annotations()
        if existing.shapes:
            return 0  # already imported (retry after a partial run): never duplicate boxes
        label_ids = {label.name: label.id for label in task.get_labels()}
        shapes = shapes_for_frames(frame_image_ids, boxes, image_sizes, label_ids)
        if shapes:
            task.update_annotations(
                models.PatchedLabeledDataRequest(
                    shapes=[models.LabeledShapeRequest(**shape) for shape in shapes]
                )
            )
        return len(shapes)

    def sync_task_status(self, task_names: list[str]) -> pd.DataFrame:
        rows = []
        for name in task_names:
            task = self.find_task(name)
            if task is None:
                rows.append({"task_name": name, "task_id": None, "status": "missing"})
                continue
            for job in task.get_jobs():
                rows.append(
                    {
                        "task_name": name,
                        "task_id": task.id,
                        "job_id": job.id,
                        "stage": job.stage,
                        "state": job.state,
                    }
                )
        return pd.DataFrame(rows)

    def task_names_of_batch(self, batch_id: str) -> list[str]:
        """Names of the tasks created for one batch (task names start with alce-<batch>-)."""
        prefix = f"{TASK_NAME_PREFIX}-{batch_id}-"
        return sorted(
            task.name for task in self.client.tasks.list() if task.name.startswith(prefix)
        )

    def export_annotations(self, task_name: str, output_file: Path, export_format: str) -> Path:
        task = self.find_task(task_name)
        if task is None:
            raise FileNotFoundError(f"no CVAT task {task_name}")
        task.export_dataset(export_format, str(output_file), include_images=False)
        return Path(output_file)
