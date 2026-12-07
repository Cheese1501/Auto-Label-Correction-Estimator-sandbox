"""Pure helpers for the CVAT adapter: task naming, routed batches, rectangle shapes, the
image <-> task <-> frame <-> job mapping and the route sidecar (PROJECT_PLAN §9.2)."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from alce.data.schema import BDD_CLASSES, ROUTE_ACCEPT, ROUTE_CORRECTION, ROUTE_MANUAL, ROUTES

BUSINESS_STATUS = {
    ROUTE_ACCEPT: "auto_accepted_candidate",  # not reviewed by a person
    ROUTE_CORRECTION: "pending_correction",
    ROUTE_MANUAL: "pending_manual",
}
TASK_NAME_PREFIX = "alce"


def task_name(batch_id: str, route: str, model_version: str) -> str:
    """Idempotency key: one task per (batch, route, model version)."""
    if route not in ROUTES:
        raise ValueError(f"unknown route {route}")
    return f"{TASK_NAME_PREFIX}-{batch_id}-{route.lower()}-{model_version}"


@dataclass(frozen=True)
class RoutedTaskPlan:
    name: str
    route: str
    image_ids: tuple[str, ...]
    image_paths: tuple[str, ...]
    import_prelabels: bool


def plan_routed_tasks(
    decisions: pd.DataFrame, manifest: pd.DataFrame, batch_id: str, model_version: str
) -> list[RoutedTaskPlan]:
    """One task per non-empty route; MANUAL never gets pre-labels."""
    paths = dict(zip(manifest["image_id"], manifest["path"], strict=True))
    plans = []
    for route in ROUTES:
        image_ids = sorted(decisions.loc[decisions["route"] == route, "image_id"])
        if not image_ids:
            continue
        names = [Path(paths[image_id]).name for image_id in image_ids]
        if len(set(names)) != len(names):
            raise ValueError(f"image file names are not unique in route {route}")
        plans.append(
            RoutedTaskPlan(
                name=task_name(batch_id, route, model_version),
                route=route,
                image_ids=tuple(image_ids),
                image_paths=tuple(paths[image_id] for image_id in image_ids),
                import_prelabels=route != ROUTE_MANUAL,
            )
        )
    return plans


def rectangle_points(box_xyxy: Sequence[float], width: int, height: int) -> list[float]:
    """Pixel xyxy clipped to the image."""
    x1, y1, x2, y2 = (float(value) for value in box_xyxy)
    return [
        float(np.clip(x1, 0, width)),
        float(np.clip(y1, 0, height)),
        float(np.clip(x2, 0, width)),
        float(np.clip(y2, 0, height)),
    ]


def shapes_for_frames(
    frame_image_ids: Sequence[str],
    prelabels: pd.DataFrame,
    image_sizes: dict[str, tuple[int, int]],
    label_ids: dict[str, int],
) -> list[dict]:
    """Rectangle shapes (frame, label_id, points) for every frame's pre-labels."""
    missing = set(BDD_CLASSES) - set(label_ids)
    if missing:
        raise ValueError(f"CVAT project lacks labels {sorted(missing)}")
    boxes_by_image = dict(tuple(prelabels.groupby("image_id", sort=False)))
    shapes = []
    for frame_index, image_id in enumerate(frame_image_ids):
        rows = boxes_by_image.get(image_id)
        if rows is None:
            continue
        width, height = image_sizes[image_id]
        for row in rows.itertuples():
            points = rectangle_points((row.x1, row.y1, row.x2, row.y2), width, height)
            if points[2] <= points[0] or points[3] <= points[1]:
                continue
            shapes.append(
                {
                    "type": "rectangle",
                    "frame": frame_index,
                    "label_id": label_ids[BDD_CLASSES[int(row.class_id)]],
                    "points": points,
                }
            )
    return shapes


@dataclass(frozen=True)
class FrameMapping:
    image_id: str
    task_id: int
    frame_index: int
    job_id: int
    route: str
    business_status: str


def map_frames_to_jobs(
    task_id: int,
    route: str,
    frame_names: Sequence[str],
    image_id_by_file_name: dict[str, str],
    job_ranges: Sequence[tuple[int, int, int]],
) -> list[FrameMapping]:
    """job_ranges: (job_id, start_frame, stop_frame inclusive) as reported by the server."""
    mappings = []
    for frame_index, frame_name in enumerate(frame_names):
        image_id = image_id_by_file_name[Path(frame_name).name]
        job_ids = [job for job, start, stop in job_ranges if start <= frame_index <= stop]
        if len(job_ids) != 1:
            raise ValueError(f"frame {frame_index} of task {task_id} is in {len(job_ids)} jobs")
        mappings.append(
            FrameMapping(image_id, task_id, frame_index, job_ids[0], route, BUSINESS_STATUS[route])
        )
    return mappings


def write_sidecar(path: Path, mappings: Sequence[FrameMapping], decisions: pd.DataFrame) -> None:
    """ALCE fields CVAT does not have (quality, p_bad, route, reason) next to the mapping."""
    extra = decisions.set_index("image_id")
    records = []
    for mapping in mappings:
        record = asdict(mapping)
        for column in ("quality", "p_bad", "reason", "model_version", "cost_profile"):
            if column in extra.columns:
                value = extra.at[mapping.image_id, column]
                record[column] = value.item() if hasattr(value, "item") else value
        records.append(record)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(records, indent=1), encoding="utf-8")
