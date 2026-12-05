"""Spike S4 (P0-T5): CVAT task with segment_size=1, pre-label import, job assignment,
and event-log export -> per-job active seconds.

Each team member runs their own local CVAT (decision 2026-12-06), so this script talks
to one server at a time.

Credentials (never committed): environment variables, or a `.env` file at the repo root
  ALCE_CVAT_URL=http://localhost:8080
  ALCE_CVAT_ACCESS_TOKEN=...            (CVAT UI -> profile -> Access tokens), or
  ALCE_CVAT_USERNAME=... / ALCE_CVAT_PASSWORD=...

Usage:
  python spikes/cvat_time_logging.py create      # 10 fixture images, 1 image per job
  (annotate a few jobs in the CVAT UI, time them with a stopwatch)
  python spikes/cvat_time_logging.py export      # events CSV + per-job active seconds
  python spikes/cvat_time_logging.py delete      # remove the task
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import pyarrow.parquet as parquet
from cvat_sdk import make_client
from cvat_sdk.api_client import models
from cvat_sdk.core.downloading import Downloader
from cvat_sdk.core.proxies.tasks import ResourceType

from alce.configuration import load_configuration, resolve_path
from alce.data.class_mapping import BDD_CLASSES

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
FIXTURE_IMAGES = REPOSITORY_ROOT / "tests" / "fixtures" / "bdd" / "images"
TASK_NAME = "alce-spike-s4"
images_per_job = 1  # set by --images-per-job; 1 = one image per job


def task_name() -> str:
    return TASK_NAME if images_per_job == 1 else f"{TASK_NAME}-{images_per_job}-per-job"


IMAGE_COUNT = 10
PAUSE_LIMIT_SECONDS = 60.0  # gaps longer than this are breaks, not work (P3-T1 draft)


def spike_output_directory() -> Path:
    directory = resolve_path("outputs") / "spikes"
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def read_environment_file() -> None:
    path = REPOSITORY_ROOT / ".env"
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def connect():
    read_environment_file()
    url = os.environ.get("ALCE_CVAT_URL", "http://localhost:8080")
    token = os.environ.get("ALCE_CVAT_ACCESS_TOKEN")
    if token:
        return make_client(url, access_token=token)
    username = os.environ.get("ALCE_CVAT_USERNAME")
    password = os.environ.get("ALCE_CVAT_PASSWORD")
    if not (username and password):
        sys.exit("set ALCE_CVAT_ACCESS_TOKEN or ALCE_CVAT_USERNAME/ALCE_CVAT_PASSWORD (.env)")
    return make_client(url, credentials=(username, password))


def find_spike_tasks(client) -> list:
    return [task for task in client.tasks.list() if task.name == task_name()]


def prelabel_shapes(image_names: list[str], frame_by_name: dict[str, int], label_ids: dict):
    """o2o pre-label boxes from yolo_preds.parquet as CVAT rectangles (if the file exists)."""
    predictions_path = resolve_path("outputs") / "yolo_preds.parquet"
    if not predictions_path.is_file():
        print("no yolo_preds.parquet: task created without pre-labels")
        return []
    image_ids = [Path(name).stem for name in image_names]
    predictions = parquet.read_table(
        predictions_path, filters=[("image_id", "in", image_ids), ("is_prelabel", "=", True)]
    ).to_pandas()
    width, height = 1280, 720
    shapes = []
    for row in predictions.itertuples():
        x1, y1 = (row.cx - row.w / 2) * width, (row.cy - row.h / 2) * height
        x2, y2 = (row.cx + row.w / 2) * width, (row.cy + row.h / 2) * height
        shapes.append(
            models.LabeledShapeRequest(
                type="rectangle",
                frame=frame_by_name[f"{row.image_id}.jpg"],
                label_id=label_ids[row.bdd_cls],
                points=[float(x1), float(y1), float(x2), float(y2)],
            )
        )
    return shapes


def create_task() -> None:
    with connect() as client:
        if find_spike_tasks(client):
            sys.exit(f"task '{task_name()}' already exists; run 'delete' first")
        current_user = client.api_client.users_api.retrieve_self()[0]
        image_paths = sorted(FIXTURE_IMAGES.glob("*.jpg"))[:IMAGE_COUNT]
        task = client.tasks.create_from_data(
            spec=models.TaskWriteRequest(
                name=task_name(),
                labels=[
                    models.PatchedLabelRequest(name=name, type="rectangle") for name in BDD_CLASSES
                ],
                segment_size=images_per_job,
            ),
            resource_type=ResourceType.LOCAL,
            resources=[str(path) for path in image_paths],
            data_params={"sorting_method": "lexicographical", "image_quality": 95},
        )
        label_ids = {label.name: label.id for label in task.get_labels()}
        frame_by_name = {
            Path(frame.name).name: index for index, frame in enumerate(task.get_meta().frames)
        }
        shapes = prelabel_shapes([path.name for path in image_paths], frame_by_name, label_ids)
        if shapes:
            task.update_annotations(models.PatchedLabeledDataRequest(shapes=shapes))
        jobs = task.get_jobs()
        for job in jobs:
            client.jobs.retrieve(job.id).update({"assignee": current_user.id})
        print(
            f"task {task.id}: {len(image_paths)} images, {len(jobs)} jobs "
            f"(segment_size={images_per_job}), {len(shapes)} pre-label boxes, "
            f"all jobs assigned to '{current_user.username}'"
        )
        for job in sorted(jobs, key=lambda job: job.start_frame):
            name = next(name for name, frame in frame_by_name.items() if frame == job.start_frame)
            job_url = f"{client.api_map.host}/tasks/{task.id}/jobs/{job.id}"
            print(f"  job {job.id}: frame {job.start_frame} {name}  {job_url}")
        (spike_output_directory() / "s4_task.json").write_text(
            json.dumps({"task_id": task.id, "job_ids": [job.id for job in jobs]}), encoding="utf-8"
        )


def download_events_csv(client, task_id: int, destination: Path) -> None:
    request_id = client.api_client.events_api.create_export(task_id=task_id)[0].rq_id
    request, _ = client.wait_for_completion(request_id, status_check_period=2)
    destination.unlink(missing_ok=True)
    Downloader(client).download_file(request.result_url, destination)


def _parse_timestamp(value: str) -> datetime:
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def compute_job_active_seconds(events: list[dict]) -> dict[int, dict]:
    """Per job that was opened in the UI (has a client `load:job`):
    * active_seconds: gaps between consecutive client events from the first `load:job`,
      dropping gaps > PAUSE_LIMIT_SECONDS (server setup events are ignored);
    * open_to_completed_seconds: first `load:job` -> job state set to completed;
    * cvat_working_seconds: sum of CVAT's own `send:working_time` durations (ms)."""
    events_by_job: dict[int, list[dict]] = defaultdict(list)
    for event in events:
        if event.get("job_id"):
            events_by_job[int(float(event["job_id"]))].append(event)
    results = {}
    for job_id, job_events in events_by_job.items():
        opened = [
            _parse_timestamp(event["timestamp"])
            for event in job_events
            if event["source"] == "client" and event["scope"] == "load:job"
        ]
        if not opened:
            continue  # never opened in the UI
        start = min(opened)
        client_times = sorted(
            _parse_timestamp(event["timestamp"])
            for event in job_events
            if event["source"] == "client" and _parse_timestamp(event["timestamp"]) >= start
        )
        gaps = [
            (later - earlier).total_seconds()
            for earlier, later in zip(client_times[:-1], client_times[1:], strict=True)
        ]
        completed = [
            _parse_timestamp(event["timestamp"])
            for event in job_events
            if event["scope"] == "update:job" and event.get("obj_val") == "completed"
        ]
        results[job_id] = {
            "client_event_count": len(client_times),
            "start": start.isoformat(),
            "end": client_times[-1].isoformat(),
            "active_seconds": sum(gap for gap in gaps if gap <= PAUSE_LIMIT_SECONDS),
            "excluded_pause_count": sum(gap > PAUSE_LIMIT_SECONDS for gap in gaps),
            "open_to_completed_seconds": (
                (min(completed) - start).total_seconds() if completed else float("nan")
            ),
            "cvat_working_seconds": sum(
                float(event["duration"]) / 1000.0
                for event in job_events
                if event["scope"] == "send:working_time"
            ),
        }
    return results


def compute_frame_active_seconds(events: list[dict], first_frame: int = 0) -> dict[int, dict]:
    """Per frame of multi-image jobs: each gap between consecutive client events is credited
    to the frame shown at the start of the gap (frame changes come from `change:frame`
    payload {"from", "to"}); gaps > PAUSE_LIMIT_SECONDS are dropped. Revisits add up."""
    client_events = sorted(
        (event for event in events if event["source"] == "client" and event.get("job_id")),
        key=lambda event: _parse_timestamp(event["timestamp"]),
    )
    opened = [index for index, event in enumerate(client_events) if event["scope"] == "load:job"]
    if not opened:
        return {}
    client_events = client_events[opened[0] :]
    results: dict[int, dict] = defaultdict(
        lambda: {"active_seconds": 0.0, "visit_count": 0, "excluded_pause_count": 0}
    )
    current_frame = first_frame
    results[current_frame]["visit_count"] += 1
    for event, next_event in zip(client_events[:-1], client_events[1:], strict=True):
        if event["scope"] == "change:frame":
            current_frame = int(json.loads(event["payload"])["to"])
            results[current_frame]["visit_count"] += 1
        gap = (
            _parse_timestamp(next_event["timestamp"]) - _parse_timestamp(event["timestamp"])
        ).total_seconds()
        if gap <= PAUSE_LIMIT_SECONDS:
            results[current_frame]["active_seconds"] += gap
        else:
            results[current_frame]["excluded_pause_count"] += 1
    return dict(results)


def export_events() -> None:
    with connect() as client:
        tasks = find_spike_tasks(client)
        if not tasks:
            sys.exit(f"no task '{task_name()}'; run 'create' first")
        task_id = tasks[0].id
        events_path = spike_output_directory() / f"{task_name()}_events.csv"
        download_events_csv(client, task_id, events_path)
    with events_path.open(encoding="utf-8", newline="") as file:
        events = list(csv.DictReader(file))
    print(f"{len(events)} events -> {events_path}")
    if events:
        print(f"columns: {list(events[0])}")
    print("events per scope:", dict(Counter(event["scope"] for event in events).most_common()))
    job_times = compute_job_active_seconds(events)
    times_path = spike_output_directory() / f"{task_name()}_job_times.csv"
    with times_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["job_id", *next(iter(job_times.values()), {}).keys()])
        for job_id, values in sorted(job_times.items()):
            writer.writerow([job_id, *values.values()])
    print(f"per-job times -> {times_path}")
    for job_id, values in sorted(job_times.items()):
        print(
            f"  job {job_id}: {values['client_event_count']:>4} client events  "
            f"active {values['active_seconds']:7.1f} s  "
            f"open->completed {values['open_to_completed_seconds']:7.1f} s  "
            f"CVAT working_time {values['cvat_working_seconds']:7.1f} s  "
            f"pauses {values['excluded_pause_count']}"
        )
    print(f"{len(job_times)} of the task's jobs were opened in the UI")
    if images_per_job > 1:
        frame_times = compute_frame_active_seconds(events)
        frames_path = spike_output_directory() / f"{task_name()}_frame_times.csv"
        with frames_path.open("w", encoding="utf-8", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(["frame", "active_seconds", "visit_count", "excluded_pause_count"])
            for frame, values in sorted(frame_times.items()):
                writer.writerow([frame, *values.values()])
        print(f"per-frame times -> {frames_path}")
        for frame, values in sorted(frame_times.items()):
            print(
                f"  frame {frame}: active {values['active_seconds']:6.1f} s  "
                f"visits {values['visit_count']}  pauses {values['excluded_pause_count']}"
            )
        total = sum(values["active_seconds"] for values in frame_times.values())
        print(f"  sum over frames: {total:.1f} s")


def delete_task() -> None:
    with connect() as client:
        tasks = find_spike_tasks(client)
        for task in tasks:
            task.remove()
        remaining = find_spike_tasks(client)
        print(f"deleted {len(tasks)} task(s); remaining '{task_name()}' tasks: {len(remaining)}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("command", choices=["create", "export", "delete"])
    parser.add_argument("--images-per-job", type=int, default=1)
    arguments = parser.parse_args()
    global images_per_job
    images_per_job = arguments.images_per_job
    command = arguments.command
    load_configuration("data")  # fail early if the package configuration is missing
    {"create": create_task, "export": export_events, "delete": delete_task}[command]()


if __name__ == "__main__":
    main()
