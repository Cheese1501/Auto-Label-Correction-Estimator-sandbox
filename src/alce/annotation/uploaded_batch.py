"""Persist uploaded batches and send their frozen assignments to the CVAT adapter."""

from __future__ import annotations

import json
import os
import re
from collections import defaultdict
from collections.abc import Callable
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from threading import Lock
from uuid import uuid4

import pandas as pd

from alce.annotation.cvat_adapter import CvatAdapter, CvatSettings, connect_to_cvat
from alce.annotation.formats import plan_routed_tasks
from alce.configuration import read_environment_file
from alce.data.schema import CLASS_ID_BY_NAME, ROUTE_CORRECTION

_batch_locks = defaultdict(Lock)


def read_batch(directory: Path) -> dict:
    return json.loads((directory / "batch.json").read_text(encoding="utf-8"))


def save_batch(directory: Path, batch: dict) -> None:
    """Replace the report atomically so an interrupted write leaves the last result readable."""
    temporary = directory / f"{uuid4().hex}.tmp"
    try:
        temporary.write_text(
            json.dumps(batch, ensure_ascii=False, allow_nan=False), encoding="utf-8"
        )
        temporary.replace(directory / "batch.json")
    finally:
        temporary.unlink(missing_ok=True)


def assignment_route(batch: dict, answer: dict) -> str:
    return ROUTE_CORRECTION if batch["workflow"] == "always_correct" else answer["route"]


def analyse_batch(
    directory: Path,
    predict: Callable[[bytes, str, str, str], dict],
    on_error: type[Exception],
    progress: Callable[[int, int], None],
) -> None:
    """Keep successful predictions across retries and save the result after every image."""
    with _batch_locks[directory]:
        batch = read_batch(directory)
        if batch.get("cvat") or batch.get("cvat_started_at"):
            raise ValueError("Lô đã bắt đầu gửi sang CVAT. Hãy tạo lô mới để phân tích lại.")
        for index, image in enumerate(batch["images"], start=1):
            if image.get("stored_name") and not image.get("answer"):
                try:
                    image["answer"] = predict(
                        (directory / image["stored_name"]).read_bytes(),
                        image["stored_name"],
                        image["image_id"],
                        batch["cost_profile"],
                    )
                    image["error"] = None
                except (on_error, OSError) as error:
                    image["error"] = str(error)
                save_batch(directory, batch)
            progress(index, len(batch["images"]))
        batch["finished"] = True
        save_batch(directory, batch)


def cvat_destination() -> str:
    read_environment_file()
    return (
        os.environ.get("ALCE_CVAT_URL") or CvatSettings.from_configuration().default_url
    ).rstrip("/")


def send_batch_to_cvat(directory: Path, sandbox: bool = False) -> dict:
    """Upload successfully analysed images and persist their CVAT task and job IDs."""
    with _batch_locks[directory]:
        batch = read_batch(directory)
        if batch.get("cvat"):
            return batch["cvat"]
        images = [image for image in batch["images"] if image.get("answer")]
        if not batch.get("finished") or not images:
            raise ValueError("Cần hoàn tất phân tích và có ít nhất một ảnh thành công.")
        settings = CvatSettings.from_configuration()
        project = settings.sandbox_project_name if sandbox else settings.project_name
        url = cvat_destination()
        if batch.get("cvat_url", url) != url or batch.get("cvat_project", project) != project:
            raise ValueError("Dùng địa chỉ và dự án CVAT ban đầu để gửi tiếp lô này.")
        decisions = pd.DataFrame(
            [
                {"image_id": image["image_id"], "route": assignment_route(batch, image["answer"])}
                for image in images
            ]
        )
        manifest = pd.DataFrame(
            [
                {"image_id": image["image_id"], "path": str(directory / image["stored_name"])}
                for image in images
            ]
        )
        version = re.sub(r"[^a-zA-Z0-9_.-]", "-", images[0]["answer"]["model_version"])[:40]
        plans = plan_routed_tasks(decisions, manifest, batch["id"], version)
        boxes = pd.DataFrame(
            [
                [image["image_id"], CLASS_ID_BY_NAME[box["class_name"]], *box["box_xyxy"]]
                for image in images
                for box in image["answer"].get("prelabels", [])
            ],
            columns=["image_id", "class_id", "x1", "y1", "x2", "y2"],
        )
        sizes = {image["image_id"]: (image["width"], image["height"]) for image in images}
        with connect_to_cvat(url) as client:
            batch["cvat_url"] = url
            batch["cvat_project"] = project
            batch["cvat_started_at"] = batch.get("cvat_started_at") or utc_now()
            save_batch(directory, batch)
            adapter = CvatAdapter(client, settings, project_name=project)
            mappings = adapter.create_routed_tasks(plans, boxes, sizes)
        if {mapping.image_id for mapping in mappings} != set(sizes):
            raise RuntimeError("CVAT returned an incomplete image mapping for this batch")
        task_ids = {mapping.route: mapping.task_id for mapping in mappings}
        batch["cvat"] = {
            "url": url,
            "project": project,
            "tasks": [
                {"id": task_ids[plan.route], "name": plan.name, "route": plan.route}
                for plan in plans
            ],
            "images": [asdict(mapping) for mapping in mappings],
        }
        save_batch(directory, batch)
        return batch["cvat"]


def refresh_cvat_status(directory: Path) -> None:
    with _batch_locks[directory]:
        batch = read_batch(directory)
        cvat = batch["cvat"]
        if cvat["url"] != cvat_destination():
            raise ValueError("Địa chỉ CVAT đang cấu hình khác với máy chủ đã nhận lô.")
        settings = CvatSettings.from_configuration()
        with connect_to_cvat(cvat["url"]) as client:
            adapter = CvatAdapter(client, settings, project_name=cvat["project"])
            jobs = adapter.sync_task_status([task["name"] for task in cvat["tasks"]])
        cvat["jobs"] = json.loads(jobs.to_json(orient="records"))
        cvat["checked_at"] = utc_now()
        save_batch(directory, batch)


def utc_now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def record_batch_review(
    directory: Path, minutes: float, reviewed: int, first_pass: int, reworked: int
) -> None:
    with _batch_locks[directory]:
        batch = read_batch(directory)
        sent = len(batch.get("cvat", {}).get("images", []))
        if not (0 < reviewed <= sent and 0 <= first_pass <= reviewed and 0 <= reworked <= reviewed):
            raise ValueError("Kiểm tra số ảnh đã duyệt, đạt lần đầu và phải sửa lại.")
        if minutes <= 0:
            raise ValueError("Nhập thời gian thao tác thực tế lớn hơn 0.")
        batch["review"] = {
            "minutes": minutes,
            "reviewed": reviewed,
            "first_pass": first_pass,
            "reworked": reworked,
            "recorded_at": utc_now(),
        }
        save_batch(directory, batch)
