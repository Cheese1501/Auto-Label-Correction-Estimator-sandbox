"""ALCE review desk: a small local web app on top of the deployed ALCE V5 API and CVAT.

Flow per image: upload -> ALCE recommendation in plain words (what to do, why, where to look)
-> correct it in CVAT (with a timer) -> results: what was changed, time against the
prediction, and, when the image has BDD ground truth, the real error before and after.

Run:  python -m alce.review_desk.app      (reads review_desk.env in the working directory)
Needs: fastapi, uvicorn, httpx, python-multipart (pip install -e ".[api]" httpx).
"""

import json
import os
from pathlib import Path
from typing import Annotated

from alce.review_desk.compare import (
    Box,
    compare_edits,
    load_truth_labels,
    score_against_truth,
)

STATIC_DIRECTORY = Path(__file__).parent / "static"
PRIMARY_TARGET = "0.05"
REGION_LABEL = "alce_check_region"
GUIDANCE_LABEL = "alce_guidance"


def read_settings(environment_file: Path = Path("review_desk.env")) -> dict:
    """Server addresses and logins from environment variables or a KEY=VALUE file."""
    values = {}
    if environment_file.is_file():
        for line in environment_file.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                key, value = line.split("=", 1)
                values[key.strip()] = value.strip()
    for key in list(values) + [
        "ALCE_URL",
        "ALCE_USERNAME",
        "ALCE_PASSWORD",
        "CVAT_URL",
        "CVAT_USERNAME",
        "CVAT_PASSWORD",
        "TRUTH_LABELS",
        "UPLOAD_LOG",
    ]:
        if os.environ.get(key):
            values[key] = os.environ[key]
    values.setdefault("TRUTH_LABELS", "tests/fixtures/bdd/labels.json")
    values.setdefault("UPLOAD_LOG", str(Path.home() / ".alce_review_desk" / "uploads.json"))
    return values


class UploadLog:
    """image_id -> original file name (to find ground truth by name); kept on disk."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.names = json.loads(self.path.read_text()) if self.path.is_file() else {}

    def add(self, image_id: str, file_name: str) -> None:
        self.names[image_id] = file_name
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.names, indent=1))

    def stem(self, image_id: str) -> str | None:
        name = self.names.get(image_id)
        return Path(name).stem if name else None


def image_summary(item: dict, detail: dict) -> dict:
    """Plain-language recommendation of one image from the batch plan item and its analysis."""
    targets = (detail.get("quality_constrained") or {}).get("targets") or []
    primary = next((t for t in targets if t.get("is_primary")), targets[0] if targets else {})
    quality = detail.get("quality_constrained") or {}
    weighted_objects = quality.get("predicted_weighted_objects") or 0
    unreviewed = quality.get("predicted_unreviewed_weighted_errors") or 0
    operations = detail.get("expected_operations") or {}
    keys = set(primary.get("region_keys_to_check") or [])
    regions = [
        {"key": region["region_key"], "box": region["xyxy"]}
        for region in (detail.get("missing") or {}).get("regions") or []
        if region["region_key"] in keys
    ]
    alternatives = primary.get("alternatives") or {}
    assisted = alternatives.get("assisted") or {}
    return {
        "image_id": item["image_id"],
        "decision": item["decision"],
        "option_text": item.get("option_text"),
        "width": (detail.get("image") or {}).get("width"),
        "height": (detail.get("image") or {}).get("height"),
        "size_warning": item.get("size_warning"),
        "machine_boxes": [
            box["xyxy"] + [box["class_name"], round(box.get("confidence") or 0, 2)]
            for box in detail.get("boxes") or []
        ],
        "regions": regions,
        "expected_missing": round(operations.get("add") or 0, 1),
        "expected_wrong": round(
            (operations.get("delete") or 0)
            + (operations.get("resize") or 0)
            + (operations.get("relabel") or 0),
            1,
        ),
        "expected_objects": round(operations.get("ground_truth_objects") or 0, 1),
        "initial_error_rate": unreviewed / weighted_objects if weighted_objects else None,
        "predicted_seconds": item.get("predicted_workload"),
        "predicted_error_rate": item.get("predicted_weighted_error_rate"),
        "correction_seconds": assisted.get("predicted_workload"),
        "correction_error_rate": assisted.get("predicted_weighted_error_rate"),
        "redraw_seconds": primary.get("manual_option_predicted_workload"),
        "redraw_error_rate": (alternatives.get("manual") or {}).get(
            "predicted_weighted_error_rate"
        ),
        "search_seconds": assisted.get("search_seconds"),
        "box_check_seconds": assisted.get("box_check_seconds"),
    }


def create_app(settings: dict | None = None):
    import httpx
    from fastapi import FastAPI, File, HTTPException, UploadFile
    from fastapi.responses import FileResponse, Response

    settings = settings or read_settings()
    for key in ("ALCE_URL", "CVAT_URL"):
        if not settings.get(key):
            raise SystemExit(f"{key} is not set (review_desk.env or environment variable)")
    alce = httpx.Client(
        base_url=settings["ALCE_URL"].rstrip("/") + "/api",
        auth=(settings.get("ALCE_USERNAME", ""), settings.get("ALCE_PASSWORD", "")),
        timeout=600,
    )
    cvat = httpx.Client(
        base_url=settings["CVAT_URL"].rstrip("/") + "/api",
        auth=(settings.get("CVAT_USERNAME", ""), settings.get("CVAT_PASSWORD", "")),
        timeout=120,
    )
    cvat_web = settings["CVAT_URL"].rstrip("/")
    truth_labels = load_truth_labels(Path(settings["TRUTH_LABELS"]))
    uploads = UploadLog(Path(settings["UPLOAD_LOG"]))
    app = FastAPI(title="ALCE review desk")

    def call(client, method: str, path: str, **kwargs):
        try:
            response = client.request(method, path, **kwargs)
        except httpx.HTTPError as error:
            raise HTTPException(502, f"Không kết nối được máy chủ: {error}") from error
        if response.status_code >= 400:
            raise HTTPException(
                502, f"Máy chủ trả lỗi {response.status_code} cho {path}: {response.text[:200]}"
            )
        return response

    def batch_view(batch_id: str) -> dict:
        view = call(alce, "GET", f"/v5/batches/{batch_id}", params={"target": PRIMARY_TARGET})
        view = view.json()
        images = []
        for item in view["images"]:
            detail = call(alce, "GET", f"/v5/images/{item['image_id']}").json()
            summary = image_summary(item, detail)
            stem = uploads.stem(item["image_id"])
            summary["file_name"] = uploads.names.get(item["image_id"])
            summary["has_truth"] = bool(stem and stem in truth_labels)
            images.append(summary)
        plan = view["plan"]
        return {
            "batch_id": view["batch"]["batch_id"],
            "name": view["batch"]["name"],
            "target": plan["target_weighted_error_rate"],
            "initial_error_rate": plan.get("unreviewed_weighted_error_rate"),
            "proposed": plan["proposed"],
            "fixed": plan["fixed_option"]["predicted"],
            "redraw_all": plan["manual_only"]["predicted"],
            "decision_counts": plan["decision_counts"],
            "images": images,
            "cvat": cvat_links(batch_id),
        }

    def cvat_links(batch_id: str) -> dict:
        """image_id -> CVAT task, job, frame index and URL, for the tasks that exist."""
        plan = call(
            alce, "GET", f"/v5/batches/{batch_id}/cvat", params={"target": PRIMARY_TARGET}
        ).json()
        links = {}
        for task in plan.get("tasks") or []:
            status = task.get("status") or {}
            if not status.get("exists"):
                continue
            task_id = status["task_id"]
            frames = call(cvat, "GET", f"/tasks/{task_id}/data/meta").json()["frames"]
            names = [Path(frame["name"]).name for frame in frames]
            job = (status.get("jobs") or [{}])[0]
            for image in task["images"]:
                frame = names.index(image["frame_name"]) if image["frame_name"] in names else 0
                links[image["image_id"]] = {
                    "task_id": task_id,
                    "job_id": job.get("job_id"),
                    "job_state": job.get("state"),
                    "frame": frame,
                    "url": f"{cvat_web}/tasks/{task_id}/jobs/{job.get('job_id')}?frame={frame}",
                }
        return {"writes_enabled": plan.get("writes_enabled"), "images": links}

    @app.get("/")
    def index():
        return FileResponse(STATIC_DIRECTORY / "index.html")

    @app.post("/api/analyze")
    def analyze(files: Annotated[list[UploadFile], File()]):
        if not files or len(files) > 10:
            raise HTTPException(400, "Chọn từ 1 đến 10 ảnh.")
        payload = [("images", (f.filename, f.file.read(), f.content_type)) for f in files]
        name = f"Bàn kiểm nhãn · {len(files)} ảnh"
        view = call(alce, "POST", "/v5/batches", params={"name": name}, files=payload).json()
        for item, upload in zip(view["images"], files, strict=True):
            uploads.add(item["image_id"], upload.filename)
        return batch_view(view["batch"]["batch_id"])

    @app.get("/api/batch/{batch_id}")
    def batch(batch_id: str):
        return batch_view(batch_id)

    @app.get("/api/image/{image_id}/file")
    def image_file(image_id: str):
        response = call(alce, "GET", f"/v5/images/{image_id}/file")
        return Response(response.content, media_type=response.headers.get("content-type"))

    @app.post("/api/batch/{batch_id}/send")
    def send(batch_id: str):
        call(alce, "POST", f"/v5/batches/{batch_id}/cvat", params={"target": PRIMARY_TARGET})
        return cvat_links(batch_id)

    @app.get("/api/batch/{batch_id}/results")
    def results(batch_id: str):
        view = batch_view(batch_id)
        links = view["cvat"]["images"]
        labels_cache, annotations_cache, output = {}, {}, {}
        for image in view["images"]:
            link = links.get(image["image_id"])
            if not link:
                continue
            task_id = link["task_id"]
            if task_id not in annotations_cache:
                annotations_cache[task_id] = call(
                    cvat, "GET", f"/tasks/{task_id}/annotations"
                ).json()
                labels = call(cvat, "GET", "/labels", params={"task_id": task_id, "page_size": 100})
                labels_cache[task_id] = {lab["id"]: lab["name"] for lab in labels.json()["results"]}
            names = labels_cache[task_id]
            finals = [
                Box(names.get(shape["label_id"], "?"), *shape["points"][:4])
                for shape in annotations_cache[task_id]["shapes"]
                if shape["frame"] == link["frame"]
                and shape["type"] == "rectangle"
                and names.get(shape["label_id"]) not in (REGION_LABEL, GUIDANCE_LABEL)
            ]
            machine = [Box(b[4], *b[:4]) for b in image["machine_boxes"]]
            if image["decision"] == "manual_annotation":
                machine_sent: list[Box] = []
            else:
                machine_sent = machine
            entry = {
                "job_state": link["job_state"],
                "edits": compare_edits(machine_sent, finals),
                "final_boxes": [b.as_list() + [b.label] for b in finals],
            }
            stem = uploads.stem(image["image_id"])
            if stem and stem in truth_labels:
                truth = truth_labels[stem]
                entry["truth"] = {
                    "before": score_against_truth(machine, truth),
                    "after": score_against_truth(finals, truth),
                    "truth_boxes": [b.as_list() + [b.label] for b in truth],
                }
            output[image["image_id"]] = entry
        return {"images": output}

    return app


def main() -> None:
    import uvicorn

    port = int(os.environ.get("PORT", "8600"))
    print(f"ALCE review desk: http://127.0.0.1:{port}")
    uvicorn.run(create_app(), host="127.0.0.1", port=port)


if __name__ == "__main__":
    main()
