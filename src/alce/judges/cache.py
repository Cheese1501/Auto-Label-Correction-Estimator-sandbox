"""Append-only JSONL cache of Jev judgments (PROJECT_PLAN §6.6, §7.2 jev_cache.jsonl).

Key = sha256 of (image sha256, pre-label boxes, question template hash, model, flags), so a
changed image, pre-label, template or model never reuses an old answer. Only successful
judgments are reused; failures are logged but retried on the next run. No API key, no image
bytes are ever written.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


def request_hash(
    image_sha256: str,
    boxes: list[dict],
    template_hash: str,
    model: str,
    send_image: bool,
    include_base_scores: bool,
    base_scores: dict | None,
) -> str:
    canonical = json.dumps(
        {
            "image": image_sha256,
            "boxes": boxes,
            "template": template_hash,
            "model": model,
            "send_image": send_image,
            "base_scores": base_scores if include_base_scores else None,
        },
        sort_keys=True,
    )
    return hashlib.sha256(canonical.encode()).hexdigest()


class JudgmentCache:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.successful: dict[str, dict] = {}
        if self.path.exists():
            with self.path.open(encoding="utf-8") as file:
                for line in file:
                    if line.strip():
                        record = json.loads(line)
                        if record.get("status") == "ok":
                            self.successful[record["request_hash"]] = record

    def get(self, key: str) -> dict | None:
        return self.successful.get(key)

    def append(self, record: dict) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as file:
            file.write(json.dumps(record, sort_keys=True) + "\n")
        if record.get("status") == "ok" and not record.get("from_cache"):
            self.successful[record["request_hash"]] = record


def jev_setting_name(send_image: bool, include_base_scores: bool) -> str:
    """Name of one Jev input setting (ablation of PROJECT_PLAN §8.3)."""
    return f"{'image' if send_image else 'text'}_{'scores' if include_base_scores else 'blind'}"


def read_records(path: Path) -> list[dict]:
    path = Path(path)
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def latest_judgments_by_image(
    records: list[dict], model: str, send_image: bool, include_base_scores: bool
) -> dict[str, dict]:
    """Per image: a successful record of this model and input setting if any, else the last
    failure. Records of other settings are ignored so ablations never mix."""
    chosen: dict[str, dict] = {}
    for record in records:
        if record.get("requested_model") != model:
            continue
        if bool(record.get("send_image", True)) != send_image:
            continue
        if bool(record.get("include_base_scores", True)) != include_base_scores:
            continue
        previous = chosen.get(record["image_id"])
        if record["status"] == "ok" or previous is None or previous["status"] != "ok":
            chosen[record["image_id"]] = record
    return chosen


def usage_summary(records: list[dict]) -> dict:
    """Call count, failure rate, latency and summed token usage of a set of Jev records."""
    import numpy as np

    records = [record for record in records if not record.get("from_cache")]
    if not records:
        return {"call_count": 0}
    latencies = np.array([float(record.get("latency_ms") or 0.0) for record in records])
    tokens: dict[str, float] = {}
    for record in records:
        for key, value in (record.get("token_usage") or {}).items():
            if isinstance(value, int | float) and not isinstance(value, bool):
                tokens[key] = tokens.get(key, 0) + value
    statuses: dict[str, int] = {}
    for record in records:
        statuses[record["status"]] = statuses.get(record["status"], 0) + 1
    return {
        "call_count": len(records),
        "failure_rate": 1.0 - statuses.get("ok", 0) / len(records),
        "status_counts": statuses,
        "latency_ms_median": float(np.median(latencies)),
        "latency_ms_p95": float(np.percentile(latencies, 95)),
        "token_usage_total": tokens,
        "answering_versions": sorted({str(record.get("version")) for record in records}),
    }
