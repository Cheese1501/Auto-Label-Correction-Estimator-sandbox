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
        if record.get("status") == "ok":
            self.successful[record["request_hash"]] = record
