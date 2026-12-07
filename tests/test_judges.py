"""Jev adapter with a fake transport: request shape, retries, fallback, cache (no network)."""

import json
from pathlib import Path

import pytest
from PIL import Image

from alce.judges.cache import JudgmentCache
from alce.judges.jev_adapter import JevClient, JevSettings
from alce.judges.overlay import overlay_scale_check, render_overlay
from alce.judges.questions import JUDGMENT_FIELDS, build_request_body, normalize_answers

FIXTURE_IMAGE = next((Path(__file__).parent / "fixtures" / "bdd" / "images").glob("*.jpg"))
ANSWERS = {
    "missing": {"type": "noul", "noul": 0.7},
    "many_missing": {"type": "noul", "noul": 0.2},
    "extra_box": {"type": "noul", "noul": 0.1},
    "localization": {"type": "noul", "noul": 0.4},
    "wrong_class": {"type": "noul", "noul": 0.05},
    "needs_fix": {"type": "noul", "noul": 0.9},
    "route": {
        "type": "choice",
        "choice": "correction",
        "probabilities": {"accept": 0.1, "correction": 0.7, "manual": 0.2},
    },
}
OK_BODY = json.dumps(
    {"model": "jev-1.14.0", "answers": ANSWERS, "usage": {"input_tokens": 900, "output_tokens": 9}}
).encode()


def settings(**changes) -> JevSettings:
    values = dict(
        base_url="https://api.typesafe.ai", endpoint="/v1/systemone", model="jev-1.14.0",
        api_key_environment_variable="TYPESAFE_API_KEY",
        image_opt_in_header="TypeSafe-Danger-Zone-Images", send_image=True,
        include_base_scores=True, timeout_seconds=5, maximum_retries=2, backoff_seconds=1.0,
        image_maximum_side=1568, image_jpeg_quality=80, many_missing_threshold=3,
    )  # fmt: skip
    return JevSettings(**(values | changes))


class FakeTransport:
    def __init__(self, responses):
        self.responses = list(responses)
        self.requests = []

    def __call__(self, url, headers, body, timeout):
        self.requests.append({"url": url, "headers": headers, "body": json.loads(body)})
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response


def evaluate(client, image_id="img"):
    return client.evaluate(
        image_id, FIXTURE_IMAGE, "sha-" + image_id, [[10, 10, 200, 200]], [2], [0.8],
        {"quality": 0.8, "p_bad": 0.6},
    )  # fmt: skip


@pytest.fixture(autouse=True)
def api_key(monkeypatch):
    monkeypatch.setenv("TYPESAFE_API_KEY", "test-key")


def test_successful_call_is_normalized_and_cached(tmp_path):
    transport = FakeTransport([(200, {}, OK_BODY)])
    client = JevClient(settings(), JudgmentCache(tmp_path / "cache.jsonl"), transport)
    record = evaluate(client)
    assert record["status"] == "ok" and record["version"] == "jev-1.14.0"
    assert record["normalized_judgments"]["p_missing"] == 0.7
    assert record["normalized_judgments"]["p_route_correction"] == 0.7
    request = transport.requests[0]
    assert request["url"] == "https://api.typesafe.ai/v1/systemone"
    assert request["headers"]["TypeSafe-Danger-Zone-Images"] == "true"
    assert request["headers"]["Authorization"] == "Bearer test-key"
    body = request["body"]
    assert body["model"] == "jev-1.14.0"
    assert body["state"]["prelabel_overlay"] in body["assets"]  # every asset is referenced
    assert body["assets"]["prelabel_overlay"]["format"] == "jpg"
    # cache: the second call needs no request, and the key never reaches the file
    again = evaluate(JevClient(settings(), JudgmentCache(tmp_path / "cache.jsonl"), transport))
    assert again["from_cache"] and len(transport.requests) == 1
    assert "test-key" not in (tmp_path / "cache.jsonl").read_text(encoding="utf-8")


def test_rate_limit_is_retried_with_retry_after(tmp_path):
    sleeps = []
    transport = FakeTransport([(429, {"Retry-After": "3"}, b"{}"), (200, {}, OK_BODY)])
    client = JevClient(settings(), JudgmentCache(tmp_path / "c.jsonl"), transport, sleeps.append)
    assert evaluate(client)["status"] == "ok"
    assert sleeps == [3.0]


def test_bad_request_is_not_retried_and_has_no_judgment(tmp_path):
    transport = FakeTransport([(400, {}, b'{"error": "flag"}')])
    client = JevClient(settings(), JudgmentCache(tmp_path / "c.jsonl"), transport, lambda _: None)
    record = evaluate(client)
    assert record["status"] == "error:400" and len(transport.requests) == 1
    assert all(record["normalized_judgments"][name] is None for name in JUDGMENT_FIELDS)


def test_timeouts_fall_back_after_retries(tmp_path):
    transport = FakeTransport([TimeoutError(), TimeoutError(), TimeoutError()])
    client = JevClient(settings(), JudgmentCache(tmp_path / "c.jsonl"), transport, lambda _: None)
    assert evaluate(client)["status"] == "timeout"
    assert len(transport.requests) == 3
    # failures are not reused from the cache: the next run tries again
    retry = FakeTransport([(200, {}, OK_BODY)])
    client = JevClient(settings(), JudgmentCache(tmp_path / "c.jsonl"), retry)
    assert evaluate(client)["status"] == "ok"


def test_text_only_mode_sends_no_image_and_no_opt_in(tmp_path):
    transport = FakeTransport([(200, {}, OK_BODY)])
    client = JevClient(
        settings(send_image=False, include_base_scores=False),
        JudgmentCache(tmp_path / "c.jsonl"),
        transport,
    )
    evaluate(client)
    request = transport.requests[0]
    assert "assets" not in request["body"]
    assert "TypeSafe-Danger-Zone-Images" not in request["headers"]
    assert "statistical_estimate" not in request["body"]["state"]


def test_missing_api_key_raises(monkeypatch, tmp_path):
    monkeypatch.delenv("TYPESAFE_API_KEY")
    client = JevClient(settings(), JudgmentCache(tmp_path / "c.jsonl"), FakeTransport([]))
    with pytest.raises(RuntimeError, match="TYPESAFE_API_KEY"):
        evaluate(client)


def test_overlay_fits_api_limits():
    with Image.open(FIXTURE_IMAGE) as image:
        overlay = render_overlay(image, [[0, 0, 100, 100]], [9], maximum_side=1568)
    assert overlay_scale_check(overlay, 1568)


def test_request_never_contains_ground_truth_fields():
    body = build_request_body("jev-1.14.0", [{"id": 1, "class": "car"}], 3, None)
    text = json.dumps(body).lower()
    for forbidden in ("ground", "oracle", "n_add", "target"):
        assert forbidden not in text


def test_normalize_handles_missing_answers():
    assert normalize_answers({})["p_missing"] is None


def test_judgments_of_one_setting_never_mix_with_another():
    from alce.judges.cache import jev_setting_name, latest_judgments_by_image

    def record(image_id, status, send_image, include_base_scores=True, model="jev-1.14.0"):
        return {
            "image_id": image_id,
            "status": status,
            "requested_model": model,
            "send_image": send_image,
            "include_base_scores": include_base_scores,
        }

    records = [
        record("a", "error:500", True),
        record("a", "ok", True),
        record("a", "error:529", True),  # a later failure does not hide the success
        record("b", "ok", False),  # text-only: another setting
        record("c", "ok", True, model="jev-1.13.0"),  # another model
        record("d", "ok", True, include_base_scores=False),
    ]
    chosen = latest_judgments_by_image(records, "jev-1.14.0", True, True)
    assert set(chosen) == {"a"} and chosen["a"]["status"] == "ok"
    assert set(latest_judgments_by_image(records, "jev-1.14.0", False, True)) == {"b"}
    assert set(latest_judgments_by_image(records, "jev-1.14.0", True, False)) == {"d"}
    assert jev_setting_name(True, True) == "image_scores"
    assert jev_setting_name(False, False) == "text_blind"


def test_usage_summary_counts_failures_latency_and_tokens():
    from alce.judges.cache import usage_summary

    records = [
        {"status": "ok", "latency_ms": 100, "token_usage": {"input_tokens": 10}, "version": "v"},
        {"status": "ok", "latency_ms": 300, "token_usage": {"input_tokens": 5}, "version": "v"},
        {"status": "timeout", "latency_ms": 60000, "token_usage": None, "version": None},
    ]
    summary = usage_summary(records)
    assert summary["call_count"] == 3
    assert summary["failure_rate"] == pytest.approx(1 / 3)
    assert summary["latency_ms_median"] == 300
    assert summary["token_usage_total"] == {"input_tokens": 15}
    assert usage_summary([]) == {"call_count": 0}


def test_overlay_draws_inverted_boxes_without_failing():
    image = Image.new("RGB", (1280, 720))
    overlay = render_overlay(image, [[120, 50, 100, 90], [10, 10, 40, 40]], [2, 0], 1568)
    assert overlay.size == (1280, 720)
