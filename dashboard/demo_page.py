"""Presentation pages for non-technical audiences: Demo, Retake, Model Results, and Evidence."""

from __future__ import annotations

import hashlib
import html
import io
import json
import math
from pathlib import Path

import pandas as pd
import requests
import streamlit as st
from PIL import Image, ImageDraw, UnidentifiedImageError

COST_PROFILE = "base_v1"
REQUEST_TIMEOUT_SECONDS = 120
HEALTH_TIMEOUT_SECONDS = 3
MAXIMUM_UPLOAD_BYTES = 25 * 1024 * 1024

DEFAULT_TIME_PROFILE_SECONDS: dict[str, float] = {
    "scan": 5.0,
    "verify": 2.0,
    "add": 10.0,
    "delete": 1.5,
    "resize": 4.0,
    "relabel": 2.5,
}

# Fallbacks only: the page reads the thresholds tune-gate / calibrate locked in
# models/policy/locked_policy.json (see locked_accept_settings) and uses these when it is missing.
EFFORT_LOW_MAXIMUM = 0.26
EFFORT_MEDIUM_MAXIMUM = 0.41
CRITICAL_MISS_THRESHOLD = 0.10
BAD_PROBABILITY_THRESHOLD = 0.01

PEOPLE_CLASSES = frozenset({"pedestrian", "rider"})
PEOPLE_BOX_COLOR = "#DC2626"
OTHER_BOX_COLOR = "#F59E0B"

ROUTE_OPTIONS = (
    ("ACCEPT", "Duyệt nhanh", "#16A34A"),
    ("CORRECTION", "Sửa nhãn", "#D97706"),
    ("MANUAL", "Vẽ lại từ đầu", "#DC2626"),
)

ROUTE_EXPLANATIONS = {
    "CORRECTION": "Phần lớn khung dùng được, sửa lại nhanh hơn vẽ từ đầu.",
    "MANUAL": "Khung sẵn có quá nhiều lỗi, vẽ lại từ đầu nhanh hơn.",
    "ACCEPT": (
        "Khung có vẻ đủ tốt: người duyệt liếc vài giây rồi xác nhận, "
        "hoặc chuyển sang sửa nếu thấy lỗi."
    ),
}

DEMO_STYLES = """
<style>
[data-testid="stMainBlockContainer"] p,
[data-testid="stMainBlockContainer"] li {
  font-size: 1.125rem;
  line-height: 1.6;
}
[data-testid="stCaptionContainer"] p {
  font-size: 0.875rem !important;
  color: #6B7280;
}
.alce-demo-lead {
  font-size: 1.25rem !important;
  line-height: 1.6;
  color: #374151;
  margin: -0.25rem 0 1.25rem;
}
.alce-flow-row {
  display: flex;
  align-items: center;
  flex-wrap: wrap;
  gap: 0.65rem;
  padding: 0.5rem 0;
}
.alce-flow-box {
  flex: 1 1 180px;
  background: #F8FAF7;
  border: 1px solid #D8DFD4;
  border-radius: 0.9rem;
  padding: 0.9rem 1rem;
  font-size: 1.05rem;
  font-weight: 600;
  color: #1F2937;
  text-align: center;
}
.alce-flow-arrow {
  font-size: 1.4rem;
  font-weight: 700;
  color: #6B7280;
}
.alce-decision-card {
  background: #FFFFFF;
  border: 1px solid #D8DFD4;
  border-radius: 1.15rem;
  padding: 1.25rem;
  margin-bottom: 1rem;
}
.alce-pill-row {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 0.6rem;
  margin-bottom: 0.9rem;
}
.alce-pill {
  border-radius: 999px;
  padding: 0.45rem 0.95rem;
  font-size: 1rem;
  font-weight: 600;
  background: #E5E7EB;
  color: #6B7280;
}
.alce-pill-active {
  padding: 0.65rem 1.3rem;
  font-size: 1.25rem;
  font-weight: 700;
  color: #FFFFFF;
  box-shadow: 0 4px 12px rgba(0, 0, 0, 0.12);
}
.alce-decision-note {
  font-size: 1.15rem;
  color: #1F2937;
  margin: 0;
  line-height: 1.55;
}
.alce-meter-card {
  background: #FFFFFF;
  border: 1px solid #D8DFD4;
  border-radius: 1rem;
  padding: 1rem 1.15rem;
  margin-bottom: 0.85rem;
}
.alce-meter-header {
  display: flex;
  justify-content: space-between;
  align-items: baseline;
  gap: 0.75rem;
  margin-bottom: 0.45rem;
}
.alce-meter-label {
  font-size: 1.05rem;
  font-weight: 600;
  color: #1F2937;
}
.alce-meter-value {
  font-size: 1.55rem;
  font-weight: 700;
  font-variant-numeric: tabular-nums;
  color: #111827;
}
.alce-meter-track {
  height: 10px;
  background: #E5E7EB;
  border-radius: 999px;
  overflow: hidden;
  margin-bottom: 0.5rem;
}
.alce-meter-fill {
  height: 100%;
  border-radius: 999px;
}
.alce-meter-sentence {
  font-size: 1rem;
  color: #4B5563;
  margin: 0;
}
.alce-meter-warning {
  font-size: 1rem;
  font-weight: 600;
  color: #B91C1C;
  margin: 0.35rem 0 0;
}
.alce-summary-box {
  background: #F8FAF7;
  border: 1px solid #D8DFD4;
  border-radius: 1rem;
  padding: 1rem 1.15rem;
  margin-bottom: 0.85rem;
  font-size: 1.08rem;
  line-height: 1.6;
  color: #1F2937;
}
.alce-summary-title {
  font-weight: 700;
  margin-bottom: 0.25rem;
  color: #111827;
}
.alce-caption-small {
  font-size: 0.85rem;
  color: #6B7280;
  margin-top: 0.25rem;
  line-height: 1.45;
}
.alce-metric-card {
  background: #FFFFFF;
  border: 1px solid #D8DFD4;
  border-radius: 1.1rem;
  padding: 1.25rem 1.35rem;
  margin-bottom: 1rem;
  height: 100%;
}
.alce-metric-name {
  font-size: 1.2rem;
  font-weight: 700;
  color: #111827;
  margin-bottom: 0.55rem;
}
.alce-metric-numbers {
  font-size: 1.35rem;
  font-weight: 700;
  font-variant-numeric: tabular-nums;
  color: #1F2937;
  margin-bottom: 0.55rem;
}
.alce-metric-explain {
  font-size: 1.05rem;
  color: #374151;
  margin: 0 0 0.5rem;
  line-height: 1.55;
}
.alce-metric-technical {
  font-size: 0.82rem;
  color: #6B7280;
  margin: 0;
}
.alce-note-card {
  background: #F8FAF7;
  border: 1px solid #D8DFD4;
  border-radius: 1rem;
  padding: 1.15rem 1.35rem;
  margin-bottom: 1rem;
  font-size: 1.1rem;
  line-height: 1.65;
  color: #1F2937;
}
.alce-note-card ul {
  margin: 0;
  padding-left: 1.35rem;
}
.alce-note-card li {
  margin-bottom: 0.45rem;
}
.alce-table-wrap {
  overflow-x: auto;
  margin-bottom: 1rem;
}
.alce-table {
  width: 100%;
  border-collapse: collapse;
  background: #FFFFFF;
  border: 1px solid #D8DFD4;
  border-radius: 0.9rem;
  overflow: hidden;
  font-size: 1.02rem;
}
.alce-table th {
  text-align: left;
  padding: 0.75rem 0.85rem;
  background: #F3F6F1;
  color: #111827;
  font-weight: 700;
  border-bottom: 1px solid #D8DFD4;
}
.alce-table td {
  padding: 0.72rem 0.85rem;
  border-bottom: 1px solid #E5E7EB;
  color: #1F2937;
  vertical-align: top;
  line-height: 1.5;
}
.alce-table tr:last-child td {
  border-bottom: none;
}
.alce-table tr.alce-row-highlight td {
  background: #F0FDF4;
  font-weight: 700;
  color: #111827;
}
.alce-table tr.alce-row-highlight td:first-child {
  border-left: 5px solid #16A34A;
}
.alce-seconds-value {
  font-variant-numeric: tabular-nums;
  white-space: nowrap;
}
.alce-seconds-bar-track {
  height: 8px;
  background: #E5E7EB;
  border-radius: 999px;
  overflow: hidden;
  margin-top: 0.35rem;
  min-width: 90px;
}
.alce-seconds-bar-fill {
  height: 100%;
  border-radius: 999px;
}
.alce-takeaway-box {
  background: #F0FDF4;
  border: 1px solid #BBF7D0;
  border-left: 5px solid #16A34A;
  border-radius: 1rem;
  padding: 1.15rem 1.35rem;
  margin-bottom: 1.25rem;
  font-size: 1.08rem;
  line-height: 1.65;
  color: #1F2937;
}
.alce-takeaway-box ul {
  margin: 0;
  padding-left: 1.35rem;
}
.alce-takeaway-box li {
  margin-bottom: 0.45rem;
}
.alce-formula-card {
  background: #FFFFFF;
  border: 1px solid #D8DFD4;
  border-radius: 1rem;
  padding: 1.05rem 1.25rem;
  margin-bottom: 0.85rem;
}
.alce-formula-title {
  font-size: 1.12rem;
  font-weight: 700;
  color: #111827;
  margin-bottom: 0.45rem;
}
.alce-formula-code {
  font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
  background: #F3F4F6;
  border: 1px solid #E5E7EB;
  border-radius: 0.65rem;
  padding: 0.7rem 0.95rem;
  font-size: 0.98rem;
  color: #111827;
  margin-bottom: 0.55rem;
  line-height: 1.5;
  word-break: break-word;
}
.alce-formula-plain {
  font-size: 1.05rem;
  color: #374151;
  margin: 0;
  line-height: 1.55;
}
.alce-limits-box {
  background: #F3F4F6;
  border: 1px solid #D1D5DB;
  border-radius: 1rem;
  padding: 1.15rem 1.35rem;
  margin-top: 0.5rem;
  margin-bottom: 1rem;
  font-size: 1.05rem;
  line-height: 1.6;
  color: #374151;
}
.alce-limits-title {
  font-size: 1.15rem;
  font-weight: 700;
  color: #111827;
  margin-bottom: 0.5rem;
}
.alce-limits-box ul {
  margin: 0;
  padding-left: 1.35rem;
}
.alce-limits-box li {
  margin-bottom: 0.4rem;
}
.alce-breakdown-heading {
  font-size: 1rem;
  font-weight: 700;
  color: #111827;
  margin: 0.45rem 0 0.25rem;
}
.alce-breakdown-table {
  width: 100%;
  border-collapse: collapse;
  margin: 0 0 0.75rem;
  font-size: 0.95rem;
}
.alce-breakdown-table td {
  padding: 0.38rem 0.5rem;
  border-bottom: 1px solid #E5E7EB;
  color: #1F2937;
}
.alce-breakdown-table td.alce-num {
  text-align: right;
  font-variant-numeric: tabular-nums;
  white-space: nowrap;
}
.alce-breakdown-table tr.alce-total-row td {
  font-weight: 700;
  color: #111827;
  border-top: 2px solid #D8DFD4;
  border-bottom: none;
  background: #F8FAF7;
}
.alce-text-red {
  color: #B91C1C;
  font-weight: 600;
}
.alce-text-green {
  color: #15803D;
  font-weight: 600;
}
.alce-amber-box {
  background: #FFFBEB;
  border: 1px solid #FDE68A;
  border-left: 5px solid #D97706;
  border-radius: 1rem;
  padding: 1.05rem 1.25rem;
  margin-bottom: 1rem;
  font-size: 1.06rem;
  line-height: 1.6;
  color: #78350F;
}
.alce-criteria-card {
  background: #FFFFFF;
  border: 1px solid #D8DFD4;
  border-left: 5px solid #16A34A;
  border-radius: 0.95rem;
  padding: 0.95rem 1.15rem;
  margin-bottom: 0.75rem;
}
.alce-criteria-card-warn {
  border-left-color: #D97706;
  background: #FFFDF7;
}
.alce-criteria-title {
  font-size: 1.1rem;
  font-weight: 700;
  color: #111827;
  margin-bottom: 0.3rem;
}
.alce-criteria-status {
  font-size: 1.02rem;
  color: #374151;
  margin: 0;
  line-height: 1.5;
}
</style>
"""


def inject_demo_styles() -> None:
    """Inject presentation-friendly styles for the demo and results pages."""
    st.markdown(DEMO_STYLES, unsafe_allow_html=True)


@st.cache_data(ttl=10, show_spinner=False)
def check_api_health(api_url: str) -> dict | None:
    """Return the API health JSON payload, or None when unreachable."""
    try:
        response = requests.get(
            f"{api_url.rstrip('/')}/health",
            timeout=HEALTH_TIMEOUT_SECONDS,
        )
        return response.json() if response.ok else None
    except (requests.RequestException, ValueError):
        return None


def request_prediction(
    api_url: str,
    image_bytes: bytes,
    file_name: str,
    image_id: str | None,
) -> tuple[dict | None, str | None]:
    """Call POST /predict and return (answer, friendly_error_message)."""
    form_fields = {"cost_profile": COST_PROFILE}
    if image_id:
        form_fields["image_id"] = image_id
    try:
        response = requests.post(
            f"{api_url.rstrip('/')}/predict",
            files={"image": (file_name, image_bytes)},
            data=form_fields,
            timeout=REQUEST_TIMEOUT_SECONDS,
        )
    except requests.ConnectionError:
        return (
            None,
            "Không kết nối được tới máy chủ phân tích. Hãy kiểm tra máy chủ (alce serve).",
        )
    except requests.Timeout:
        return (
            None,
            "Máy chủ phân tích phản hồi quá lâu. Vui lòng thử lại hoặc chọn ảnh nhỏ hơn.",
        )
    except requests.RequestException:
        return None, "Gặp lỗi khi gửi ảnh tới máy chủ phân tích. Vui lòng thử lại."

    if not response.ok:
        return (
            None,
            f"Máy chủ phân tích báo lỗi ({response.status_code}). Vui lòng thử lại.",
        )

    try:
        answer = response.json()
    except ValueError:
        return None, "Không đọc được kết quả trả về từ máy chủ phân tích."

    if not isinstance(answer, dict) or "route" not in answer:
        return None, "Kết quả từ máy chủ phân tích không đúng định dạng."
    return answer, None


def load_sample_entries(root: Path) -> list[dict[str, str]]:
    """Load sample images from data/demo/samples.json or fall back to test fixtures."""
    samples_path = root / "data" / "demo" / "samples.json"
    if samples_path.is_file():
        try:
            raw_entries = json.loads(samples_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            raw_entries = []
        if isinstance(raw_entries, list):
            valid_entries: list[dict[str, str]] = []
            for entry in raw_entries:
                if not isinstance(entry, dict) or not entry.get("path"):
                    continue
                candidate_path = Path(str(entry["path"]))
                if not candidate_path.is_absolute():
                    candidate_path = root / candidate_path
                if candidate_path.is_file():
                    valid_entries.append(
                        {
                            "image_id": str(entry.get("image_id") or candidate_path.stem),
                            "path": str(candidate_path),
                            "caption": str(entry.get("caption") or candidate_path.stem),
                        }
                    )
            if valid_entries:
                return valid_entries

    fixtures_directory = root / "tests" / "fixtures" / "bdd" / "images"
    fixture_paths = sorted(fixtures_directory.glob("*.jpg"))
    return [
        {
            "image_id": fixture_path.stem,
            "path": str(fixture_path),
            "caption": fixture_path.stem,
        }
        for fixture_path in fixture_paths
    ]


@st.cache_data(show_spinner=False)
def load_thumbnail_bytes(image_path_text: str) -> bytes:
    """Create a lightweight JPEG thumbnail for fast grid rendering."""
    with Image.open(image_path_text) as source_image:
        thumbnail = source_image.convert("RGB")
        thumbnail.thumbnail((480, 320))
        buffer = io.BytesIO()
        thumbnail.save(buffer, format="JPEG", quality=85)
    return buffer.getvalue()


def validate_uploaded_image(content: bytes) -> str | None:
    """Return a Vietnamese error message if the uploaded bytes are not a valid JPG/PNG."""
    if len(content) > MAXIMUM_UPLOAD_BYTES:
        return "Tệp ảnh lớn hơn 25 MB. Vui lòng chọn ảnh nhỏ hơn."
    try:
        with Image.open(io.BytesIO(content)) as opened_image:
            image_format = opened_image.format
            opened_image.verify()
    except (UnidentifiedImageError, OSError, SyntaxError, Image.DecompressionBombError):
        return "Không đọc được tệp này như một ảnh. Vui lòng chọn ảnh JPG hoặc PNG."
    if image_format not in ("JPEG", "PNG"):
        return "Chỉ hỗ trợ ảnh JPG hoặc PNG."
    return None


def draw_demo_boxes(image_bytes: bytes, prelabels: list[dict]) -> Image.Image:
    """Draw YOLO prelabel boxes, highlighting people classes in red and others in amber."""
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    drawing = ImageDraw.Draw(image)
    line_width = max(3, image.width // 400)

    other_boxes: list[list[float]] = []
    people_boxes: list[list[float]] = []
    for prelabel in prelabels:
        box_coordinates = prelabel.get("box_xyxy")
        if not isinstance(box_coordinates, list) or len(box_coordinates) != 4:
            continue
        class_name = str(prelabel.get("class_name", "")).strip().lower()
        if class_name in PEOPLE_CLASSES:
            people_boxes.append(box_coordinates)
        else:
            other_boxes.append(box_coordinates)

    for coordinates in other_boxes:
        drawing.rectangle(coordinates, outline=OTHER_BOX_COLOR, width=line_width)
    for coordinates in people_boxes:
        drawing.rectangle(coordinates, outline=PEOPLE_BOX_COLOR, width=line_width)
    return image


def safe_float(value: object) -> float | None:
    """Convert value to a finite float, or return None."""
    if value is None:
        return None
    try:
        numeric_value = float(value)
    except (TypeError, ValueError):
        return None
    return numeric_value if math.isfinite(numeric_value) else None


def clamp_unit(value: float | None) -> float:
    """Clamp a ratio to [0.0, 1.0]."""
    if value is None:
        return 0.0
    return max(0.0, min(1.0, value))


def format_percentage(value: float | None) -> str:
    """Format a [0, 1] probability as a readable percentage."""
    if value is None:
        return "—"
    percentage = value * 100.0
    if 0.0 < percentage < 10.0:
        return f"{percentage:.1f}%"
    return f"{percentage:.0f}%"


def format_metric_number(value: object) -> str:
    """Format a numeric metric cleanly for non-technical slides."""
    numeric_value = safe_float(value)
    if numeric_value is None:
        return "—"
    if numeric_value == int(numeric_value):
        return str(int(numeric_value))
    if abs(numeric_value) >= 10.0:
        return f"{numeric_value:.1f}"
    return f"{numeric_value:.3f}".rstrip("0").rstrip(".")


def build_flow_html() -> str:
    """Build the 4-step horizontal explanation diagram."""
    steps = (
        "1. Ảnh đường phố",
        "2. YOLO vẽ khung sẵn",
        "3. Mô hình đoán lỗi của khung",
        "4. Chọn: Duyệt nhanh / Sửa nhãn / Vẽ lại từ đầu",
    )
    parts = ['<div class="alce-flow-row">']
    for index, step_text in enumerate(steps):
        if index > 0:
            parts.append('<span class="alce-flow-arrow" aria-hidden="true">→</span>')
        parts.append(f'<div class="alce-flow-box">{html.escape(step_text)}</div>')
    parts.append("</div>")
    return "".join(parts)


def build_decision_card_html(route: str) -> str:
    """Build the 3-pill routing decision card."""
    pills_html: list[str] = []
    for route_code, route_label, active_color in ROUTE_OPTIONS:
        escaped_label = html.escape(route_label)
        if route_code == route:
            pills_html.append(
                f'<span class="alce-pill alce-pill-active" '
                f'style="background:{active_color};">{escaped_label}</span>'
            )
        else:
            pills_html.append(f'<span class="alce-pill">{escaped_label}</span>')

    explanation = ROUTE_EXPLANATIONS.get(
        route,
        "Hệ thống đã hoàn tất đánh giá cho ảnh này.",
    )
    return (
        '<div class="alce-decision-card">'
        f'<div class="alce-pill-row">{"".join(pills_html)}</div>'
        f'<p class="alce-decision-note">{html.escape(explanation)}</p>'
        "</div>"
    )


def build_meter_html(
    label: str,
    display_value: str,
    bar_ratio: float,
    bar_color: str,
    sentence: str,
    warning_text: str | None = None,
) -> str:
    """Build one readable horizontal meter card."""
    width_percent = clamp_unit(bar_ratio) * 100.0
    warning_html = (
        f'<p class="alce-meter-warning">{html.escape(warning_text)}</p>' if warning_text else ""
    )
    return (
        '<div class="alce-meter-card">'
        '<div class="alce-meter-header">'
        f'<span class="alce-meter-label">{html.escape(label)}</span>'
        f'<span class="alce-meter-value">{html.escape(display_value)}</span>'
        "</div>"
        '<div class="alce-meter-track" aria-hidden="true">'
        f'<div class="alce-meter-fill" style="width:{width_percent:.1f}%;'
        f'background:{bar_color};"></div>'
        "</div>"
        f'<p class="alce-meter-sentence">{html.escape(sentence)}</p>'
        f"{warning_html}"
        "</div>"
    )


def build_work_summary_text(expected_errors: dict) -> str:
    """Format rounded expected edit operations, hiding items that round to zero."""
    templates = (
        ("add", "Thêm ~{count} khung bị sót"),
        ("delete", "Xóa ~{count} khung thừa"),
        ("resize", "Chỉnh ~{count} khung lệch"),
        ("relabel", "Đổi lớp ~{count} khung"),
    )
    items: list[str] = []
    for key, template in templates:
        numeric_value = safe_float(expected_errors.get(key))
        if numeric_value is None:
            continue
        rounded_count = round(numeric_value)
        if rounded_count > 0:
            items.append(template.format(count=rounded_count))
    if not items:
        return "Gần như không cần chỉnh sửa khung nào."
    return " · ".join(items)


def locked_policy_path(root: Path | None) -> Path | None:
    """models/policy/locked_policy.json: the configured models path, else <root>/models."""
    try:
        from alce.configuration import resolve_path

        return resolve_path("models") / "policy" / "locked_policy.json"
    except Exception:  # dashboard run without the package or paths.yaml
        return None if root is None else root / "models" / "policy" / "locked_policy.json"


def locked_accept_settings(root: Path | None = None) -> dict:
    """Thresholds the page explains ACCEPT with, read from locked_policy.json on every call
    (a newly locked policy shows without a restart). Keys: effort_low_maximum,
    effort_medium_maximum, bad_probability_maximum, critical_miss_maximum, accept_kept
    (None before calibrate) and accept_check (the calibrate record of the base model)."""
    settings = {
        "effort_low_maximum": EFFORT_LOW_MAXIMUM,
        "effort_medium_maximum": EFFORT_MEDIUM_MAXIMUM,
        "bad_probability_maximum": BAD_PROBABILITY_THRESHOLD,
        "critical_miss_maximum": CRITICAL_MISS_THRESHOLD,
        "accept_kept": None,
        "accept_check": {},
        "source": "default",
    }
    path = locked_policy_path(root)
    if path is None or not path.is_file():
        return settings
    try:
        locked = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return settings
    policy = locked.get("policy") or {}
    cuts = locked.get("effort_level_cuts") or {}
    for key, value in (
        ("effort_low_maximum", cuts.get("low_maximum")),
        ("effort_medium_maximum", cuts.get("medium_maximum")),
        ("bad_probability_maximum", policy.get("bad_probability_maximum")),
        ("critical_miss_maximum", policy.get("critical_miss_probability_maximum")),
    ):
        number = safe_float(value)
        if number is not None:
            settings[key] = number
    check = (locked.get("accept_checks") or {}).get("base") or {}
    settings["accept_check"] = check
    settings["accept_kept"] = bool(check["accept_kept"]) if "accept_kept" in check else None
    if "policy" in locked and not policy.get("accept_enabled", True):
        settings["accept_kept"] = False
    settings["source"] = "locked_policy"
    return settings


def percent_text(value: float) -> str:
    return f"{value * 100:.1f}".rstrip("0").rstrip(".") + "%"


def effort_level_details(
    effort_index: float | None, settings: dict | None = None
) -> tuple[str, str, str]:
    """Return (level_label, bar_color, plain_sentence) for effort_index."""
    settings = settings or locked_accept_settings()
    if effort_index is None:
        return "Chưa rõ", "#6B7280", "Chưa ước tính được khối lượng chỉnh sửa."
    if effort_index <= settings["effort_low_maximum"]:
        return "Ít", "#16A34A", "Chỉ cần chỉnh nhẹ một vài khung."
    if effort_index <= settings["effort_medium_maximum"]:
        return "Vừa", "#D97706", "Cần sửa một số khung nhưng vẫn tận dụng được phần lớn."
    return "Nhiều", "#DC2626", "Cần chỉnh sửa rất nhiều khung trên ảnh."


def accept_switched_off_reason(settings: dict) -> str | None:
    """Plain sentence when ACCEPT is off for every image (calibrate check failed or not run)."""
    accept_kept = settings.get("accept_kept")
    if settings.get("source") != "locked_policy" or accept_kept is True:
        return None
    check = settings.get("accept_check") or {}
    if accept_kept is None:
        return (
            "Nhánh duyệt nhanh chưa được bật: chính sách chưa qua bước kiểm tra trên tập "
            "hiệu chuẩn (calibrate), nên hệ thống không đưa ảnh nào vào nhánh duyệt nhanh."
        )
    accepted = check.get("accepted_count")
    upper, limit = safe_float(check.get("upper_bound")), safe_float(check.get("limit"))
    if not accepted:
        detail = "trên tập hiệu chuẩn, ngưỡng đã chọn không đưa được ảnh nào vào nhánh duyệt nhanh"
    elif upper is not None and limit is not None and upper > limit:
        detail = (
            f"trên tập hiệu chuẩn, tỉ lệ giữ nhầm ảnh có lỗi có thể lên tới "
            f"{percent_text(upper)}, vượt giới hạn {percent_text(limit)}"
        )
    else:
        detail = f"trên tập hiệu chuẩn chỉ có {accepted} ảnh được giữ, chưa đủ để kiểm chứng"
    return f"Nhánh duyệt nhanh đang tắt cho mọi ảnh: {detail}."


def blocking_accept_reasons(
    bad_probability: float | None,
    critical_miss_probability: float | None,
    effort_index: float | None,
    settings: dict | None = None,
) -> list[str]:
    """Return plain Vietnamese reasons explaining why ACCEPT was blocked."""
    settings = settings or locked_accept_settings()
    reasons: list[str] = []
    switched_off = accept_switched_off_reason(settings)
    if switched_off:
        reasons.append(switched_off)
    critical_maximum = settings["critical_miss_maximum"]
    bad_maximum = settings["bad_probability_maximum"]
    if critical_miss_probability is not None and critical_miss_probability > critical_maximum:
        reasons.append(f"Nguy cơ sót người trên {percent_text(critical_maximum)}")
    if bad_probability is not None and bad_probability > bad_maximum:
        reasons.append(f"Khả năng có lỗi trên {percent_text(bad_maximum)}")
    if effort_index is not None and effort_index > settings["effort_low_maximum"]:
        reasons.append("Khối lượng sửa không ở mức Ít")
    if not reasons:
        reasons.append("Chưa đủ điều kiện an toàn để duyệt nhanh ảnh này.")
    return reasons


def render_image_selector(root: Path) -> None:
    """Render Step 1: sample thumbnail grid (4 per row) plus file uploader."""
    st.subheader("Bước 1: Chọn ảnh")
    samples = load_sample_entries(root)
    active_source = st.session_state.get("demo_selected_source")

    if samples:
        for row_start in range(0, len(samples), 4):
            row_samples = samples[row_start : row_start + 4]
            columns = st.columns(4, gap="medium")
            for offset, sample in enumerate(row_samples):
                sample_index = row_start + offset
                column = columns[offset]
                with column:
                    st.image(
                        load_thumbnail_bytes(sample["path"]),
                        caption=sample["caption"],
                        width="stretch",
                    )
                    source_key = f"sample:{sample_index}"
                    is_selected = active_source == source_key
                    button_label = "Đang chọn" if is_selected else "Chọn ảnh này"
                    if st.button(
                        button_label,
                        key=f"demo_select_sample_{sample_index}",
                        type="primary" if is_selected else "secondary",
                        width="stretch",
                    ):
                        sample_path = Path(sample["path"])
                        try:
                            image_bytes = sample_path.read_bytes()
                        except OSError:
                            st.error("Không mở được tệp ảnh mẫu này.")
                        else:
                            st.session_state["demo_selected_image_bytes"] = image_bytes
                            st.session_state["demo_selected_image_name"] = sample_path.name
                            st.session_state["demo_selected_image_id"] = sample["image_id"]
                            st.session_state["demo_selected_caption"] = sample["caption"]
                            st.session_state["demo_selected_source"] = source_key
                            st.rerun()
    else:
        st.info("Chưa có ảnh mẫu. Bạn có thể tải ảnh lên bên dưới.")

    uploaded_file = st.file_uploader(
        "Hoặc tải ảnh từ máy tính (JPG, PNG)",
        type=["jpg", "jpeg", "png"],
        key="demo_file_uploader",
    )
    if uploaded_file is not None:
        upload_token = (uploaded_file.name, uploaded_file.size)
        if upload_token != st.session_state.get("demo_last_upload_token"):
            uploaded_bytes = uploaded_file.getvalue()
            validation_error = validate_uploaded_image(uploaded_bytes)
            if validation_error is not None:
                st.error(validation_error)
            else:
                st.session_state["demo_last_upload_token"] = upload_token
                st.session_state["demo_selected_image_bytes"] = uploaded_bytes
                st.session_state["demo_selected_image_name"] = uploaded_file.name
                st.session_state["demo_selected_image_id"] = None
                st.session_state["demo_selected_caption"] = f"Ảnh tải lên: {uploaded_file.name}"
                st.session_state["demo_selected_source"] = f"upload:{uploaded_file.name}"


def load_evidence_payload(root: Path) -> dict | None:
    """Load data/demo/evidence.json and return its dict payload, or None if unavailable."""
    evidence_path = root / "data" / "demo" / "evidence.json"
    if not evidence_path.is_file():
        return None
    try:
        payload = json.loads(evidence_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return payload if isinstance(payload, dict) else None


def load_base_time_profile_seconds(root: Path | None) -> dict[str, float]:
    """Read base_v1 per-action seconds from evidence.json, falling back to defaults."""
    weights = dict(DEFAULT_TIME_PROFILE_SECONDS)
    if root is None:
        return weights
    payload = load_evidence_payload(root)
    if payload is None:
        return weights
    time_profile = payload.get("time_profile")
    rows = time_profile.get("rows") if isinstance(time_profile, dict) else None
    if not isinstance(rows, list):
        return weights
    for row in rows:
        if not isinstance(row, dict):
            continue
        key = row.get("key")
        seconds = safe_float(row.get("seconds"))
        if isinstance(key, str) and key in weights and seconds is not None and seconds >= 0.0:
            weights[key] = seconds
    return weights


def format_unit_seconds(seconds: float) -> str:
    """Format a unit-price seconds value without unnecessary trailing zeros."""
    if seconds == int(seconds):
        return str(int(seconds))
    return f"{seconds:.2f}".rstrip("0").rstrip(".")


def build_time_breakdown_html(
    object_count: int,
    expected_errors: dict,
    route: str,
    unit_seconds: dict[str, float],
) -> tuple[str, str]:
    """Build two per-image cost breakdown tables and a plain-Vietnamese route sentence."""
    add_count = max(0.0, safe_float(expected_errors.get("add")) or 0.0)
    delete_count = max(0.0, safe_float(expected_errors.get("delete")) or 0.0)
    resize_count = max(0.0, safe_float(expected_errors.get("resize")) or 0.0)
    relabel_count = max(0.0, safe_float(expected_errors.get("relabel")) or 0.0)
    predicted_count = max(0.0, float(object_count))

    scan_weight = unit_seconds["scan"]
    verify_weight = unit_seconds["verify"]
    add_weight = unit_seconds["add"]
    delete_weight = unit_seconds["delete"]
    resize_weight = unit_seconds["resize"]
    relabel_weight = unit_seconds["relabel"]

    correction_terms = (
        ("Quét cả ảnh", "1", scan_weight, scan_weight),
        (
            "Xác nhận khung YOLO",
            f"{predicted_count:.1f}",
            verify_weight,
            predicted_count * verify_weight,
        ),
        ("Vẽ thêm khung bị sót", f"{add_count:.1f}", add_weight, add_count * add_weight),
        ("Xóa khung thừa", f"{delete_count:.1f}", delete_weight, delete_count * delete_weight),
        ("Chỉnh khung lệch", f"{resize_count:.1f}", resize_weight, resize_count * resize_weight),
        ("Đổi lớp sai", f"{relabel_count:.1f}", relabel_weight, relabel_count * relabel_weight),
    )
    correction_total = sum(term[3] for term in correction_terms)

    estimated_object_count = max(0.0, predicted_count - delete_count + add_count)
    manual_label = f"Vẽ lại ({predicted_count:.1f} − {delete_count:.1f} + {add_count:.1f} vật)"
    manual_terms = (
        ("Quét cả ảnh", "1", scan_weight, scan_weight),
        (
            manual_label,
            f"{estimated_object_count:.1f}",
            add_weight,
            estimated_object_count * add_weight,
        ),
    )
    manual_total = sum(term[3] for term in manual_terms)

    def render_table(heading: str, terms: tuple[tuple[str, str, float, float], ...], total: float):
        rows_html: list[str] = []
        for label, count_text, weight, subtotal in terms:
            unit_text = format_unit_seconds(weight)
            rows_html.append(
                "<tr>"
                f"<td>{html.escape(label)}</td>"
                f'<td class="alce-num">{html.escape(count_text)} × '
                f"{html.escape(unit_text)} = {subtotal:.1f} giây</td>"
                "</tr>"
            )
        rows_html.append(
            '<tr class="alce-total-row">'
            "<td>Tổng</td>"
            f'<td class="alce-num">{total:.1f} giây</td>'
            "</tr>"
        )
        return (
            f'<div class="alce-breakdown-heading">{html.escape(heading)}</div>'
            f'<table class="alce-breakdown-table"><tbody>{"".join(rows_html)}</tbody></table>'
        )

    tables_html = render_table("Sửa nhãn", correction_terms, correction_total) + render_table(
        "Vẽ lại từ đầu", manual_terms, manual_total
    )

    if route == "CORRECTION":
        if correction_total < manual_total:
            route_sentence = (
                f"Sửa ({correction_total:.1f} giây) < Vẽ lại ({manual_total:.1f} giây) "
                "→ chọn Sửa nhãn."
            )
        else:
            route_sentence = (
                f"Sửa ({correction_total:.1f} giây) so với Vẽ lại ({manual_total:.1f} giây) "
                "→ chọn Sửa nhãn."
            )
    elif route == "MANUAL":
        route_sentence = "Vẽ lại ít tốn hơn hoặc khung quá sai → chọn Vẽ lại từ đầu."
    elif route == "ACCEPT":
        route_sentence = "Bộ khung đạt điều kiện an toàn → chọn Duyệt nhanh."
    else:
        route_sentence = (
            f"Sửa ({correction_total:.1f} giây) so với Vẽ lại ({manual_total:.1f} giây)."
        )

    return tables_html, route_sentence


def render_analysis_result(
    image_bytes: bytes,
    answer: dict,
    root: Path | None = None,
) -> None:
    """Render Step 3: annotated image on the left, plain-Vietnamese cards on the right."""
    st.subheader("Bước 3: Kết quả")
    left_column, right_column = st.columns([1.15, 1.0], gap="large")

    prelabels = answer.get("prelabels")
    prelabel_list = prelabels if isinstance(prelabels, list) else []
    object_count = int(answer.get("n_predictions", len(prelabel_list)))

    with left_column:
        annotated_image = draw_demo_boxes(image_bytes, prelabel_list)
        st.image(
            annotated_image,
            caption=f"YOLO tìm thấy {object_count} vật (đỏ: người)",
            width="stretch",
        )

    route = str(answer.get("route", ""))
    accept_settings = locked_accept_settings(root)
    bad_probability = safe_float(answer.get("p_bad"))
    critical_miss_probability = safe_float(answer.get("p_critical_miss"))
    effort_index = safe_float(answer.get("effort_index"))

    if bad_probability is not None and bad_probability >= 0.7:
        bad_sentence = "Rất dễ có khung bị sót hoặc vẽ sai."
        bad_color = "#DC2626"
    elif bad_probability is not None and bad_probability >= 0.3:
        bad_sentence = "Có khả năng bộ khung cần chỉnh sửa."
        bad_color = "#D97706"
    else:
        bad_sentence = "Bộ khung nhìn chung khá ổn."
        bad_color = "#16A34A"

    critical_miss_above_limit = (
        critical_miss_probability is not None
        and critical_miss_probability > accept_settings["critical_miss_maximum"]
    )
    critical_miss_sentence = (
        "Cần người kiểm tra kỹ các khung quanh người đi bộ."
        if critical_miss_above_limit
        else "Mức rủi ro với người đi bộ đang ở ngưỡng thấp."
    )
    critical_miss_warning = (
        "⚠ Trên 10%: không được duyệt nhanh ảnh này." if critical_miss_above_limit else None
    )
    critical_miss_color = "#DC2626" if critical_miss_above_limit else "#16A34A"

    effort_label, effort_color, effort_sentence = effort_level_details(
        effort_index, accept_settings
    )

    expected_errors = answer.get("expected_errors")
    work_summary = build_work_summary_text(
        expected_errors if isinstance(expected_errors, dict) else {}
    )

    correction_seconds = safe_float(answer.get("proxy_correction_seconds"))
    manual_seconds = safe_float(answer.get("proxy_manual_seconds"))
    correction_text = (
        f"~{round(correction_seconds)} giây" if correction_seconds is not None else "—"
    )
    manual_text = f"~{round(manual_seconds)} giây" if manual_seconds is not None else "—"

    timings_milliseconds = answer.get("timings_ms")
    analysis_seconds_text = ""
    if isinstance(timings_milliseconds, dict):
        numeric_timings = [
            numeric_value
            for raw_value in timings_milliseconds.values()
            if (numeric_value := safe_float(raw_value)) is not None
        ]
        if numeric_timings:
            total_seconds = sum(numeric_timings) / 1000.0
            analysis_seconds_text = f" Phân tích mất {total_seconds:.1f} giây."

    with right_column:
        st.markdown(build_decision_card_html(route), unsafe_allow_html=True)

        st.markdown(
            build_meter_html(
                label="Khả năng bộ khung có lỗi đáng kể",
                display_value=format_percentage(bad_probability),
                bar_ratio=clamp_unit(bad_probability),
                bar_color=bad_color,
                sentence=bad_sentence,
            ),
            unsafe_allow_html=True,
        )
        st.markdown(
            build_meter_html(
                label="Nguy cơ bỏ sót hoặc vẽ sai người đi bộ",
                display_value=format_percentage(critical_miss_probability),
                bar_ratio=clamp_unit(critical_miss_probability),
                bar_color=critical_miss_color,
                sentence=critical_miss_sentence,
                warning_text=critical_miss_warning,
            ),
            unsafe_allow_html=True,
        )
        st.markdown(
            build_meter_html(
                label="Khối lượng sửa",
                display_value=effort_label,
                bar_ratio=clamp_unit(effort_index),
                bar_color=effort_color,
                sentence=effort_sentence,
            ),
            unsafe_allow_html=True,
        )

        st.markdown(
            '<div class="alce-summary-box">'
            '<div class="alce-summary-title">Việc cần làm (ước tính)</div>'
            f"<div>{html.escape(work_summary)}</div>"
            "</div>",
            unsafe_allow_html=True,
        )

        st.markdown(
            '<div class="alce-summary-box">'
            '<div class="alce-summary-title">Thời gian ước tính (mô phỏng)</div>'
            f"<div>Sửa {html.escape(correction_text)} · "
            f"Vẽ lại từ đầu {html.escape(manual_text)}</div>"
            '<div class="alce-caption-small">'
            "Giây mô phỏng từ bảng đơn giá, không phải thời gian đo trên người thật."
            f"{html.escape(analysis_seconds_text)}"
            "</div>"
            "</div>",
            unsafe_allow_html=True,
        )

        with st.expander("Cách tính thời gian cho ảnh này", expanded=False):
            unit_seconds = load_base_time_profile_seconds(root)
            breakdown_html, route_reason_sentence = build_time_breakdown_html(
                object_count=object_count,
                expected_errors=expected_errors if isinstance(expected_errors, dict) else {},
                route=route,
                unit_seconds=unit_seconds,
            )
            st.markdown(breakdown_html, unsafe_allow_html=True)
            st.caption(
                "Số lượng là kỳ vọng do mô hình dự đoán (không nhìn nhãn chuẩn); "
                "giây lấy từ bảng đơn giá mặc định."
            )
            st.markdown(f"**{route_reason_sentence}**")

        if route != "ACCEPT":
            with st.expander("Vì sao không duyệt nhanh?", expanded=False):
                for reason_text in blocking_accept_reasons(
                    bad_probability,
                    critical_miss_probability,
                    effort_index,
                    accept_settings,
                ):
                    st.markdown(f"- {reason_text}")

        if route in ("CORRECTION", "MANUAL"):
            render_cvat_handoff(image_bytes, answer, route)

        model_version = answer.get("model_version")
        if model_version:
            st.caption(f"Phiên bản mô hình: {model_version}")


CVAT_ROUTE_ACTIONS = {
    "CORRECTION": "Mở CVAT: sửa trên khung YOLO có sẵn",
    "MANUAL": "Mở CVAT: vẽ lại từ đầu (ảnh trống)",
}


def send_demo_image_to_cvat(image_bytes: bytes, answer: dict) -> str:
    """Store this one image as an uploaded batch, send it to CVAT, return the job URL.

    Reuses the dashboard batch flow (`send_batch_to_cvat`): CORRECTION tasks carry the YOLO
    pre-labels, MANUAL tasks start empty. No ground truth is sent.
    """
    from uuid import uuid4

    from alce.annotation.uploaded_batch import save_batch, send_batch_to_cvat, utc_now
    from alce.configuration import resolve_path

    batch_id = uuid4().hex[:16]
    directory = resolve_path("data") / "uploaded_batches" / batch_id
    directory.mkdir(parents=True)
    with Image.open(io.BytesIO(image_bytes)) as opened_image:
        width, height = opened_image.size
        extension = ".png" if opened_image.format == "PNG" else ".jpg"
    stored_name = "image_000001" + extension
    (directory / stored_name).write_bytes(image_bytes)
    save_batch(
        directory,
        {
            "id": batch_id,
            "name": f"Demo {answer.get('image_id', batch_id[:6])}",
            "created_at": utc_now(),
            "workflow": "routed",
            "cost_profile": COST_PROFILE,
            "images": [
                {
                    "image_id": "image_000001",
                    "name": stored_name,
                    "error": None,
                    "stored_name": stored_name,
                    "width": width,
                    "height": height,
                    "answer": answer,
                }
            ],
            "finished": True,
        },
    )
    cvat = send_batch_to_cvat(directory)
    mapping = cvat["images"][0]
    return f"{cvat['url']}/tasks/{mapping['task_id']}/jobs/{mapping['job_id']}"


def render_cvat_handoff(image_bytes: bytes, answer: dict, route: str) -> None:
    """Button that sends the analysed image to CVAT, then a link to open its job."""
    links = st.session_state.setdefault("demo_cvat_links", {})
    image_key = hashlib.sha256(image_bytes).hexdigest()
    st.markdown("**Bước 4: Giao cho người gán nhãn trên CVAT**")
    send_clicked = image_key not in links and st.button(
        "Gửi ảnh này sang CVAT", type="primary", key=f"cvat_{image_key[:12]}"
    )
    if send_clicked:
        try:
            with st.spinner("Đang tạo công việc trên CVAT…"):
                links[image_key] = send_demo_image_to_cvat(image_bytes, answer)
        except Exception as error:  # shown to the presenter, never fatal for the page
            st.error(f"Chưa gửi được sang CVAT ({type(error).__name__}): {error}")
            return
    if image_key in links:
        st.link_button(CVAT_ROUTE_ACTIONS[route], links[image_key], type="primary")
        st.caption(
            "CVAT mở job của ảnh này: sửa khung trực tiếp, bấm Save. "
            "Đăng nhập CVAT bằng tài khoản của nhóm."
        )


def show_demo_page(api_url: str, root: Path) -> None:
    """Render the live presentation Demo page."""
    inject_demo_styles()
    st.title("Hệ thống tự đánh giá nhãn ảnh")
    st.markdown(
        '<p class="alce-demo-lead">'
        "YOLO tự vẽ khung sẵn cho ảnh. Hệ thống đoán bộ khung đó cần sửa nhiều hay ít, "
        "rồi chọn cách giao việc cho người gán nhãn."
        "</p>",
        unsafe_allow_html=True,
    )

    with st.expander("Hệ thống làm gì?", expanded=False):
        st.markdown(build_flow_html(), unsafe_allow_html=True)

    health = check_api_health(api_url)
    if health is None:
        st.warning("Chưa kết nối được máy chủ phân tích (alce serve)")

    render_image_selector(root)

    selected_bytes: bytes | None = st.session_state.get("demo_selected_image_bytes")
    selected_name: str = st.session_state.get("demo_selected_image_name", "image.jpg")
    selected_image_id: str | None = st.session_state.get("demo_selected_image_id")
    selected_caption: str | None = st.session_state.get("demo_selected_caption")

    st.divider()
    st.subheader("Bước 2: Phân tích ảnh")
    if selected_caption:
        st.markdown(f"Ảnh đang chọn: **{selected_caption}**")
    else:
        st.info("Hãy chọn một ảnh mẫu ở Bước 1 hoặc tải ảnh từ máy tính.")

    analyse_clicked = st.button(
        "Phân tích ảnh",
        type="primary",
        disabled=selected_bytes is None,
        key="demo_analyse_button",
    )

    if selected_bytes is None:
        return

    image_hash = hashlib.sha256(selected_bytes).hexdigest()
    prediction_cache: dict[str, dict] = st.session_state.setdefault(
        "demo_prediction_cache",
        {},
    )

    if analyse_clicked:
        with st.spinner("Đang phân tích… khoảng 3–5 giây"):
            answer, error_message = request_prediction(
                api_url=api_url,
                image_bytes=selected_bytes,
                file_name=selected_name,
                image_id=selected_image_id,
            )
        if error_message is not None:
            st.error(error_message)
        elif answer is not None:
            prediction_cache[image_hash] = answer

    cached_answer = prediction_cache.get(image_hash)
    if cached_answer is not None:
        st.divider()
        render_analysis_result(selected_bytes, cached_answer, root=root)


def build_metric_card_html(metric: dict) -> str:
    """Build one metric comparison card for the Results page."""
    name = str(metric.get("name", ""))
    explain = str(metric.get("explain", ""))
    technical = str(metric.get("technical", ""))
    before_value = safe_float(metric.get("before"))
    after_value = safe_float(metric.get("after"))
    higher_is_better = bool(metric.get("higher_is_better", True))

    before_text = format_metric_number(before_value)
    after_text = format_metric_number(after_value)

    trend_html = ""
    if before_value is not None and after_value is not None and after_value != before_value:
        improved = after_value > before_value if higher_is_better else after_value < before_value
        trend_html = (
            ' <span style="color:#16A34A;">▲</span>'
            if improved
            else ' <span style="color:#DC2626;">▼</span>'
        )

    technical_html = (
        f'<p class="alce-metric-technical">{html.escape(technical)}</p>' if technical else ""
    )

    return (
        '<div class="alce-metric-card">'
        f'<div class="alce-metric-name">{html.escape(name)}</div>'
        '<div class="alce-metric-numbers">'
        f"Trước: {html.escape(before_text)} → Sau: {html.escape(after_text)}{trend_html}"
        "</div>"
        f'<p class="alce-metric-explain">{html.escape(explain)}</p>'
        f"{technical_html}"
        "</div>"
    )


def show_results_page(root: Path) -> None:
    """Render the plain-Vietnamese Model Results page from data/demo/results.json."""
    inject_demo_styles()
    st.title("Kết quả mô hình")

    results_path = root / "data" / "demo" / "results.json"
    if not results_path.is_file():
        st.info("Chưa có số liệu")
        return

    try:
        payload = json.loads(results_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        st.info("Chưa có số liệu")
        return

    if not isinstance(payload, dict):
        st.info("Chưa có số liệu")
        return

    metrics = payload.get("metrics")
    if isinstance(metrics, list) and metrics:
        for row_start in range(0, len(metrics), 2):
            row_metrics = metrics[row_start : row_start + 2]
            columns = st.columns(2, gap="medium")
            for offset, metric in enumerate(row_metrics):
                if isinstance(metric, dict):
                    columns[offset].markdown(
                        build_metric_card_html(metric),
                        unsafe_allow_html=True,
                    )
    else:
        st.info("Chưa có số liệu")

    accept_notes = payload.get("accept_note")
    if isinstance(accept_notes, list) and accept_notes:
        st.subheader("Vì sao hệ thống chưa đưa ảnh nào vào nhánh duyệt nhanh?")
        bullet_items = "".join(
            f"<li>{html.escape(str(note_text))}</li>" for note_text in accept_notes
        )
        st.markdown(
            f'<div class="alce-note-card"><ul>{bullet_items}</ul></div>',
            unsafe_allow_html=True,
        )

    dllm_note = payload.get("dllm_note")
    if dllm_note:
        st.subheader("Thử nghiệm mô hình ngôn ngữ (D-LLM)")
        st.markdown(
            f'<div class="alce-note-card">{html.escape(str(dllm_note))}</div>',
            unsafe_allow_html=True,
        )

    split_note = payload.get("split_note")
    if split_note:
        st.caption(str(split_note))


def build_workflows_table_html(rows: list[dict]) -> str:
    """Build the workflow comparison HTML table with proportional horizontal bars."""
    valid_seconds = [
        numeric_value
        for row in rows
        if isinstance(row, dict) and (numeric_value := safe_float(row.get("seconds"))) is not None
    ]
    maximum_seconds = max(valid_seconds) if valid_seconds and max(valid_seconds) > 0 else 1.0

    header_html = (
        "<thead><tr>"
        "<th>Cách làm</th>"
        "<th>Giây mỗi ảnh</th>"
        "<th>Tiết kiệm so với vẽ lại</th>"
        "<th>Duyệt nhanh</th>"
        "<th>Sửa</th>"
        "<th>Vẽ lại</th>"
        "<th>Rủi ro / ghi chú</th>"
        "</tr></thead>"
    )
    body_rows: list[str] = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        is_highlighted = bool(row.get("highlight"))
        row_class = ' class="alce-row-highlight"' if is_highlighted else ""
        bar_color = "#16A34A" if is_highlighted else "#64748B"

        seconds_value = safe_float(row.get("seconds"))
        if seconds_value is not None:
            seconds_text = f"{seconds_value:.1f}".replace(".", ",")
            bar_percent = clamp_unit(seconds_value / maximum_seconds) * 100.0
            seconds_cell = (
                f'<div class="alce-seconds-value">{html.escape(seconds_text)}</div>'
                '<div class="alce-seconds-bar-track" aria-hidden="true">'
                f'<div class="alce-seconds-bar-fill" style="width:{bar_percent:.1f}%;'
                f'background:{bar_color};"></div>'
                "</div>"
            )
        else:
            seconds_cell = "—"

        body_rows.append(
            f"<tr{row_class}>"
            f"<td>{html.escape(str(row.get('name', '')))}</td>"
            f"<td>{seconds_cell}</td>"
            f"<td>{html.escape(str(row.get('saving', '')))}</td>"
            f"<td>{html.escape(str(row.get('accept', '')))}</td>"
            f"<td>{html.escape(str(row.get('correction', '')))}</td>"
            f"<td>{html.escape(str(row.get('manual', '')))}</td>"
            f"<td>{html.escape(str(row.get('risk', '')))}</td>"
            "</tr>"
        )

    return (
        '<div class="alce-table-wrap">'
        f'<table class="alce-table">{header_html}<tbody>{"".join(body_rows)}</tbody></table>'
        "</div>"
    )


def build_simple_table_html(headers: tuple[str, ...], rows: list[tuple[str, ...]]) -> str:
    """Build a clean, readable HTML table for evidence sections."""
    header_cells = "".join(f"<th>{html.escape(header)}</th>" for header in headers)
    body_rows: list[str] = []
    for row_values in rows:
        cells = "".join(f"<td>{html.escape(cell)}</td>" for cell in row_values)
        body_rows.append(f"<tr>{cells}</tr>")
    return (
        '<div class="alce-table-wrap">'
        f'<table class="alce-table"><thead><tr>{header_cells}</tr></thead>'
        f"<tbody>{''.join(body_rows)}</tbody></table>"
        "</div>"
    )


def show_evidence_page(root: Path) -> None:
    """Render the plain-Vietnamese Evidence & Formulas page from data/demo/evidence.json."""
    inject_demo_styles()
    st.title("Cách tính & dẫn chứng")

    payload = load_evidence_payload(root)
    if payload is None:
        st.info("Chưa có số liệu")
        return

    # a. Workflows comparison
    workflows = payload.get("workflows")
    if isinstance(workflows, dict):
        if workflows.get("title"):
            st.subheader(str(workflows["title"]))
        workflow_rows = workflows.get("rows")
        if isinstance(workflow_rows, list) and workflow_rows:
            st.markdown(build_workflows_table_html(workflow_rows), unsafe_allow_html=True)
        takeaways = workflows.get("takeaways")
        if isinstance(takeaways, list) and takeaways:
            bullet_items = "".join(
                f"<li>{html.escape(str(takeaway))}</li>" for takeaway in takeaways
            )
            st.markdown(
                f'<div class="alce-takeaway-box"><ul>{bullet_items}</ul></div>',
                unsafe_allow_html=True,
            )

    # b. Prediction accuracy
    prediction_accuracy = payload.get("prediction_accuracy")
    if isinstance(prediction_accuracy, dict):
        if prediction_accuracy.get("title"):
            st.subheader(str(prediction_accuracy["title"]))
        accuracy_rows = prediction_accuracy.get("rows")
        if isinstance(accuracy_rows, list) and accuracy_rows:
            table_rows = [
                (
                    str(row.get("item", "")),
                    str(row.get("predicted", "")),
                    str(row.get("actual", "")) or "—",
                    str(row.get("detail", "")),
                )
                for row in accuracy_rows
                if isinstance(row, dict)
            ]
            st.markdown(
                build_simple_table_html(("Mục", "Dự tính", "Thực tế", "Ghi chú"), table_rows),
                unsafe_allow_html=True,
            )

    # c. Formulas
    formulas = payload.get("formulas")
    if isinstance(formulas, list) and formulas:
        st.subheader("Công thức tính")
        for formula_item in formulas:
            if not isinstance(formula_item, dict):
                continue
            title_text = str(formula_item.get("title", ""))
            formula_text = str(formula_item.get("formula", ""))
            plain_text = str(formula_item.get("plain", ""))
            st.markdown(
                '<div class="alce-formula-card">'
                f'<div class="alce-formula-title">{html.escape(title_text)}</div>'
                f'<div class="alce-formula-code">{html.escape(formula_text)}</div>'
                f'<p class="alce-formula-plain">{html.escape(plain_text)}</p>'
                "</div>",
                unsafe_allow_html=True,
            )

    # d. Time profile (base_v1) and effort profile (literature_v2)
    time_profile = payload.get("time_profile")
    if isinstance(time_profile, dict):
        if time_profile.get("title"):
            st.subheader(str(time_profile["title"]))
        if time_profile.get("note"):
            st.markdown(str(time_profile["note"]))
        time_rows = time_profile.get("rows")
        if isinstance(time_rows, list) and time_rows:
            formatted_time_rows = []
            for row in time_rows:
                if not isinstance(row, dict):
                    continue
                seconds_value = safe_float(row.get("seconds"))
                seconds_display = (
                    format_unit_seconds(seconds_value).replace(".", ",")
                    if seconds_value is not None
                    else "—"
                )
                formatted_time_rows.append((str(row.get("action", "")), seconds_display))
            st.markdown(
                build_simple_table_html(("Thao tác", "Giây"), formatted_time_rows),
                unsafe_allow_html=True,
            )

    effort_profile = payload.get("effort_profile")
    if isinstance(effort_profile, dict):
        if effort_profile.get("title"):
            st.subheader(str(effort_profile["title"]))
        effort_rows = effort_profile.get("rows")
        if isinstance(effort_rows, list) and effort_rows:
            formatted_effort_rows = []
            for row in effort_rows:
                if not isinstance(row, dict):
                    continue
                seconds_value = safe_float(row.get("seconds"))
                seconds_display = (
                    format_unit_seconds(seconds_value).replace(".", ",")
                    if seconds_value is not None
                    else "—"
                )
                formatted_effort_rows.append(
                    (
                        str(row.get("action", "")),
                        seconds_display,
                        str(row.get("source", "")),
                    )
                )
            st.markdown(
                build_simple_table_html(("Thao tác", "Giây", "Nguồn"), formatted_effort_rows),
                unsafe_allow_html=True,
            )

    # e. Limits
    limits = payload.get("limits")
    if isinstance(limits, list) and limits:
        limit_items = "".join(f"<li>{html.escape(str(item))}</li>" for item in limits)
        st.markdown(
            '<div class="alce-limits-box">'
            '<div class="alce-limits-title">Giới hạn</div>'
            f"<ul>{limit_items}</ul>"
            "</div>",
            unsafe_allow_html=True,
        )


def load_retake_payload(root: Path) -> dict | None:
    """Load data/demo/retake.json and return its dict payload, or None if unavailable."""
    retake_path = root / "data" / "demo" / "retake.json"
    if not retake_path.is_file():
        return None
    try:
        payload = json.loads(retake_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return payload if isinstance(payload, dict) else None


def build_styled_table_html(
    headers: tuple[str, ...],
    rows: list[list[tuple[str, str]]],
) -> str:
    """Build an HTML table where each cell is (text, optional_css_class)."""
    header_cells = "".join(f"<th>{html.escape(header)}</th>" for header in headers)
    body_rows: list[str] = []
    for row in rows:
        cells: list[str] = []
        for cell_text, css_class in row:
            class_attribute = f' class="{css_class}"' if css_class else ""
            cells.append(f"<td{class_attribute}>{html.escape(cell_text)}</td>")
        body_rows.append(f"<tr>{''.join(cells)}</tr>")
    return (
        '<div class="alce-table-wrap">'
        f'<table class="alce-table"><thead><tr>{header_cells}</tr></thead>'
        f"<tbody>{''.join(body_rows)}</tbody></table>"
        "</div>"
    )


def render_bullet_card(points: list) -> None:
    """Render a list of bullet strings inside a readable presentation card."""
    bullet_items = "".join(f"<li>{html.escape(str(point))}</li>" for point in points)
    st.markdown(
        f'<div class="alce-note-card"><ul>{bullet_items}</ul></div>',
        unsafe_allow_html=True,
    )


def verdict_css_class(verdict_text: str) -> str:
    """Return green class for 'đạt...' verdicts, red for 'kém...', else empty."""
    normalized = verdict_text.strip().lower()
    if normalized.startswith("đạt"):
        return "alce-text-green"
    if normalized.startswith("kém"):
        return "alce-text-red"
    return ""


def show_retake_page(root: Path) -> None:
    """Render the plain-Vietnamese before-and-after Retake page from data/demo/retake.json."""
    inject_demo_styles()
    st.title("Retake: trước và sau")
    st.markdown(
        '<p class="alce-demo-lead">'
        "Đi theo đề xuất đã gửi coach: lỗi cũ → ảnh tốt / ảnh tệ → "
        "làm hỏng dần → car→truck → judge."
        "</p>",
        unsafe_allow_html=True,
    )

    payload = load_retake_payload(root)
    if payload is None:
        st.info("Chưa có số liệu")
        return

    # 1. Old problem
    old_problem = payload.get("old_problem")
    if isinstance(old_problem, dict):
        if old_problem.get("title"):
            st.subheader(str(old_problem["title"]))
        if old_problem.get("formula"):
            st.markdown(
                f'<div class="alce-formula-code">{html.escape(str(old_problem["formula"]))}</div>',
                unsafe_allow_html=True,
            )
        examples = old_problem.get("examples")
        if isinstance(examples, list) and examples:
            example_rows = [
                [
                    (str(item.get("case", "")), ""),
                    (str(item.get("old", "")), "alce-text-red"),
                    (str(item.get("new", "")), "alce-text-green"),
                ]
                for item in examples
                if isinstance(item, dict)
            ]
            st.markdown(
                build_styled_table_html(("Trường hợp", "Bản cũ", "Bản mới"), example_rows),
                unsafe_allow_html=True,
            )
        old_points = old_problem.get("points")
        if isinstance(old_points, list) and old_points:
            render_bullet_card(old_points)

    # 2. New formula
    new_formula = payload.get("new_formula")
    if isinstance(new_formula, dict):
        if new_formula.get("title"):
            st.subheader(str(new_formula["title"]))
        if new_formula.get("formula"):
            st.markdown(
                f'<div class="alce-formula-code">{html.escape(str(new_formula["formula"]))}</div>',
                unsafe_allow_html=True,
            )
        new_points = new_formula.get("points")
        if isinstance(new_points, list) and new_points:
            render_bullet_card(new_points)

    # 3. Good vs bad images
    good_bad = payload.get("good_bad")
    if isinstance(good_bad, dict):
        if good_bad.get("title"):
            st.subheader(str(good_bad["title"]))
        if good_bad.get("note"):
            st.caption(str(good_bad["note"]))
        good_bad_rows = good_bad.get("rows")
        if isinstance(good_bad_rows, list) and good_bad_rows:
            styled_rows = [
                [
                    (str(row.get("measure", "")), ""),
                    (str(row.get("value", "")), ""),
                    (
                        str(row.get("verdict", "")),
                        verdict_css_class(str(row.get("verdict", ""))),
                    ),
                ]
                for row in good_bad_rows
                if isinstance(row, dict)
            ]
            st.markdown(
                build_styled_table_html(("Cách đo", "Kết quả", "Đánh giá"), styled_rows),
                unsafe_allow_html=True,
            )

    # 4. Progressive corruption
    corruption = payload.get("corruption")
    if isinstance(corruption, dict):
        if corruption.get("title"):
            st.subheader(str(corruption["title"]))
        if corruption.get("note"):
            st.caption(str(corruption["note"]))

        levels = corruption.get("levels")
        series = corruption.get("series")
        if isinstance(levels, list) and isinstance(series, list) and levels and series:
            level_labels = [
                f"{round(numeric_level * 100)}%"
                for raw_level in levels
                if (numeric_level := safe_float(raw_level)) is not None
            ]
            chart_columns: dict[str, list[float | None]] = {}
            spearman_rows: list[tuple[str, str]] = []
            for series_item in series:
                if not isinstance(series_item, dict):
                    continue
                series_name = str(series_item.get("name", ""))
                values = series_item.get("values")
                if (
                    series_name
                    and isinstance(values, list)
                    and len(values) == len(level_labels)
                    and level_labels
                ):
                    chart_columns[series_name] = [safe_float(value) for value in values]
                spearman_value = safe_float(series_item.get("spearman"))
                spearman_text = (
                    f"{spearman_value:.2f}".replace(".", ",") if spearman_value is not None else "—"
                )
                if series_name:
                    spearman_rows.append((series_name, spearman_text))

            if chart_columns:
                # Numeric x axis (percent damaged): string labels would be sorted as text.
                damage_percentages = [int(label.rstrip("%")) for label in level_labels]
                chart_frame = pd.DataFrame(chart_columns, index=damage_percentages)
                chart_frame.index.name = "Mức làm hỏng (%)"
                st.line_chart(chart_frame, x_label="Mức làm hỏng (%)", y_label="E trung bình")
            if spearman_rows:
                st.markdown(
                    build_simple_table_html(("Kiểu làm hỏng", "Spearman"), spearman_rows),
                    unsafe_allow_html=True,
                )

        takeaway = corruption.get("takeaway")
        if takeaway:
            st.markdown(
                f'<div class="alce-takeaway-box">{html.escape(str(takeaway))}</div>',
                unsafe_allow_html=True,
            )

    # 5. Crowding independence
    crowding = payload.get("crowding")
    if isinstance(crowding, dict):
        if crowding.get("title"):
            st.subheader(str(crowding["title"]))
        crowding_rows = crowding.get("rows")
        if isinstance(crowding_rows, list) and crowding_rows:
            table_rows = [
                (str(row.get("measure", "")), str(row.get("value", "")))
                for row in crowding_rows
                if isinstance(row, dict)
            ]
            st.markdown(
                build_simple_table_html(("Phép đo", "Tương quan"), table_rows),
                unsafe_allow_html=True,
            )
        if crowding.get("note"):
            st.caption(str(crowding["note"]))

    # 6. Judge comparison
    judge = payload.get("judge")
    if isinstance(judge, dict):
        if judge.get("title"):
            st.subheader(str(judge["title"]))
        if judge.get("purpose"):
            st.markdown(
                f'<div class="alce-note-card">{html.escape(str(judge["purpose"]))}</div>',
                unsafe_allow_html=True,
            )
        judge_rows = judge.get("rows")
        if isinstance(judge_rows, list) and judge_rows:
            table_rows = [
                (
                    str(row.get("judge", "")),
                    str(row.get("input", "")),
                    str(row.get("result", "")),
                )
                for row in judge_rows
                if isinstance(row, dict)
            ]
            st.markdown(
                build_simple_table_html(("Judge", "Đầu vào", "Kết quả"), table_rows),
                unsafe_allow_html=True,
            )
        if judge.get("note"):
            st.markdown(
                f'<div class="alce-amber-box">{html.escape(str(judge["note"]))}</div>',
                unsafe_allow_html=True,
            )

    # 7. Criteria checklist
    criteria = payload.get("criteria")
    if isinstance(criteria, list) and criteria:
        st.subheader("7. Đối chiếu tiêu chí")
        for item in criteria:
            if not isinstance(item, dict):
                continue
            is_ok = bool(item.get("ok"))
            icon = "✅" if is_ok else "⚠️"
            card_class = (
                "alce-criteria-card" if is_ok else "alce-criteria-card alce-criteria-card-warn"
            )
            criterion_text = str(item.get("criterion", ""))
            status_text = str(item.get("status", ""))
            st.markdown(
                f'<div class="{card_class}">'
                f'<div class="alce-criteria-title">{icon} {html.escape(criterion_text)}</div>'
                f'<p class="alce-criteria-status">{html.escape(status_text)}</p>'
                "</div>",
                unsafe_allow_html=True,
            )
