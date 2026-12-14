"""Zip that lets a visitor of the public demo open one analysed image in their own CVAT.

    <image>             the image exactly as analysed (EXIF orientation applied)
    annotations.xml     "CVAT for images 1.1": the YOLO pre-label boxes as rectangles
    labels.json         the 10 BDD rectangle labels, for CVAT's "Raw" label editor
    cvat_import.py      creates the task in a local CVAT with the CVAT SDK (local_cvat_import.py)
    alce_result.json    route, risks and effort that ALCE predicted (no ground truth exists here)
    HUONG_DAN.md        step-by-step guide in Vietnamese

Nothing is stored on the server: the zip is built in memory from the upload and returned.
"""

from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path
from xml.etree import ElementTree

from alce.annotation.formats import rectangle_points
from alce.data.schema import BDD_CLASSES

IMPORT_SCRIPT = Path(__file__).with_name("local_cvat_import.py")
RESULT_FIELDS = (
    "route",
    "reason",
    "p_bad",
    "p_critical_miss",
    "effort_index",
    "effort_level",
    "expected_operations",
    "estimated_gt_count",
    "proxy_correction_seconds",
    "proxy_manual_seconds",
    "model_version",
    "detector_version",
    "disclaimer",
)

GUIDE = """# Mở ảnh này trong CVAT trên máy của bạn

Gói này do bản demo ALCE tạo ra. Khung trong `annotations.xml` là nhãn sơ bộ của YOLO26s (chưa
được người kiểm tra). Kết quả ALCE dự đoán cho ảnh nằm trong `alce_result.json`: tuyến
**{route}**, xác suất có lỗi đáng kể {p_bad}, nguy cơ sót người {p_critical_miss}, công sửa
E {effort}. Đây là bản demo nghiên cứu, phi thương mại; thời gian là giây mô phỏng.

## 1. Chạy CVAT trên máy

Làm theo hướng dẫn cài đặt chính thức (Docker Compose):
https://docs.cvat.ai/docs/administration/basics/installation/
rồi tạo tài khoản quản trị (`docker exec -it cvat_server bash -ic 'python3 ~/manage.py
createsuperuser'`). Mặc định CVAT chạy ở http://localhost:8080.

## 2a. Cách nhanh: một lệnh

Giải nén gói vào một thư mục, mở terminal ở đó:

```
pip install cvat-sdk          # nên cùng phiên bản với CVAT server của bạn
python cvat_import.py --user <tên đăng nhập CVAT>
```

Mật khẩu được hỏi trong terminal và chỉ gửi tới CVAT trên máy bạn (`--host` để đổi địa chỉ).
Lệnh in ra đường dẫn task vừa tạo, mở là thấy ảnh kèm khung YOLO để sửa.

## 2b. Cách làm tay trên giao diện CVAT

1. **Tasks → Create a new task**, đặt tên.
2. Mục **Labels → Raw**, dán nội dung `labels.json`, bấm **Done**.
3. **Select files**: chọn ảnh `{image}` trong gói, bấm **Submit & Open**.
4. Ở trang task: **Actions → Upload annotations**, định dạng **CVAT 1.1**, chọn
   `annotations.xml`.

## Sau khi sửa

Trong CVAT: **Actions → Export task dataset**, định dạng **CVAT for images 1.1**, để lấy nhãn đã
sửa.
"""


def cvat_annotations_xml(image_name: str, width: int, height: int, prelabels: list[dict]) -> str:
    """'CVAT for images 1.1' with one image and its pre-label rectangles (degenerate boxes and
    unknown classes are dropped; coordinates are clipped to the image)."""
    root = ElementTree.Element("annotations")
    ElementTree.SubElement(root, "version").text = "1.1"
    task = ElementTree.SubElement(ElementTree.SubElement(root, "meta"), "task")
    labels = ElementTree.SubElement(task, "labels")
    for name in BDD_CLASSES:
        label = ElementTree.SubElement(labels, "label")
        ElementTree.SubElement(label, "name").text = name
        ElementTree.SubElement(label, "type").text = "rectangle"
        ElementTree.SubElement(label, "attributes")
    image = ElementTree.SubElement(
        root, "image", id="0", name=image_name, width=str(width), height=str(height)
    )
    for box in prelabels:
        if box.get("class_name") not in BDD_CLASSES:
            continue
        x1, y1, x2, y2 = rectangle_points(box["box_xyxy"], width, height)
        if x2 <= x1 or y2 <= y1:
            continue
        ElementTree.SubElement(
            image,
            "box",
            label=box["class_name"],
            source="auto",
            occluded="0",
            xtl=f"{x1:.2f}",
            ytl=f"{y1:.2f}",
            xbr=f"{x2:.2f}",
            ybr=f"{y2:.2f}",
            z_order="0",
        )
    ElementTree.indent(root)
    return '<?xml version="1.0" encoding="utf-8"?>\n' + ElementTree.tostring(
        root, encoding="unicode"
    )


def _percent(value) -> str:
    return "không có" if value is None else f"{100 * float(value):.1f}%"


def build_local_cvat_package(
    image_bytes: bytes, image_name: str, width: int, height: int, answer: dict
) -> bytes:
    """The zip described in the module docstring, as bytes."""
    if "/" in image_name or "\\" in image_name or image_name.startswith("."):
        raise ValueError("image_name must be a plain file name")
    effort = answer.get("effort_index")
    guide = GUIDE.format(
        route=answer.get("route", "?"),
        p_bad=_percent(answer.get("p_bad")),
        p_critical_miss=_percent(answer.get("p_critical_miss")),
        effort="không có" if effort is None else f"{float(effort):.2f}",
        image=image_name,
    )
    labels = [{"name": name, "type": "rectangle", "attributes": []} for name in BDD_CLASSES]
    result = {key: answer[key] for key in RESULT_FIELDS if key in answer}
    result["prelabel_count"] = len(answer.get("prelabels", []))
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(image_name, image_bytes)
        archive.writestr(
            "annotations.xml",
            cvat_annotations_xml(image_name, width, height, answer.get("prelabels", [])),
        )
        archive.writestr("labels.json", json.dumps(labels, indent=2))
        archive.writestr("cvat_import.py", IMPORT_SCRIPT.read_text(encoding="utf-8"))
        archive.writestr(
            "alce_result.json", json.dumps(result, indent=2, ensure_ascii=False, default=str)
        )
        archive.writestr("HUONG_DAN.md", guide)
    return buffer.getvalue()
