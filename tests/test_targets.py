"""P1-T3: Q_proxy, T_proxy, fn_boxes, box_labels (PROJECT_PLAN §8, §11)."""

import json

import numpy as np
import pyarrow as pa
import pytest

from alce.data.bdd import BDDImage, GTBox
from alce.data.matching import MatchParams
from alce.data.schemas import TARGETS, validate
from alce.data.targets import CostCoefs, build_targets, image_targets, q_proxy, t_proxy

P = MatchParams(iou_match=0.5, iou_loc=0.75, min_side_px=10)
C = CostCoefs(t0=10, a_fp=3, b_loc=6, c_cls=4, d_fn=25, e_tp=2, version="prior-v1")
W, H = 1280, 720


# --- Q_proxy -------------------------------------------------------------------------------------


def test_q_empty_image_is_one():
    assert q_proxy(tp=0, fp=0, fn=0, n_loc=0, n_cls=0) == 1.0


def test_q_perfect():
    assert q_proxy(tp=5, fp=0, fn=0, n_loc=0, n_cls=0) == 1.0


def test_q_only_errors_is_zero():
    assert q_proxy(tp=0, fp=3, fn=0, n_loc=0, n_cls=0) == 0.0
    assert q_proxy(tp=0, fp=0, fn=2, n_loc=0, n_cls=0) == 0.0


def test_q_loc_and_cls_are_half_penalties():
    assert q_proxy(tp=1, fp=0, fn=0, n_loc=1, n_cls=0) == pytest.approx(2 / 2.5)
    assert q_proxy(tp=1, fp=0, fn=0, n_loc=0, n_cls=1) == pytest.approx(2 / 2.5)


def test_q_mixed():
    # 2*4 / (8 + 1 + 2 + 0.5 + 0.5)
    assert q_proxy(tp=4, fp=1, fn=2, n_loc=1, n_cls=1) == pytest.approx(8 / 12)


# --- T_proxy -------------------------------------------------------------------------------------


def test_t_proxy_known_coefficients():
    # 10 + 3*1 + 6*2 + 4*1 + 25*3 + 2*5
    assert t_proxy(tp=5, fp=1, fn=3, n_loc=2, n_cls=1, coefs=C) == 10 + 3 + 12 + 4 + 75 + 10


def test_t_proxy_empty_image_is_t0():
    assert t_proxy(tp=0, fp=0, fn=0, n_loc=0, n_cls=0, coefs=C) == 10


def test_coefs_from_config():
    c = CostCoefs.from_config()
    assert (c.t0, c.a_fp, c.b_loc, c.c_cls, c.d_fn, c.e_tp) == (10, 3, 6, 4, 25, 2)
    assert c.version == "prior-v1"


# --- one image -----------------------------------------------------------------------------------


def gt(x1, y1, x2, y2, cat):
    return GTBox(x1, y1, x2, y2, cat, occluded=False, truncated=False, label_id=0)


def image(boxes):
    return BDDImage("img", "img.jpg", "daytime", "clear", "city street", tuple(boxes))


def preds(rows):
    """rows: (box_id, x1, y1, x2, y2, bdd_cls) in pixels -> normalised cx,cy,w,h arrays."""
    ids = np.array([r[0] for r in rows], dtype=int)
    xyxy = np.array([r[1:5] for r in rows], dtype=float).reshape(-1, 4)
    cxcywh = np.stack(
        [
            (xyxy[:, 0] + xyxy[:, 2]) / 2 / W,
            (xyxy[:, 1] + xyxy[:, 3]) / 2 / H,
            (xyxy[:, 2] - xyxy[:, 0]) / W,
            (xyxy[:, 3] - xyxy[:, 1]) / H,
        ],
        axis=1,
    )
    return ids, cxcywh, [r[5] for r in rows]


def test_image_targets_counts_labels_and_fn_boxes():
    img = image(
        [
            gt(100, 100, 200, 200, "car"),  # matched exactly by box 7
            gt(400, 100, 500, 300, "rider"),  # matched by a pedestrian box -> cls
            gt(640, 360, 704, 432, "traffic sign"),  # missed -> FN
            gt(900, 100, 905, 150, "traffic light"),  # 5 px wide -> ignore region
        ]
    )
    ids, boxes, cls = preds(
        [
            (7, 100, 100, 200, 200, "car"),
            (3, 400, 100, 500, 300, "pedestrian"),
            (9, 102, 102, 198, 198, "car"),  # dup of box 7
            (4, 1000, 600, 1100, 700, "truck"),  # fp
        ]
    )
    row = image_targets(img, ids, boxes, cls, P, C)
    assert (row["tp"], row["fp"], row["fn"]) == (2, 2, 1)
    assert (row["n_loc"], row["n_cls"], row["n_dup"]) == (0, 1, 1)
    assert (row["n_gt"], row["n_ignored"]) == (3, 0)
    assert row["q_proxy"] == pytest.approx(4 / (4 + 2 + 1 + 0.5))
    assert row["t_proxy"] == 10 + 3 * 2 + 4 * 1 + 25 * 1 + 2 * 2
    assert row["t_proxy_version"] == "prior-v1"

    [fn] = json.loads(row["fn_boxes"])
    assert fn[4] == "traffic sign"
    assert fn[:4] == pytest.approx([672 / W, 396 / H, 64 / W, 72 / H])

    labels = json.loads(row["box_labels"])
    assert set(labels) == {"7", "3", "9", "4"}  # keyed by box_id, not position
    assert labels["7"][0] == "tp" and labels["7"][1] == pytest.approx(1.0)
    assert labels["3"][0] == "cls"
    assert labels["9"][0] == "dup"
    assert labels["4"] == ["fp", 0.0]


def test_image_without_prelabels_is_all_fn():
    img = image([gt(100, 100, 200, 200, "car"), gt(300, 100, 400, 200, "bus")])
    row = image_targets(img, *preds([]), P, C)
    assert (row["tp"], row["fp"], row["fn"]) == (0, 0, 2)
    assert row["q_proxy"] == 0.0
    assert json.loads(row["box_labels"]) == {}
    assert len(json.loads(row["fn_boxes"])) == 2


def test_empty_image_without_gt_or_boxes():
    row = image_targets(image([]), *preds([]), P, C)
    assert row["q_proxy"] == 1.0 and row["t_proxy"] == 10
    assert json.loads(row["fn_boxes"]) == []


# --- table ---------------------------------------------------------------------------------------


def yolo_table(image_id, rows, prelabel=True):
    ids, boxes, cls = preds(rows)
    n = len(ids)
    return pa.table(
        {
            "image_id": [image_id] * n,
            "box_id": ids.tolist(),
            "head": ["o2o"] * n,
            "cx": boxes[:, 0].tolist(),
            "cy": boxes[:, 1].tolist(),
            "w": boxes[:, 2].tolist(),
            "h": boxes[:, 3].tolist(),
            "conf": [0.9] * n,
            "coco_cls": [2] * n,
            "bdd_cls": cls,
            "top2_margin": [0.5] * n,
            "cls_entropy": [0.1] * n,
            "is_prelabel": [prelabel] * n,
        }
    )


def test_build_targets_uses_only_prelabel_rows_and_all_images():
    img_a = BDDImage("a", "a.jpg", "day", "clear", "x", (gt(100, 100, 200, 200, "car"),))
    img_b = BDDImage("b", "b.jpg", "day", "clear", "x", (gt(100, 100, 200, 200, "car"),))
    yolo = pa.concat_tables(
        [
            yolo_table("a", [(0, 100, 100, 200, 200, "car")]),
            yolo_table("a", [(1, 500, 500, 600, 600, "car")], prelabel=False),  # ignored
        ]
    )
    table = build_targets([img_a, img_b], yolo, P, C)
    validate(table, TARGETS)
    rows = {r["image_id"]: r for r in table.to_pylist()}
    assert rows["a"]["tp"] == 1 and rows["a"]["fp"] == 0
    assert rows["b"]["fn"] == 1  # image b has no YOLO rows at all


def test_build_targets_rejects_unknown_image():
    yolo = yolo_table("zzz", [(0, 1, 1, 50, 50, "car")])
    with pytest.raises(ValueError, match="zzz"):
        build_targets([image([])], yolo, P, C)
