"""Per-image targets from matching pre-label boxes to GT (PROJECT_PLAN §8, P1-T3).

Counting convention (decision 2026-12-06): `tp` includes loc and cls pairs, `fp` includes
dup; n_loc / n_cls / n_dup are flags within them.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pyarrow as pa

from alce.config import load_config
from alce.data.bdd import BDDImage
from alce.data.classmap import BDD_CLASSES
from alce.data.matching import MatchParams, match
from alce.data.schemas import TARGETS


@dataclass(frozen=True)
class CostCoefs:
    t0: float
    a_fp: float
    b_loc: float
    c_cls: float
    d_fn: float
    e_tp: float
    version: str

    @classmethod
    def from_config(cls) -> CostCoefs:
        data = load_config("data")
        prior = data["t_proxy_prior"]
        return cls(**{k: float(v) for k, v in prior.items()}, version=data["t_proxy_version"])


def q_proxy(tp: int, fp: int, fn: int, n_loc: int, n_cls: int) -> float:
    denom = 2 * tp + fp + fn + 0.5 * n_loc + 0.5 * n_cls
    return 1.0 if denom == 0 else 2 * tp / denom


def t_proxy(tp: int, fp: int, fn: int, n_loc: int, n_cls: int, coefs: CostCoefs) -> float:
    c = coefs
    return c.t0 + c.a_fp * fp + c.b_loc * n_loc + c.c_cls * n_cls + c.d_fn * fn + c.e_tp * tp


def _cxcywh_norm_to_xyxy(b: np.ndarray, width: int, height: int) -> np.ndarray:
    b = np.asarray(b, dtype=np.float64).reshape(-1, 4)
    cx, cy, w, h = b[:, 0] * width, b[:, 1] * height, b[:, 2] * width, b[:, 3] * height
    return np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], axis=1)


def image_targets(
    img: BDDImage,
    box_ids: np.ndarray,
    boxes_cxcywh: np.ndarray,
    box_cls: Sequence[str],
    params: MatchParams,
    coefs: CostCoefs,
) -> dict:
    """Targets for one image. Boxes are the pre-label (normalised cx,cy,w,h)."""
    gt_xyxy = np.array([[g.x1, g.y1, g.x2, g.y2] for g in img.boxes], dtype=np.float64)
    gt_cls = [g.category for g in img.boxes]
    pred_xyxy = _cxcywh_norm_to_xyxy(boxes_cxcywh, img.width, img.height)
    r = match(pred_xyxy, list(box_cls), gt_xyxy.reshape(-1, 4), gt_cls, params)
    c = r.counts

    fn_boxes = []
    for g in r.fn_indices:
        x1, y1, x2, y2 = gt_xyxy[g]
        fn_boxes.append(
            [
                round((x1 + x2) / 2 / img.width, 6),
                round((y1 + y2) / 2 / img.height, 6),
                round((x2 - x1) / img.width, 6),
                round((y2 - y1) / img.height, 6),
                gt_cls[g],
            ]
        )
    labels = {
        str(int(bid)): [lab, round(float(iou), 4)]
        for bid, lab, iou in zip(box_ids, r.labels, r.ious, strict=True)
    }
    counts = dict(tp=c.tp, fp=c.fp, fn=c.fn, n_loc=c.n_loc, n_cls=c.n_cls)
    return {
        "image_id": img.image_id,
        **counts,
        "n_dup": c.n_dup,
        "n_ignored": c.n_ignored,
        "n_gt": c.n_gt,
        "q_proxy": q_proxy(**counts),
        "t_proxy": t_proxy(**counts, coefs=coefs),
        "t_proxy_version": coefs.version,
        "fn_boxes": json.dumps(fn_boxes),
        "box_labels": json.dumps(labels),
    }


def build_targets(
    images: Sequence[BDDImage], yolo_preds: pa.Table, params: MatchParams, coefs: CostCoefs
) -> pa.Table:
    """One row per image in `images`; only `is_prelabel` rows of yolo_preds are used."""
    df = yolo_preds.to_pandas()
    df = df[df["is_prelabel"]]
    known = {im.image_id for im in images}
    unknown = set(df["image_id"]) - known
    if unknown:
        raise ValueError(f"yolo_preds has images without GT: {sorted(unknown)[:5]}")
    groups = {k: g for k, g in df.groupby("image_id", sort=False)}
    rows = []
    for img in images:
        g = groups.get(img.image_id)
        if g is None:
            ids, boxes, cls = np.zeros(0, int), np.zeros((0, 4)), []
        else:
            g = g.sort_values("box_id")
            ids = g["box_id"].to_numpy()
            boxes = g[["cx", "cy", "w", "h"]].to_numpy(dtype=np.float64)
            cls = g["bdd_cls"].tolist()
        rows.append(image_targets(img, ids, boxes, cls, params, coefs))
    return pa.Table.from_pylist(rows, schema=TARGETS)


def summarize_targets(table: pa.Table, images: Sequence[BDDImage]) -> str:
    """Distribution of q_proxy / t_proxy and FN by class (P1-T3 'done' check)."""
    df = table.to_pandas()
    q = df["q_proxy"]
    lines = [
        f"images: {len(df)}",
        f"totals: tp {df.tp.sum()} (loc {df.n_loc.sum()}, cls {df.n_cls.sum()})  "
        f"fp {df.fp.sum()} (dup {df.n_dup.sum()})  fn {df.fn.sum()}  "
        f"n_gt {df.n_gt.sum()}  ignored boxes {df.n_ignored.sum()}",
        "q_proxy: mean {:.3f}  quantiles 10/25/50/75/90 = {}".format(
            q.mean(), " / ".join(f"{v:.3f}" for v in q.quantile([0.1, 0.25, 0.5, 0.75, 0.9]))
        ),
        "q_proxy histogram (0.1 bins): "
        + " ".join(str(int(n)) for n in np.histogram(q, bins=np.linspace(0, 1, 11))[0]),
        "t_proxy ({}): median {:.0f} s  p90 {:.0f} s  max {:.0f} s".format(
            df.t_proxy_version.iloc[0],
            df.t_proxy.median(),
            df.t_proxy.quantile(0.9),
            df.t_proxy.max(),
        ),
    ]
    fn_cls = Counter(b[4] for s in df["fn_boxes"] for b in json.loads(s))
    gt_valid = Counter()
    min_side = MatchParams.from_config().min_side_px
    for im in images:
        for g in im.boxes:
            if min(g.x2 - g.x1, g.y2 - g.y1) >= min_side:
                gt_valid[g.category] += 1
    lines.append(f"FN by class (GT >= {min_side:g} px):")
    lines.append(f"  {'class':<14}{'GT':>8}{'FN':>8}{'FN rate':>9}")
    for cls in BDD_CLASSES:
        n, f = gt_valid[cls], fn_cls[cls]
        rate = f / n if n else float("nan")
        lines.append(f"  {cls:<14}{n:>8}{f:>8}{rate:>9.1%}")
    person_fn = sum(
        1 for s in df["fn_boxes"] if any(b[4] in ("pedestrian", "rider") for b in json.loads(s))
    )
    lines.append(f"images with >= 1 pedestrian/rider FN: {person_fn} ({person_fn / len(df):.1%})")
    # COCO has no rider: every matched rider is a cls error (relevant for pi_max, §14).
    riders_matched = gt_valid["rider"] - fn_cls["rider"]
    rider_imgs = sum(1 for im in images if any(g.category == "rider" for g in im.boxes))
    lines.append(
        f"rider: GT {gt_valid['rider']}, matched (always cls) {riders_matched}, "
        f"images containing a rider {rider_imgs}"
    )
    return "\n".join(lines)
