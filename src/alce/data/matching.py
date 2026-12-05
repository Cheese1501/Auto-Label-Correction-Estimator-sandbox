"""Hungarian matching of pre-label boxes to GT + error classification (PROJECT_PLAN §8).

Input boxes are the pre-label the annotator sees (caller filters head, conf >= tau_pre and
unmappable classes), in pixel xyxy on the original image.

Rules
1. Cost = 1 - IoU, class-agnostic, `scipy.optimize.linear_sum_assignment`. Pairs with
   IoU < iou_match get a prohibitive cost, so the solver first maximises the number of valid
   pairs and only then their IoU (plain 1 - IoU can trade a valid pair for an invalid one).
2. Valid pair: different class -> "cls"; same class and IoU < iou_loc -> "loc"; else "tp".
   All three count in `tp`; `n_cls` / `n_loc` are flags within tp.
3. Unmatched box: IoU >= iou_match with a matched GT -> "dup" (counted in `fp`, flagged in
   `n_dup`); else IoU >= iou_match with an ignored GT -> "ignore"; else "fp".
4. GT whose short side < min_side_px is an ignore region (I6): never FN, never matched,
   and boxes on it are neither TP nor FP.
5. Unmatched non-ignored GT -> FN (`fn_indices`, original GT indices).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment

from alce.config import load_config

TP, LOC, CLS, FP, DUP, IGNORE = "tp", "loc", "cls", "fp", "dup", "ignore"


@dataclass(frozen=True)
class MatchParams:
    iou_match: float
    iou_loc: float
    min_side_px: float

    @classmethod
    def from_config(cls) -> MatchParams:
        data = load_config("data")
        return cls(
            iou_match=float(data["matching"]["iou_match"]),
            iou_loc=float(data["matching"]["iou_loc"]),
            min_side_px=float(data["min_side_px"]),
        )


@dataclass(frozen=True)
class MatchCounts:
    tp: int  # matched pairs, includes loc and cls
    fp: int  # unmatched boxes, includes dup
    fn: int
    n_loc: int
    n_cls: int
    n_dup: int
    n_ignored: int  # boxes on an ignored (small) GT
    n_gt: int  # non-ignored GT


@dataclass(frozen=True)
class MatchResult:
    labels: list[str]  # per box: tp | loc | cls | fp | dup | ignore
    # per box: IoU with its matched / dup / ignored GT; fp -> max IoU with any valid GT
    ious: np.ndarray
    gt_index: list[int | None]  # per box: matched GT index (original indexing)
    fn_indices: list[int]
    counts: MatchCounts


def pairwise_iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU matrix (len(a), len(b)) for xyxy boxes; zero-area boxes give 0."""
    a = np.asarray(a, dtype=float).reshape(-1, 4)
    b = np.asarray(b, dtype=float).reshape(-1, 4)
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.clip(rb - lt, 0, None).prod(axis=2)
    area_a = np.clip(a[:, 2:] - a[:, :2], 0, None).prod(axis=1)
    area_b = np.clip(b[:, 2:] - b[:, :2], 0, None).prod(axis=1)
    union = area_a[:, None] + area_b[None, :] - inter
    return np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)


def small_gt_mask(gt_xyxy: np.ndarray, min_side_px: float) -> np.ndarray:
    """True where the GT box's short side (original-image px) is below min_side_px."""
    gt = np.asarray(gt_xyxy, dtype=float).reshape(-1, 4)
    short = np.minimum(gt[:, 2] - gt[:, 0], gt[:, 3] - gt[:, 1])
    return short < min_side_px


def match_from_iou(
    iou: np.ndarray,
    pred_cls: Sequence[str | None],
    gt_cls: Sequence[str],
    params: MatchParams,
    gt_ignore: Sequence[bool] | np.ndarray | None = None,
) -> MatchResult:
    n, m = len(pred_cls), len(gt_cls)
    iou = np.asarray(iou, dtype=float)
    if iou.size == 0 and n * m == 0:
        iou = iou.reshape(n, m)  # accept [] / (0, 0) for empty images
    if iou.shape != (n, m):
        raise ValueError(f"iou shape {iou.shape} != ({n}, {m})")
    if any(c is None for c in pred_cls):
        raise ValueError("unmappable box (bdd_cls=None) must be filtered out before matching")
    ignore = np.zeros(m, dtype=bool) if gt_ignore is None else np.asarray(gt_ignore, dtype=bool)
    if ignore.shape != (m,):
        raise ValueError(f"gt_ignore shape {ignore.shape} != ({m},)")

    valid = np.flatnonzero(~ignore)
    ignored = np.flatnonzero(ignore)
    labels = [FP] * n
    ious = np.zeros(n)
    gt_index: list[int | None] = [None] * n

    if n and valid.size:
        sub = iou[:, valid]
        ok = sub >= params.iou_match
        # Prohibitive cost > any total valid cost, so more valid pairs always wins.
        cost = np.where(ok, 1.0 - sub, min(n, valid.size) + 1.0)
        for r, c in zip(*linear_sum_assignment(cost), strict=True):
            if not ok[r, c]:
                continue
            g = int(valid[c])
            gt_index[r] = g
            ious[r] = sub[r, c]
            if pred_cls[r] != gt_cls[g]:
                labels[r] = CLS
            elif sub[r, c] < params.iou_loc:
                labels[r] = LOC
            else:
                labels[r] = TP

    matched_gt = np.array(sorted({g for g in gt_index if g is not None}), dtype=int)
    for r in range(n):
        if gt_index[r] is not None:
            continue
        if matched_gt.size and iou[r, matched_gt].max() >= params.iou_match:
            labels[r] = DUP
            ious[r] = iou[r, matched_gt].max()
        elif ignored.size and iou[r, ignored].max() >= params.iou_match:
            labels[r] = IGNORE
            ious[r] = iou[r, ignored].max()
        else:
            ious[r] = iou[r, valid].max() if valid.size else 0.0

    matched_set = set(matched_gt.tolist())
    fn_indices = [int(g) for g in valid if int(g) not in matched_set]
    counts = MatchCounts(
        tp=sum(lab in (TP, LOC, CLS) for lab in labels),
        fp=sum(lab in (FP, DUP) for lab in labels),
        fn=len(fn_indices),
        n_loc=labels.count(LOC),
        n_cls=labels.count(CLS),
        n_dup=labels.count(DUP),
        n_ignored=labels.count(IGNORE),
        n_gt=int(valid.size),
    )
    return MatchResult(labels, ious, gt_index, fn_indices, counts)


def match(
    pred_xyxy: np.ndarray,
    pred_cls: Sequence[str | None],
    gt_xyxy: np.ndarray,
    gt_cls: Sequence[str],
    params: MatchParams,
) -> MatchResult:
    """Match pixel xyxy boxes on the original image; small GT become ignore regions."""
    pred = np.asarray(pred_xyxy, dtype=float).reshape(-1, 4)
    gt = np.asarray(gt_xyxy, dtype=float).reshape(-1, 4)
    if len(pred) != len(pred_cls) or len(gt) != len(gt_cls):
        raise ValueError("box and class lengths differ")
    return match_from_iou(
        pairwise_iou(pred, gt),
        pred_cls,
        gt_cls,
        params,
        gt_ignore=small_gt_mask(gt, params.min_side_px),
    )
