"""Run frozen YOLO26 (I4) and write yolo_preds.parquet (PROJECT_PLAN §7, P1-T1).

One forward of the UNFUSED model yields both heads (see docs/spikes/yolo_hooks.md):
- o2o: Detect top-k over anchors x classes, no NMS  -> pre-label (conf >= tau_pre, mappable)
- o2m: NMS                                          -> features only
Boxes with conf >= conf_store are stored for both heads.

`model.predict()` is deliberately not used: it fuses the model (dropping one head) and
caches its predictor, so it cannot give both heads from one pass.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pyarrow as pa

from alce.data.classmap import coco_to_bdd
from alce.data.schemas import YOLO_PREDS

HEADS = ("o2o", "o2m")


# --- pure helpers --------------------------------------------------------------------------------


def verify_weights(path: Path, sha256: str) -> None:
    digest = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    if digest != sha256:
        raise ValueError(f"{path}: sha256 {digest} != expected {sha256} (I4: frozen weights)")


def xyxy_to_cxcywh_norm(xyxy: np.ndarray, width: int, height: int) -> np.ndarray:
    b = np.asarray(xyxy, dtype=np.float64).reshape(-1, 4).copy()
    b[:, [0, 2]] = b[:, [0, 2]].clip(0, width)
    b[:, [1, 3]] = b[:, [1, 3]].clip(0, height)
    cx = (b[:, 0] + b[:, 2]) / 2 / width
    cy = (b[:, 1] + b[:, 3]) / 2 / height
    w = (b[:, 2] - b[:, 0]) / width
    h = (b[:, 3] - b[:, 1]) / height
    return np.stack([cx, cy, w, h], axis=1)


def class_uncertainty(probs: np.ndarray, cls: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per box: prob(chosen class) - best other class prob, and entropy (nats) of the
    class probs renormalised to sum 1."""
    if len(cls) == 0:
        return np.zeros(0), np.zeros(0)
    p = np.asarray(probs, dtype=np.float64).reshape(len(cls), -1)
    rows = np.arange(len(cls))
    chosen = p[rows, cls]
    other = p.copy()
    other[rows, cls] = -np.inf
    margin = chosen - other.max(axis=1) if p.shape[1] > 1 else chosen
    q = p / np.clip(p.sum(axis=1, keepdims=True), 1e-12, None)
    entropy = -(q * np.log(np.clip(q, 1e-12, None))).sum(axis=1)
    return margin, entropy


def build_rows(
    image_id: str,
    head: str,
    xyxy: np.ndarray,
    conf: np.ndarray,
    coco_cls: np.ndarray,
    probs: np.ndarray,
    width: int,
    height: int,
    coco_names: Mapping[int, str],
    tau_pre: float,
    first_box_id: int,
) -> dict[str, list]:
    n = len(conf)
    box = xyxy_to_cxcywh_norm(xyxy, width, height)
    margin, entropy = class_uncertainty(probs, np.asarray(coco_cls, dtype=int))
    bdd = [coco_to_bdd(coco_names[int(c)]) for c in coco_cls]
    return {
        "image_id": [image_id] * n,
        "box_id": list(range(first_box_id, first_box_id + n)),
        "head": [head] * n,
        "cx": box[:, 0].tolist(),
        "cy": box[:, 1].tolist(),
        "w": box[:, 2].tolist(),
        "h": box[:, 3].tolist(),
        "conf": [float(c) for c in conf],
        "coco_cls": [int(c) for c in coco_cls],
        "bdd_cls": bdd,
        "top2_margin": margin.tolist(),
        "cls_entropy": entropy.tolist(),
        "is_prelabel": [
            head == "o2o" and float(c) >= tau_pre and b is not None
            for c, b in zip(conf, bdd, strict=True)
        ],
    }


# --- model ---------------------------------------------------------------------------------------


@dataclass
class HeadOutput:
    xyxy: np.ndarray  # (n, 4) original-image pixels
    conf: np.ndarray  # (n,)
    cls: np.ndarray  # (n,) COCO index
    probs: np.ndarray  # (n, 80) class probabilities of the source anchor


@dataclass
class ImageOutput:
    heads: dict[str, HeadOutput]
    feats: dict[str, np.ndarray] = field(default_factory=dict)  # P3/P4/P5, filled on request


class YoloRunner:
    def __init__(
        self,
        weights: Path,
        sha256: str,
        device: str,
        imgsz: int,
        conf_store: float,
        tau_pre: float,
        max_det: int,
        o2m_nms_iou: float,
        neck_layers: Sequence[int],
    ):
        import torch
        from ultralytics import YOLO

        verify_weights(weights, sha256)
        # Reproducibility: same input -> bit-identical output on a given machine.
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

        self.weights, self.sha256 = Path(weights), sha256
        self.device, self.imgsz = device, imgsz
        self.conf_store, self.tau_pre = conf_store, tau_pre
        self.max_det, self.o2m_nms_iou = max_det, o2m_nms_iou
        self.net = YOLO(str(weights)).model.to(device).float().eval()  # unfused: both heads
        self.det = self.net.model[-1]
        if list(self.det.f) != list(neck_layers):
            raise ValueError(f"Detect inputs {self.det.f} != configured neck layers {neck_layers}")
        self.names: dict[int, str] = dict(self.net.names)

    @classmethod
    def from_config(cls, device: str = "cuda") -> YoloRunner:
        from alce.config import load_config, resolve_path

        cfg = load_config("data")
        det = cfg["detector"]
        return cls(
            weights=resolve_path("weights") / det["model"],
            sha256=det["sha256"],
            device=device,
            imgsz=int(det["imgsz"]),
            conf_store=float(cfg["conf_store"]),
            tau_pre=float(cfg["tau_pre"]),
            max_det=int(det["max_det"]),
            o2m_nms_iou=float(det["o2m_nms_iou"]),
            neck_layers=det["neck_layers"],
        )

    def preprocess(self, images_bgr: Sequence[np.ndarray]):
        import torch
        from ultralytics.data.augment import LetterBox

        lb = LetterBox((self.imgsz, self.imgsz), auto=True, stride=32)  # rect, as predict()
        ims = [lb(image=im) for im in images_bgr]
        if len({im.shape for im in ims}) != 1:
            raise ValueError("images in a batch must share size after letterbox")
        x = np.stack([im[..., ::-1].transpose(2, 0, 1) for im in ims])  # BGR->RGB, HWC->CHW
        return torch.from_numpy(np.ascontiguousarray(x)).to(self.device).float() / 255.0

    def __call__(
        self, images_bgr: Sequence[np.ndarray], return_feats: bool = False
    ) -> list[ImageOutput]:
        import torch
        from ultralytics.utils import nms, ops
        from ultralytics.utils.tal import dist2bbox, make_anchors

        x = self.preprocess(images_bgr)
        feats: dict[str, torch.Tensor] = {}
        hooks = []
        if return_feats:
            hooks = [
                self.net.model[i].register_forward_hook(
                    lambda _m, _i, out, k=k: feats.__setitem__(k, out)
                )
                for i, k in zip(self.det.f, ("P3", "P4", "P5"), strict=True)
            ]
        try:
            with torch.no_grad():
                _, raw = self.net(x)
        finally:
            for h in hooks:
                h.remove()

        def decode(head):
            anchors, strides = (
                a.transpose(0, 1) for a in make_anchors(head["feats"], self.det.stride, 0.5)
            )
            xyxy = dist2bbox(self.det.dfl(head["boxes"]), anchors.unsqueeze(0), xywh=False, dim=1)
            return xyxy * strides, head["scores"].sigmoid()  # (B,4,A), (B,nc,A)

        in_hw = x.shape[2:]
        o2o_xyxy, o2o_prob = decode(raw["one2one"])
        top_scores, top_cls, top_idx = self.det.get_topk_index(
            o2o_prob.permute(0, 2, 1), self.max_det
        )
        m_xyxy, m_prob = decode(raw["one2many"])
        m_xywh = ops.xyxy2xywh(m_xyxy.transpose(1, 2)).transpose(1, 2)
        m_out, m_keep = nms.non_max_suppression(
            torch.cat([m_xywh, m_prob], 1),
            self.conf_store,
            self.o2m_nms_iou,
            max_det=self.max_det,
            return_idxs=True,
        )

        results = []
        for b, im in enumerate(images_bgr):
            # o2o
            keep = top_scores[b, :, 0] >= self.conf_store
            idx = top_idx[b][keep]
            boxes = o2o_xyxy[b].T[idx].clone()
            boxes = ops.scale_boxes(in_hw, boxes, im.shape)
            o2o = HeadOutput(
                xyxy=boxes.cpu().numpy(),
                conf=top_scores[b, keep, 0].cpu().numpy(),
                cls=top_cls[b, keep, 0].long().cpu().numpy(),
                probs=o2o_prob[b].T[idx].cpu().numpy(),
            )
            # o2m
            det_b = m_out[b].clone()
            det_b[:, :4] = ops.scale_boxes(in_hw, det_b[:, :4], im.shape)
            o2m = HeadOutput(
                xyxy=det_b[:, :4].cpu().numpy(),
                conf=det_b[:, 4].cpu().numpy(),
                cls=det_b[:, 5].long().cpu().numpy(),
                probs=m_prob[b].T[m_keep[b].long()].cpu().numpy(),
            )
            out = ImageOutput(heads={"o2o": o2o, "o2m": o2m})
            if return_feats:
                out.feats = {k: v[b].cpu().numpy() for k, v in feats.items()}
            results.append(out)
        return results


def image_ids_digest(image_ids: Sequence[str]) -> str:
    """sha256 of the sorted processed image ids (images with zero boxes have no rows)."""
    return hashlib.sha256("\n".join(sorted(image_ids)).encode()).hexdigest()


def summarize(table: pa.Table, tau_pre: float, image_ids: Sequence[str] | None = None) -> str:
    """Human-readable sanity summary. Pass `image_ids` (all processed images) so images
    without any box are counted too."""
    df = table.to_pandas()
    ids = sorted(image_ids) if image_ids is not None else sorted(df["image_id"].unique())
    pre = df[df["is_prelabel"]]
    per_img = pre.groupby("image_id").size().reindex(ids, fill_value=0)
    o2o_hi = df[(df["head"] == "o2o") & (df["conf"] >= tau_pre)]
    unmappable = o2o_hi[o2o_hi["bdd_cls"].isna()]
    lines = [
        f"images: {len(ids)}  without any stored box: {len(set(ids) - set(df['image_id']))}",
        f"stored boxes: {len(df)}  "
        + "  ".join(f"{h}={int((df['head'] == h).sum())}" for h in HEADS),
        f"pre-label boxes: {len(pre)}  per image mean {per_img.mean():.2f}  "
        f"median {per_img.median():.0f}  max {per_img.max()}  "
        f"images with 0: {int((per_img == 0).sum())}",
        f"o2o conf >= {tau_pre} but unmappable (dropped): {len(unmappable)}  "
        f"top: {unmappable['coco_cls'].value_counts().head(5).to_dict()}",
        "pre-label per class:",
    ]
    lines += [f"  {cls:<14}{int(n):>8}" for cls, n in pre["bdd_cls"].value_counts().items()]
    return "\n".join(lines)


def run_inference(
    image_paths: Sequence[Path],
    runner: YoloRunner,
    batch_size: int = 16,
    progress: bool = False,
) -> pa.Table:
    import cv2

    cols: dict[str, list] = {name: [] for name in YOLO_PREDS.names}
    paths = list(image_paths)
    for start in range(0, len(paths), batch_size):
        chunk = paths[start : start + batch_size]
        images = []
        for p in chunk:
            im = cv2.imread(str(p))
            if im is None:
                raise FileNotFoundError(f"cannot read image {p}")
            images.append(im)
        for p, im, out in zip(chunk, images, runner(images), strict=True):
            h, w = im.shape[:2]
            next_id = 0
            for head in HEADS:
                o = out.heads[head]
                order = np.argsort(-o.conf, kind="stable")  # box_id by conf within head
                rows = build_rows(
                    Path(p).stem,
                    head,
                    o.xyxy[order],
                    o.conf[order],
                    o.cls[order],
                    o.probs[order],
                    w,
                    h,
                    runner.names,
                    runner.tau_pre,
                    next_id,
                )
                next_id += len(order)
                for k, v in rows.items():
                    cols[k].extend(v)
        if progress:
            print(f"\r{min(start + batch_size, len(paths))}/{len(paths)}", end="", flush=True)
    if progress:
        print()
    return pa.Table.from_pydict(cols, schema=YOLO_PREDS)
