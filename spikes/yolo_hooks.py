"""Spike S1: YOLO26-s neck features (P3/P4/P5) + both detection heads in ONE forward pass.

Run from the repo root:  python spikes/yolo_hooks.py [--n 5] [--device cuda]

What it shows
- which layers feed Detect (P3/P4/P5) and their real shapes / channels
- raw outputs of the one-to-many (o2m) and one-to-one (o2o) heads from the unfused model
- our decoding reproduces model.predict() exactly:
    o2o top-k (no NMS)  == predict(nms=False)
    o2m + NMS           == predict()            (ultralytics default)
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import cv2
import numpy as np
import torch
import ultralytics
from ultralytics import YOLO
from ultralytics.data.augment import LetterBox
from ultralytics.utils import nms, ops
from ultralytics.utils.tal import dist2bbox, make_anchors

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = ROOT / "data/weights/yolo26s.pt"
IMAGES = ROOT / "tests/fixtures/bdd/images"
IMGSZ, CONF_PRE, CONF_STORE, NMS_IOU = 640, 0.25, 0.05, 0.7


def preprocess(path: Path, device: str) -> tuple[torch.Tensor, np.ndarray]:
    im0 = cv2.imread(str(path))  # BGR, HWC
    im = LetterBox((IMGSZ, IMGSZ), auto=True, stride=32)(image=im0)  # rect, same as predict()
    x = torch.from_numpy(np.ascontiguousarray(im[..., ::-1].transpose(2, 0, 1)))
    return (x.float() / 255.0).unsqueeze(0).to(device), im0


def decode(det, head: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
    """Raw head dict -> (xyxy boxes (B,4,A) in letterbox px, class probs (B,nc,A))."""
    anchors, strides = (a.transpose(0, 1) for a in make_anchors(head["feats"], det.stride, 0.5))
    dist = det.dfl(head["boxes"])  # reg_max=1 -> identity
    xyxy = dist2bbox(dist, anchors.unsqueeze(0), xywh=False, dim=1) * strides
    return xyxy, head["scores"].sigmoid()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    sha = hashlib.sha256(WEIGHTS.read_bytes()).hexdigest()
    print(f"ultralytics {ultralytics.__version__}  torch {torch.__version__}  device {args.device}")
    print(f"weights {WEIGHTS.name}  sha256 {sha}")

    yolo = YOLO(str(WEIGHTS))
    net = yolo.model.to(args.device).float().eval()  # NOT fused: keeps both heads
    # predict() caches its predictor (fused, one head only): one instance per reference mode.
    ref_o2o, ref_o2m = YOLO(str(WEIGHTS)), YOLO(str(WEIGHTS))
    det = net.model[-1]
    print(f"Detect inputs (neck layers): {det.f}  strides {det.stride.tolist()}  nc {det.nc}")

    feats: dict[str, torch.Tensor] = {}
    hooks = [
        net.model[i].register_forward_hook(lambda _m, _i, out, k=k: feats.__setitem__(k, out))
        for i, k in zip(det.f, ("P3", "P4", "P5"), strict=True)
    ]

    paths = sorted(IMAGES.glob("*.jpg"))[: args.n]
    for path in paths:
        x, im0 = preprocess(path, args.device)
        with torch.no_grad():
            _, raw = net(x)  # eval: (decoded, {"one2many": {...}, "one2one": {...}})
        print(f"\n== {path.name}  orig {im0.shape[1]}x{im0.shape[0]}  input {tuple(x.shape)}")
        for k, t in feats.items():
            print(f"  {k}: {tuple(t.shape)}  dtype {t.dtype}")
        for name in ("one2many", "one2one"):
            h = raw[name]
            same = all(a is b for a, b in zip(h["feats"], feats.values(), strict=True))
            print(
                f"  {name}: boxes {tuple(h['boxes'].shape)} scores {tuple(h['scores'].shape)}"
                f"  feats==hooks {same}"
            )

        # --- o2o: top-k, no NMS (what predict(nms=False) does) -------------------------------
        xyxy, prob = decode(det, raw["one2one"])
        o2o = det.postprocess(torch.cat([xyxy, prob], 1).permute(0, 2, 1))[0]  # (300, 6)
        o2o = o2o[o2o[:, 4] >= CONF_PRE].clone()
        o2o[:, :4] = ops.scale_boxes(x.shape[2:], o2o[:, :4], im0.shape)
        ref = ref_o2o.predict(
            im0, imgsz=IMGSZ, conf=CONF_PRE, nms=False, verbose=False, device=args.device
        )[0].boxes.data
        report("o2o vs predict(nms=False)", o2o, ref)

        # --- o2m + NMS (predict default) --------------------------------------------------------
        xyxy_m, prob_m = decode(det, raw["one2many"])
        xywh_m = ops.xyxy2xywh(xyxy_m.transpose(1, 2)).transpose(1, 2)
        o2m = nms.non_max_suppression(
            torch.cat([xywh_m, prob_m], 1), CONF_PRE, NMS_IOU, max_det=300
        )[0]
        o2m[:, :4] = ops.scale_boxes(x.shape[2:], o2m[:, :4], im0.shape)
        ref_m = ref_o2m.predict(
            im0, imgsz=IMGSZ, conf=CONF_PRE, iou=NMS_IOU, verbose=False, device=args.device
        )[0].boxes.data
        report("o2m+NMS vs predict()", o2m, ref_m)

        n_store = int((prob.amax(1) >= CONF_STORE).sum())
        print(f"  anchors >= {CONF_STORE} (o2o, max class prob): {n_store}")

    for h in hooks:
        h.remove()


def report(name: str, ours: torch.Tensor, ref: torch.Tensor) -> None:
    ours, ref = ours[ours[:, 4].argsort(descending=True)], ref[ref[:, 4].argsort(descending=True)]
    if len(ours) != len(ref):
        print(f"  {name}: COUNT MISMATCH ours {len(ours)} ref {len(ref)}")
        return
    diff = (ours - ref).abs().max().item() if len(ours) else 0.0
    cls_ok = bool((ours[:, 5] == ref[:, 5]).all()) if len(ours) else True
    print(f"  {name}: {len(ours)} boxes  max|diff| {diff:.2e}  classes equal {cls_ok}")


if __name__ == "__main__":
    main()
