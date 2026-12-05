"""Spike S1: YOLO26-s neck features (P3/P4/P5) + both detection heads in ONE forward pass.

Run from the repo root:  python spikes/yolo_neck_and_head_hooks.py [--image-count 5] [--device cuda]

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

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
WEIGHTS_PATH = REPOSITORY_ROOT / "data/weights/yolo26s.pt"
IMAGES_DIRECTORY = REPOSITORY_ROOT / "tests/fixtures/bdd/images"
IMAGE_SIZE = 640
PRELABEL_CONFIDENCE_THRESHOLD = 0.25
STORE_CONFIDENCE_THRESHOLD = 0.05
NMS_IOU_THRESHOLD = 0.7


def letterbox_image(path: Path, device: str) -> tuple[torch.Tensor, np.ndarray]:
    original_image = cv2.imread(str(path))  # BGR, HWC
    # rectangular letterbox, same as predict()
    resized = LetterBox((IMAGE_SIZE, IMAGE_SIZE), auto=True, stride=32)(image=original_image)
    tensor = torch.from_numpy(np.ascontiguousarray(resized[..., ::-1].transpose(2, 0, 1)))
    return (tensor.float() / 255.0).unsqueeze(0).to(device), original_image


def decode_head(
    detect_head, raw_head: dict[str, torch.Tensor]
) -> tuple[torch.Tensor, torch.Tensor]:
    """Raw head dict -> (xyxy boxes (B,4,A) in letterbox pixels,
    class probabilities (B,nc,A))."""
    anchors, strides = (
        tensor.transpose(0, 1)
        for tensor in make_anchors(raw_head["feats"], detect_head.stride, 0.5)
    )
    distances = detect_head.dfl(raw_head["boxes"])  # reg_max=1 -> identity
    boxes_xyxy = dist2bbox(distances, anchors.unsqueeze(0), xywh=False, dim=1) * strides
    return boxes_xyxy, raw_head["scores"].sigmoid()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--image-count", type=int, default=5)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    arguments = parser.parse_args()
    device = arguments.device

    weights_sha256 = hashlib.sha256(WEIGHTS_PATH.read_bytes()).hexdigest()
    print(f"ultralytics {ultralytics.__version__}  torch {torch.__version__}  device {device}")
    print(f"weights {WEIGHTS_PATH.name}  sha256 {weights_sha256}")

    network = YOLO(str(WEIGHTS_PATH)).model.to(device).float().eval()  # NOT fused: both heads
    # predict() caches its predictor (fused, one head only): one instance per reference mode.
    reference_o2o_model, reference_o2m_model = YOLO(str(WEIGHTS_PATH)), YOLO(str(WEIGHTS_PATH))
    detect_head = network.model[-1]
    print(
        f"Detect inputs (neck layers): {detect_head.f}  strides {detect_head.stride.tolist()}  "
        f"classes {detect_head.nc}"
    )

    neck_features: dict[str, torch.Tensor] = {}
    hooks = [
        network.model[layer_index].register_forward_hook(
            lambda _module, _inputs, output, name=name: neck_features.__setitem__(name, output)
        )
        for layer_index, name in zip(detect_head.f, ("P3", "P4", "P5"), strict=True)
    ]

    image_paths = sorted(IMAGES_DIRECTORY.glob("*.jpg"))[: arguments.image_count]
    for path in image_paths:
        batch, original_image = letterbox_image(path, device)
        with torch.no_grad():
            _, raw_heads = network(batch)  # eval: (decoded, {"one2many": {...}, "one2one": {...}})
        print(
            f"\n== {path.name}  original {original_image.shape[1]}x{original_image.shape[0]}  "
            f"input {tuple(batch.shape)}"
        )
        for name, feature in neck_features.items():
            print(f"  {name}: {tuple(feature.shape)}  dtype {feature.dtype}")
        for head_name in ("one2many", "one2one"):
            raw_head = raw_heads[head_name]
            features_are_hooked_tensors = all(
                head_feature is hooked_feature
                for head_feature, hooked_feature in zip(
                    raw_head["feats"], neck_features.values(), strict=True
                )
            )
            print(
                f"  {head_name}: boxes {tuple(raw_head['boxes'].shape)} "
                f"scores {tuple(raw_head['scores'].shape)}  "
                f"features are hooked tensors {features_are_hooked_tensors}"
            )

        input_height_width = batch.shape[2:]
        # --- o2o: top-k, no NMS (what predict(nms=False) does) -------------------------------
        o2o_boxes, o2o_probabilities = decode_head(detect_head, raw_heads["one2one"])
        o2o_detections = detect_head.postprocess(
            torch.cat([o2o_boxes, o2o_probabilities], 1).permute(0, 2, 1)
        )[0]  # (300, 6)
        o2o_detections = o2o_detections[
            o2o_detections[:, 4] >= PRELABEL_CONFIDENCE_THRESHOLD
        ].clone()
        o2o_detections[:, :4] = ops.scale_boxes(
            input_height_width, o2o_detections[:, :4], original_image.shape
        )
        reference_o2o = reference_o2o_model.predict(
            original_image,
            imgsz=IMAGE_SIZE,
            conf=PRELABEL_CONFIDENCE_THRESHOLD,
            nms=False,
            verbose=False,
            device=device,
        )[0].boxes.data
        report_difference("o2o vs predict(nms=False)", o2o_detections, reference_o2o)

        # --- o2m + NMS (predict default) --------------------------------------------------------
        o2m_boxes, o2m_probabilities = decode_head(detect_head, raw_heads["one2many"])
        o2m_boxes_xywh = ops.xyxy2xywh(o2m_boxes.transpose(1, 2)).transpose(1, 2)
        o2m_detections = nms.non_max_suppression(
            torch.cat([o2m_boxes_xywh, o2m_probabilities], 1),
            PRELABEL_CONFIDENCE_THRESHOLD,
            NMS_IOU_THRESHOLD,
            max_det=300,
        )[0]
        o2m_detections[:, :4] = ops.scale_boxes(
            input_height_width, o2m_detections[:, :4], original_image.shape
        )
        reference_o2m = reference_o2m_model.predict(
            original_image,
            imgsz=IMAGE_SIZE,
            conf=PRELABEL_CONFIDENCE_THRESHOLD,
            iou=NMS_IOU_THRESHOLD,
            verbose=False,
            device=device,
        )[0].boxes.data
        report_difference("o2m+NMS vs predict()", o2m_detections, reference_o2m)

        stored_anchor_count = int((o2o_probabilities.amax(1) >= STORE_CONFIDENCE_THRESHOLD).sum())
        print(
            f"  anchors >= {STORE_CONFIDENCE_THRESHOLD} (o2o, max class probability): "
            f"{stored_anchor_count}"
        )

    for hook in hooks:
        hook.remove()


def report_difference(name: str, ours: torch.Tensor, reference: torch.Tensor) -> None:
    ours = ours[ours[:, 4].argsort(descending=True)]
    reference = reference[reference[:, 4].argsort(descending=True)]
    if len(ours) != len(reference):
        print(f"  {name}: COUNT MISMATCH ours {len(ours)} reference {len(reference)}")
        return
    maximum_difference = (ours - reference).abs().max().item() if len(ours) else 0.0
    classes_equal = bool((ours[:, 5] == reference[:, 5]).all()) if len(ours) else True
    print(
        f"  {name}: {len(ours)} boxes  max|difference| {maximum_difference:.2e}  "
        f"classes equal {classes_equal}"
    )


if __name__ == "__main__":
    main()
