"""Run frozen YOLO26 (I4) and write yolo_preds.parquet (PROJECT_PLAN §7, P1-T1).

One forward of the UNFUSED model yields both heads
(see docs/spikes/yolo_neck_and_head_hooks.md):
- o2o: Detect top-k over anchors x classes, no NMS  -> pre-label (conf >= tau_pre, mappable)
- o2m: NMS                                          -> features only
Boxes with confidence >= the store threshold are kept for both heads.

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

from alce.data.class_mapping import map_coco_class_to_bdd
from alce.data.schemas import YOLO_PREDICTIONS_SCHEMA

DETECTION_HEADS = ("o2o", "o2m")
NECK_FEATURE_NAMES = ("P3", "P4", "P5")


# --- pure helpers --------------------------------------------------------------------------------


def verify_weight_checksum(weights_path: Path, expected_sha256: str) -> None:
    actual_sha256 = hashlib.sha256(Path(weights_path).read_bytes()).hexdigest()
    if actual_sha256 != expected_sha256:
        raise ValueError(
            f"{weights_path}: sha256 {actual_sha256} != expected {expected_sha256} "
            "(I4: frozen weights)"
        )


def corner_pixels_to_normalized_center(
    boxes_xyxy: np.ndarray, image_width: int, image_height: int
) -> np.ndarray:
    """xyxy pixels -> (cx, cy, w, h) normalised to 0-1, clipped to the image first."""
    boxes = np.asarray(boxes_xyxy, dtype=np.float64).reshape(-1, 4).copy()
    boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, image_width)
    boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, image_height)
    center_x = (boxes[:, 0] + boxes[:, 2]) / 2 / image_width
    center_y = (boxes[:, 1] + boxes[:, 3]) / 2 / image_height
    width = (boxes[:, 2] - boxes[:, 0]) / image_width
    height = (boxes[:, 3] - boxes[:, 1]) / image_height
    return np.stack([center_x, center_y, width, height], axis=1)


def compute_class_uncertainty(
    class_probabilities: np.ndarray, chosen_classes: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Per box: probability of the chosen class minus the best other class (top2_margin),
    and the entropy in nats of the class probabilities renormalised to sum 1 (cls_entropy)."""
    if len(chosen_classes) == 0:
        return np.zeros(0), np.zeros(0)
    probabilities = np.asarray(class_probabilities, dtype=np.float64).reshape(
        len(chosen_classes), -1
    )
    rows = np.arange(len(chosen_classes))
    chosen_probability = probabilities[rows, chosen_classes]
    other_probabilities = probabilities.copy()
    other_probabilities[rows, chosen_classes] = -np.inf
    if probabilities.shape[1] > 1:
        margin = chosen_probability - other_probabilities.max(axis=1)
    else:
        margin = chosen_probability
    normalized = probabilities / np.clip(probabilities.sum(axis=1, keepdims=True), 1e-12, None)
    entropy = -(normalized * np.log(np.clip(normalized, 1e-12, None))).sum(axis=1)
    return margin, entropy


def build_prediction_rows(
    image_id: str,
    head: str,
    boxes_xyxy: np.ndarray,
    confidences: np.ndarray,
    coco_class_indices: np.ndarray,
    class_probabilities: np.ndarray,
    image_width: int,
    image_height: int,
    coco_class_names: Mapping[int, str],
    tau_pre: float,
    first_box_id: int,
) -> dict[str, list]:
    """Columns of yolo_preds.parquet for one head of one image."""
    box_count = len(confidences)
    normalized_boxes = corner_pixels_to_normalized_center(boxes_xyxy, image_width, image_height)
    margin, entropy = compute_class_uncertainty(
        class_probabilities, np.asarray(coco_class_indices, dtype=int)
    )
    bdd_classes = [
        map_coco_class_to_bdd(coco_class_names[int(class_index)])
        for class_index in coco_class_indices
    ]
    return {
        "image_id": [image_id] * box_count,
        "box_id": list(range(first_box_id, first_box_id + box_count)),
        "head": [head] * box_count,
        "cx": normalized_boxes[:, 0].tolist(),
        "cy": normalized_boxes[:, 1].tolist(),
        "w": normalized_boxes[:, 2].tolist(),
        "h": normalized_boxes[:, 3].tolist(),
        "conf": [float(confidence) for confidence in confidences],
        "coco_cls": [int(class_index) for class_index in coco_class_indices],
        "bdd_cls": bdd_classes,
        "top2_margin": margin.tolist(),
        "cls_entropy": entropy.tolist(),
        "is_prelabel": [
            head == "o2o" and float(confidence) >= tau_pre and bdd_class is not None
            for confidence, bdd_class in zip(confidences, bdd_classes, strict=True)
        ],
    }


def compute_image_ids_checksum(image_ids: Sequence[str]) -> str:
    """sha256 of the sorted processed image ids (images with zero boxes have no rows)."""
    return hashlib.sha256("\n".join(sorted(image_ids)).encode()).hexdigest()


# --- model ---------------------------------------------------------------------------------------


@dataclass
class HeadPredictions:
    boxes_xyxy: np.ndarray  # (box count, 4) original-image pixels
    confidences: np.ndarray  # (box count,)
    coco_class_indices: np.ndarray  # (box count,)
    class_probabilities: np.ndarray  # (box count, 80) of the anchor that produced the box


@dataclass
class ImagePredictions:
    heads: dict[str, HeadPredictions]
    neck_features: dict[str, np.ndarray] = field(default_factory=dict)  # P3/P4/P5 on request


class YoloRunner:
    def __init__(
        self,
        weights_path: Path,
        expected_sha256: str,
        device: str,
        image_size: int,
        store_confidence_threshold: float,
        tau_pre: float,
        maximum_detections: int,
        o2m_nms_iou_threshold: float,
        neck_layers: Sequence[int],
    ):
        import torch
        from ultralytics import YOLO

        verify_weight_checksum(weights_path, expected_sha256)
        # Reproducibility: same input -> bit-identical output on a given machine.
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

        self.weights_path = Path(weights_path)
        self.sha256 = expected_sha256
        self.device = device
        self.image_size = image_size
        self.store_confidence_threshold = store_confidence_threshold
        self.tau_pre = tau_pre
        self.maximum_detections = maximum_detections
        self.o2m_nms_iou_threshold = o2m_nms_iou_threshold
        # Unfused model: keeps both the o2o and the o2m head.
        self.network = YOLO(str(weights_path)).model.to(device).float().eval()
        self.detect_head = self.network.model[-1]
        if list(self.detect_head.f) != list(neck_layers):
            raise ValueError(
                f"Detect inputs {self.detect_head.f} != configured neck layers {neck_layers}"
            )
        self.coco_class_names: dict[int, str] = dict(self.network.names)

    @classmethod
    def from_configuration(cls, device: str = "cuda") -> YoloRunner:
        from alce.configuration import load_configuration, resolve_path

        data = load_configuration("data")
        detector = data["detector"]
        return cls(
            weights_path=resolve_path("weights") / detector["model_file"],
            expected_sha256=detector["sha256"],
            device=device,
            image_size=int(detector["image_size"]),
            store_confidence_threshold=float(data["store_confidence_threshold"]),
            tau_pre=float(data["tau_pre"]),
            maximum_detections=int(detector["maximum_detections"]),
            o2m_nms_iou_threshold=float(detector["o2m_nms_iou_threshold"]),
            neck_layers=detector["neck_layers"],
        )

    def letterbox_images(self, images_bgr: Sequence[np.ndarray]):
        import torch
        from ultralytics.data.augment import LetterBox

        # Rectangular letterbox, identical to predict(): 1280x720 -> 640x384.
        letterbox = LetterBox((self.image_size, self.image_size), auto=True, stride=32)
        resized_images = [letterbox(image=image) for image in images_bgr]
        if len({image.shape for image in resized_images}) != 1:
            raise ValueError("images in a batch must share size after letterbox")
        # BGR -> RGB, HWC -> CHW
        batch = np.stack([image[..., ::-1].transpose(2, 0, 1) for image in resized_images])
        return torch.from_numpy(np.ascontiguousarray(batch)).to(self.device).float() / 255.0

    def _decode_head(self, raw_head):
        """Raw head dict -> (xyxy boxes (B,4,A) in letterbox pixels,
        class probabilities (B,nc,A))."""
        from ultralytics.utils.tal import dist2bbox, make_anchors

        anchors, strides = (
            tensor.transpose(0, 1)
            for tensor in make_anchors(raw_head["feats"], self.detect_head.stride, 0.5)
        )
        distances = self.detect_head.dfl(raw_head["boxes"])  # reg_max=1 -> identity
        boxes_xyxy = dist2bbox(distances, anchors.unsqueeze(0), xywh=False, dim=1)
        return boxes_xyxy * strides, raw_head["scores"].sigmoid()

    def __call__(
        self, images_bgr: Sequence[np.ndarray], return_neck_features: bool = False
    ) -> list[ImagePredictions]:
        import torch
        from ultralytics.utils import nms, ops

        batch = self.letterbox_images(images_bgr)
        captured_features: dict[str, torch.Tensor] = {}
        hooks = []
        if return_neck_features:
            hooks = [
                self.network.model[layer_index].register_forward_hook(
                    lambda _module, _inputs, output, name=name: captured_features.__setitem__(
                        name, output
                    )
                )
                for layer_index, name in zip(self.detect_head.f, NECK_FEATURE_NAMES, strict=True)
            ]
        try:
            with torch.no_grad():
                _, raw_heads = self.network(batch)
        finally:
            for hook in hooks:
                hook.remove()

        input_height_width = batch.shape[2:]
        o2o_boxes, o2o_probabilities = self._decode_head(raw_heads["one2one"])
        top_scores, top_classes, top_anchor_indices = self.detect_head.get_topk_index(
            o2o_probabilities.permute(0, 2, 1), self.maximum_detections
        )
        o2m_boxes, o2m_probabilities = self._decode_head(raw_heads["one2many"])
        o2m_boxes_xywh = ops.xyxy2xywh(o2m_boxes.transpose(1, 2)).transpose(1, 2)
        o2m_detections, o2m_kept_anchor_indices = nms.non_max_suppression(
            torch.cat([o2m_boxes_xywh, o2m_probabilities], 1),
            self.store_confidence_threshold,
            self.o2m_nms_iou_threshold,
            max_det=self.maximum_detections,
            return_idxs=True,
        )

        results = []
        for batch_index, image in enumerate(images_bgr):
            kept = top_scores[batch_index, :, 0] >= self.store_confidence_threshold
            anchor_indices = top_anchor_indices[batch_index][kept]
            o2o_image_boxes = o2o_boxes[batch_index].T[anchor_indices].clone()
            o2o_image_boxes = ops.scale_boxes(input_height_width, o2o_image_boxes, image.shape)
            o2o_predictions = HeadPredictions(
                boxes_xyxy=o2o_image_boxes.cpu().numpy(),
                confidences=top_scores[batch_index, kept, 0].cpu().numpy(),
                coco_class_indices=top_classes[batch_index, kept, 0].long().cpu().numpy(),
                class_probabilities=o2o_probabilities[batch_index].T[anchor_indices].cpu().numpy(),
            )

            image_detections = o2m_detections[batch_index].clone()
            image_detections[:, :4] = ops.scale_boxes(
                input_height_width, image_detections[:, :4], image.shape
            )
            kept_anchors = o2m_kept_anchor_indices[batch_index].long()
            o2m_predictions = HeadPredictions(
                boxes_xyxy=image_detections[:, :4].cpu().numpy(),
                confidences=image_detections[:, 4].cpu().numpy(),
                coco_class_indices=image_detections[:, 5].long().cpu().numpy(),
                class_probabilities=o2m_probabilities[batch_index].T[kept_anchors].cpu().numpy(),
            )
            predictions = ImagePredictions(heads={"o2o": o2o_predictions, "o2m": o2m_predictions})
            if return_neck_features:
                predictions.neck_features = {
                    name: tensor[batch_index].cpu().numpy()
                    for name, tensor in captured_features.items()
                }
            results.append(predictions)
        return results


def summarize_predictions(
    table: pa.Table, tau_pre: float, image_ids: Sequence[str] | None = None
) -> str:
    """Human-readable sanity summary. Pass `image_ids` (all processed images) so images
    without any box are counted too."""
    predictions = table.to_pandas()
    all_image_ids = (
        sorted(image_ids) if image_ids is not None else sorted(predictions["image_id"].unique())
    )
    prelabels = predictions[predictions["is_prelabel"]]
    prelabels_per_image = prelabels.groupby("image_id").size().reindex(all_image_ids, fill_value=0)
    confident_o2o = predictions[(predictions["head"] == "o2o") & (predictions["conf"] >= tau_pre)]
    unmappable = confident_o2o[confident_o2o["bdd_cls"].isna()]
    images_without_boxes = len(set(all_image_ids) - set(predictions["image_id"]))
    head_counts = "  ".join(
        f"{head}={int((predictions['head'] == head).sum())}" for head in DETECTION_HEADS
    )
    lines = [
        f"images: {len(all_image_ids)}  without any stored box: {images_without_boxes}",
        f"stored boxes: {len(predictions)}  {head_counts}",
        f"pre-label boxes: {len(prelabels)}  per image mean {prelabels_per_image.mean():.2f}  "
        f"median {prelabels_per_image.median():.0f}  max {prelabels_per_image.max()}  "
        f"images with 0: {int((prelabels_per_image == 0).sum())}",
        f"o2o conf >= {tau_pre} but unmappable (dropped): {len(unmappable)}  "
        f"top COCO classes: {unmappable['coco_cls'].value_counts().head(5).to_dict()}",
        "pre-label per class:",
    ]
    lines += [
        f"  {class_name:<14}{int(count):>8}"
        for class_name, count in prelabels["bdd_cls"].value_counts().items()
    ]
    return "\n".join(lines)


def run_yolo_on_images(
    image_paths: Sequence[Path],
    runner: YoloRunner,
    batch_size: int = 16,
    show_progress: bool = False,
) -> pa.Table:
    import cv2

    columns: dict[str, list] = {name: [] for name in YOLO_PREDICTIONS_SCHEMA.names}
    paths = list(image_paths)
    for batch_start in range(0, len(paths), batch_size):
        batch_paths = paths[batch_start : batch_start + batch_size]
        images = []
        for path in batch_paths:
            image = cv2.imread(str(path))
            if image is None:
                raise FileNotFoundError(f"cannot read image {path}")
            images.append(image)
        for path, image, image_predictions in zip(batch_paths, images, runner(images), strict=True):
            image_height, image_width = image.shape[:2]
            next_box_id = 0
            for head in DETECTION_HEADS:
                head_predictions = image_predictions.heads[head]
                # box_id ordered by confidence within each head
                order = np.argsort(-head_predictions.confidences, kind="stable")
                rows = build_prediction_rows(
                    Path(path).stem,
                    head,
                    head_predictions.boxes_xyxy[order],
                    head_predictions.confidences[order],
                    head_predictions.coco_class_indices[order],
                    head_predictions.class_probabilities[order],
                    image_width,
                    image_height,
                    runner.coco_class_names,
                    runner.tau_pre,
                    next_box_id,
                )
                next_box_id += len(order)
                for column_name, values in rows.items():
                    columns[column_name].extend(values)
        if show_progress:
            processed = min(batch_start + batch_size, len(paths))
            print(f"\r{processed}/{len(paths)}", end="", flush=True)
    if show_progress:
        print()
    return pa.Table.from_pydict(columns, schema=YOLO_PREDICTIONS_SCHEMA)
