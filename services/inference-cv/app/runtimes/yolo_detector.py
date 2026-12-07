"""YOLO11n object detection runtime (ONNX Runtime / local PyTorch / labeled synthetic dev)."""

import hashlib
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
import torch

from app.config import settings
from app.core.exceptions import ModelNotReadyError
from app.runtimes.base import letterbox_rgb, nms_boxes_numpy, sha256_file
from app.schemas.vision import BoundingBoxXYXY, DetectionItem


class YOLOObjectDetector:
    task = "detect"
    license_name = "AGPL-3.0 (Ultralytics YOLO11; see docs/model-cards/yolo-detection.md)"
    input_size = (640, 640)

    def __init__(
        self,
        *,
        model_cache_dir: str | None = None,
        class_names: list[str] | None = None,
        allow_synthetic: bool | None = None,
    ) -> None:
        self.model_id = settings.yolo_model_id
        self.model_version = settings.yolo_model_version
        self.class_names = class_names or [
            "vehicle",
            "person",
            "building",
            "road_infrastructure",
            "obstacle",
        ]
        self.preprocessing_config: dict[str, Any] = {
            "resize": list(self.input_size),
            "mode": "letterbox_114",
            "scale": "0_to_1_rgb",
        }
        self._cache_dir = Path(model_cache_dir or settings.model_cache_dir)
        self._allow_synthetic = (
            settings.allow_synthetic_weights_fallback
            if allow_synthetic is None
            else allow_synthetic
        )

        self._ort_session: ort.InferenceSession | None = None
        self._ultra_model: Any | None = None
        self._synthetic_proj: torch.nn.Conv2d | None = None

        self.weights_source = "uninitialized"
        self.weights_sha256 = "none"
        self.backend: str = "onnxruntime"
        self.device: str = settings.compute_device
        self.is_mock: bool = False
        self.ready: bool = False

        self._load_weights()

    def _load_weights(self) -> None:
        onnx_path = self._cache_dir / settings.yolo_onnx_filename
        pt_path = self._cache_dir / settings.yolo_pt_filename

        if onnx_path.is_file():
            providers = [settings.onnx_execution_provider]
            if "CPUExecutionProvider" not in providers:
                providers.append("CPUExecutionProvider")
            self._ort_session = ort.InferenceSession(str(onnx_path), providers=providers)
            self.weights_sha256 = sha256_file(onnx_path)
            self.weights_source = "onnx_local"
            self.backend = "onnxruntime"
            self.is_mock = False
            self.ready = True
            return

        if pt_path.is_file():
            from ultralytics import YOLO

            self._ultra_model = YOLO(str(pt_path))
            self.weights_sha256 = sha256_file(pt_path)
            self.weights_source = "pytorch_local"
            self.backend = "pytorch"
            self.is_mock = False
            self.ready = True
            return

        if self._allow_synthetic:
            gen = torch.Generator().manual_seed(1101)
            conv = torch.nn.Conv2d(3, 4 + len(self.class_names), kernel_size=16, stride=16)
            with torch.no_grad():
                conv.weight.normal_(0.0, 0.15, generator=gen)
                if conv.bias is not None:
                    conv.bias.zero_()
            conv.eval()
            self._synthetic_proj = conv
            raw_bytes = conv.weight.detach().cpu().numpy().tobytes()
            self.weights_sha256 = hashlib.sha256(raw_bytes).hexdigest()
            self.weights_source = "synthetic_untrained_dev"
            self.backend = "pytorch"
            self.device = "cpu"
            self.is_mock = True
            self.ready = True
            return

        raise ModelNotReadyError(
            f"YOLO weights not found in '{self._cache_dir}' ({settings.yolo_onnx_filename} "
            f"or {settings.yolo_pt_filename}) and synthetic fallback is disabled."
        )

    def predict(
        self,
        rgb: np.ndarray,
        *,
        confidence_threshold: float = 0.25,
        iou_threshold: float = 0.45,
        allowed_classes: set[str] | None = None,
    ) -> list[DetectionItem]:
        if not self.ready:
            raise ModelNotReadyError("YOLO detector is not initialized.")

        orig_h, orig_w = rgb.shape[:2]

        if self._ultra_model is not None:
            results = self._ultra_model.predict(
                rgb,
                conf=confidence_threshold,
                iou=iou_threshold,
                verbose=False,
                device=self.device,
            )
            items: list[DetectionItem] = []
            if results:
                r0 = results[0]
                names_map = r0.names
                for box in r0.boxes:
                    cls_id = int(box.cls.item())
                    cls_name = str(names_map.get(cls_id, f"class_{cls_id}"))
                    if allowed_classes and cls_name not in allowed_classes:
                        continue
                    conf = float(box.conf.item())
                    x1, y1, x2, y2 = [float(v) for v in box.xyxy[0].tolist()]
                    items.append(
                        self._make_item(cls_id, cls_name, conf, x1, y1, x2, y2, orig_w, orig_h)
                    )
            return items

        chw, scale, (pad_left, pad_top) = letterbox_rgb(rgb, self.input_size)

        if self._ort_session is not None:
            inp_name = self._ort_session.get_inputs()[0].name
            raw_out = self._ort_session.run(None, {inp_name: chw})[0]
            return self._decode_yolo_head(
                raw_out,
                scale=scale,
                pad_left=pad_left,
                pad_top=pad_top,
                orig_w=orig_w,
                orig_h=orig_h,
                confidence_threshold=confidence_threshold,
                iou_threshold=iou_threshold,
                allowed_classes=allowed_classes,
            )

        assert self._synthetic_proj is not None
        with torch.no_grad():
            feat = self._synthetic_proj(torch.from_numpy(chw))  # [1, 4+C, 40, 40]
        b, ch, gh, gw = feat.shape
        flat = feat.reshape(b, ch, gh * gw).numpy()

        # Construct anchor-centered synthetic box proposals in 640x640 letterbox space
        gy, gx = np.meshgrid(np.arange(gh), np.arange(gw), indexing="ij")
        cx = ((gx.ravel() + 0.5) * 16.0) + np.tanh(flat[0, 0]) * 8.0
        cy = ((gy.ravel() + 0.5) * 16.0) + np.tanh(flat[0, 1]) * 8.0
        bw = (1.0 / (1.0 + np.exp(-flat[0, 2]))) * 96.0 + 24.0
        bh = (1.0 / (1.0 + np.exp(-flat[0, 3]))) * 96.0 + 24.0
        cls_probs = 1.0 / (1.0 + np.exp(-flat[0, 4:]))

        packed = np.vstack([cx, cy, bw, bh, cls_probs])[None, ...]
        return self._decode_yolo_head(
            packed,
            scale=scale,
            pad_left=pad_left,
            pad_top=pad_top,
            orig_w=orig_w,
            orig_h=orig_h,
            confidence_threshold=confidence_threshold,
            iou_threshold=iou_threshold,
            allowed_classes=allowed_classes,
            max_detections=15,
        )

    def _decode_yolo_head(
        self,
        raw_out: np.ndarray,
        *,
        scale: float,
        pad_left: int,
        pad_top: int,
        orig_w: int,
        orig_h: int,
        confidence_threshold: float,
        iou_threshold: float,
        allowed_classes: set[str] | None,
        max_detections: int = 100,
    ) -> list[DetectionItem]:
        # Standard YOLO11 ONNX shape is [1, 4 + num_classes, num_anchors]
        preds = raw_out[0]
        if preds.shape[0] < preds.shape[1] and preds.shape[0] <= (
            4 + max(80, len(self.class_names))
        ):
            preds = preds.T  # [num_anchors, 4 + C]

        xywh = preds[:, :4]
        scores_mat = preds[:, 4:]
        cls_ids = np.argmax(scores_mat, axis=1)
        confs = scores_mat[np.arange(len(scores_mat)), cls_ids]

        mask = confs >= confidence_threshold
        xywh = xywh[mask]
        cls_ids = cls_ids[mask]
        confs = confs[mask]
        if len(xywh) == 0:
            return []

        x1 = (xywh[:, 0] - xywh[:, 2] / 2.0 - pad_left) / scale
        y1 = (xywh[:, 1] - xywh[:, 3] / 2.0 - pad_top) / scale
        x2 = (xywh[:, 0] + xywh[:, 2] / 2.0 - pad_left) / scale
        y2 = (xywh[:, 1] + xywh[:, 3] / 2.0 - pad_top) / scale
        boxes = np.stack(
            [
                np.clip(x1, 0.0, float(orig_w)),
                np.clip(y1, 0.0, float(orig_h)),
                np.clip(x2, 0.0, float(orig_w)),
                np.clip(y2, 0.0, float(orig_h)),
            ],
            axis=1,
        )

        keep = nms_boxes_numpy(boxes, confs, iou_threshold)[:max_detections]
        items: list[DetectionItem] = []
        for idx in keep:
            cid = int(cls_ids[idx])
            cname = self.class_names[cid] if cid < len(self.class_names) else f"class_{cid}"
            if allowed_classes and cname not in allowed_classes:
                continue
            bx = boxes[idx]
            items.append(
                self._make_item(
                    cid,
                    cname,
                    float(confs[idx]),
                    float(bx[0]),
                    float(bx[1]),
                    float(bx[2]),
                    float(bx[3]),
                    orig_w,
                    orig_h,
                )
            )
        return items

    @staticmethod
    def _make_item(
        cls_id: int,
        cls_name: str,
        conf: float,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        orig_w: int,
        orig_h: int,
    ) -> DetectionItem:
        return DetectionItem(
            class_id=cls_id,
            class_name=cls_name,
            confidence=round(min(1.0, max(0.0, conf)), 4),
            bbox_px=BoundingBoxXYXY(
                x1=round(x1, 2),
                y1=round(y1, 2),
                x2=round(x2, 2),
                y2=round(y2, 2),
            ),
            bbox_norm=BoundingBoxXYXY(
                x1=round(x1 / orig_w, 5),
                y1=round(y1 / orig_h, 5),
                x2=round(x2 / orig_w, 5),
                y2=round(y2 / orig_h, 5),
            ),
        )
