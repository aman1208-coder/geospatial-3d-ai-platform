"""SegFormer-B0 semantic segmentation runtime (ONNX / local HuggingFace / labeled synthetic dev)."""

import hashlib
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import onnxruntime as ort
import torch
import torch.nn.functional as F

from app.config import settings
from app.core.exceptions import ModelNotReadyError
from app.runtimes.base import normalize_imagenet_chw, sha256_file
from app.schemas.vision import SegmentationClassSummary


class SegFormerSegmenter:
    task = "segment"
    license_name = (
        "NVIDIA Source Code License (Non-Commercial pretrained ADE20K checkpoint; "
        "see docs/model-cards/segformer-segmentation.md)"
    )
    input_size = (512, 512)

    def __init__(
        self,
        *,
        model_cache_dir: str | None = None,
        class_names: list[str] | None = None,
        allow_synthetic: bool | None = None,
    ) -> None:
        self.model_id = settings.segformer_model_id
        self.model_version = settings.segformer_model_version
        self.class_names = class_names or [
            "background",
            "road",
            "building",
            "vegetation",
            "water",
            "vehicle",
            "bare_ground",
        ]
        self.preprocessing_config: dict[str, Any] = {
            "resize": list(self.input_size),
            "normalization": "imagenet_rgb",
            "downsampled_mask": [32, 32],
        }
        self._cache_dir = Path(model_cache_dir or settings.model_cache_dir)
        self._allow_synthetic = (
            settings.allow_synthetic_weights_fallback
            if allow_synthetic is None
            else allow_synthetic
        )

        self._ort_session: ort.InferenceSession | None = None
        self._hf_model: Any | None = None
        self._synthetic_head: torch.nn.Sequential | None = None

        self.weights_source = "uninitialized"
        self.weights_sha256 = "none"
        self.backend: str = "onnxruntime"
        self.device: str = settings.compute_device
        self.is_mock: bool = False
        self.ready: bool = False

        self._load_weights()

    def _load_weights(self) -> None:
        onnx_path = self._cache_dir / settings.segformer_onnx_filename
        local_hf_dir = self._cache_dir / "segformer"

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

        if (local_hf_dir / "config.json").is_file():
            from transformers import SegformerForSemanticSegmentation

            model = SegformerForSemanticSegmentation.from_pretrained(
                str(local_hf_dir), local_files_only=True
            )
            model.to(self.device)
            model.eval()
            self._hf_model = model
            id2label = getattr(model.config, "id2label", None)
            if isinstance(id2label, dict) and id2label:
                self.class_names = [str(id2label[k]) for k in sorted(id2label.keys(), key=int)]
            self.weights_sha256 = sha256_file(local_hf_dir / "config.json")
            self.weights_source = "pytorch_local"
            self.backend = "pytorch"
            self.is_mock = False
            self.ready = True
            return

        if self._allow_synthetic:
            gen = torch.Generator().manual_seed(2202)
            num_cls = len(self.class_names)
            conv1 = torch.nn.Conv2d(3, 16, kernel_size=7, stride=4, padding=3)
            conv2 = torch.nn.Conv2d(16, num_cls, kernel_size=1)
            with torch.no_grad():
                conv1.weight.normal_(0.0, 0.2, generator=gen)
                conv2.weight.normal_(0.0, 0.2, generator=gen)
                if conv1.bias is not None:
                    conv1.bias.zero_()
                if conv2.bias is not None:
                    conv2.bias.zero_()
            net = torch.nn.Sequential(conv1, torch.nn.ReLU(), conv2)
            net.eval()
            self._synthetic_head = net
            h = hashlib.sha256(conv1.weight.detach().numpy().tobytes()).hexdigest()
            self.weights_sha256 = h
            self.weights_source = "synthetic_untrained_dev"
            self.backend = "pytorch"
            self.device = "cpu"
            self.is_mock = True
            self.ready = True
            return

        raise ModelNotReadyError(
            f"SegFormer weights not found in '{self._cache_dir}' and synthetic fallback disabled."
        )

    def segment(
        self, rgb: np.ndarray
    ) -> tuple[str, list[SegmentationClassSummary], list[list[int]]]:
        if not self.ready:
            raise ModelNotReadyError("SegFormer runtime is not initialized.")

        orig_h, orig_w = rgb.shape[:2]
        chw = normalize_imagenet_chw(rgb, self.input_size)

        if self._ort_session is not None:
            inp_name = self._ort_session.get_inputs()[0].name
            logits_np = self._ort_session.run(None, {inp_name: chw})[0]
            logits = torch.from_numpy(logits_np)
        elif self._hf_model is not None:
            with torch.no_grad():
                pixel_values = torch.from_numpy(chw).to(self.device)
                logits = self._hf_model(pixel_values=pixel_values).logits.cpu()
        else:
            assert self._synthetic_head is not None
            with torch.no_grad():
                logits = self._synthetic_head(torch.from_numpy(chw))

        upsampled = F.interpolate(
            logits, size=(orig_h, orig_w), mode="bilinear", align_corners=False
        )
        mask_full = torch.argmax(upsampled, dim=1)[0].numpy().astype(np.int32)

        total_pixels = int(orig_h * orig_w)
        unique_ids, counts = np.unique(mask_full, return_counts=True)
        summaries: list[SegmentationClassSummary] = []
        for cid, px_cnt in sorted(
            zip(unique_ids.tolist(), counts.tolist(), strict=False),
            key=lambda pair: pair[1],
            reverse=True,
        ):
            cname = self.class_names[cid] if cid < len(self.class_names) else f"class_{cid}"
            summaries.append(
                SegmentationClassSummary(
                    class_id=int(cid),
                    class_name=cname,
                    pixel_count=int(px_cnt),
                    area_ratio=round(float(px_cnt) / total_pixels, 5),
                )
            )

        dominant = summaries[0].class_name if summaries else "unknown"
        small_mask = cv2.resize(
            mask_full.astype(np.uint8), (32, 32), interpolation=cv2.INTER_NEAREST
        )
        return dominant, summaries, small_mask.astype(int).tolist()
