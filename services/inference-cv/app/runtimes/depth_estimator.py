"""Depth Anything V2 Small monocular depth runtime (Apache-2.0; ONNX / local HF / synthetic dev)."""

import base64
import hashlib
import io
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import onnxruntime as ort
import torch
import torch.nn.functional as F
from PIL import Image

from app.config import settings
from app.core.exceptions import ModelNotReadyError
from app.runtimes.base import normalize_imagenet_chw, sha256_file
from app.schemas.vision import DepthStatistics


class DepthEstimator:
    task = "depth"
    license_name = "Apache-2.0 (Depth Anything V2 Small; see docs/model-cards/depth-estimation.md)"
    input_size = (518, 518)

    def __init__(
        self,
        *,
        model_cache_dir: str | None = None,
        allow_synthetic: bool | None = None,
    ) -> None:
        self.model_id = settings.depth_model_id
        self.model_version = settings.depth_model_version
        self.preprocessing_config: dict[str, Any] = {
            "resize": list(self.input_size),
            "normalization": "imagenet_rgb",
            "grid_output": [16, 16],
        }
        self._cache_dir = Path(model_cache_dir or settings.model_cache_dir)
        self._allow_synthetic = (
            settings.allow_synthetic_weights_fallback
            if allow_synthetic is None
            else allow_synthetic
        )

        self._ort_session: ort.InferenceSession | None = None
        self._hf_model: Any | None = None
        self._synthetic_net: torch.nn.Sequential | None = None

        self.weights_source = "uninitialized"
        self.weights_sha256 = "none"
        self.backend: str = "onnxruntime"
        self.device: str = settings.compute_device
        self.is_mock: bool = False
        self.ready: bool = False

        self._load_weights()

    def _load_weights(self) -> None:
        onnx_path = self._cache_dir / settings.depth_onnx_filename
        local_hf_dir = self._cache_dir / "depth_anything_v2"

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
            from transformers import AutoModelForDepthEstimation

            model = AutoModelForDepthEstimation.from_pretrained(
                str(local_hf_dir), local_files_only=True
            )
            model.to(self.device)
            model.eval()
            self._hf_model = model
            self.weights_sha256 = sha256_file(local_hf_dir / "config.json")
            self.weights_source = "pytorch_local"
            self.backend = "pytorch"
            self.is_mock = False
            self.ready = True
            return

        if self._allow_synthetic:
            gen = torch.Generator().manual_seed(3303)
            c1 = torch.nn.Conv2d(3, 8, kernel_size=5, stride=4, padding=2)
            c2 = torch.nn.Conv2d(8, 1, kernel_size=3, padding=1)
            with torch.no_grad():
                c1.weight.normal_(0.0, 0.25, generator=gen)
                c2.weight.normal_(0.0, 0.25, generator=gen)
                if c1.bias is not None:
                    c1.bias.zero_()
                if c2.bias is not None:
                    c2.bias.fill_(1.0)
            net = torch.nn.Sequential(c1, torch.nn.GELU(), c2, torch.nn.Softplus())
            net.eval()
            self._synthetic_net = net
            self.weights_sha256 = hashlib.sha256(c1.weight.detach().numpy().tobytes()).hexdigest()
            self.weights_source = "synthetic_untrained_dev"
            self.backend = "pytorch"
            self.device = "cpu"
            self.is_mock = True
            self.ready = True
            return

        raise ModelNotReadyError(
            f"Depth model weights not found in '{self._cache_dir}' and synthetic fallback disabled."
        )

    def estimate(
        self, rgb: np.ndarray, *, include_preview_png: bool = False
    ) -> tuple[DepthStatistics, list[list[float]], str | None]:
        if not self.ready:
            raise ModelNotReadyError("Depth estimator runtime is not initialized.")

        orig_h, orig_w = rgb.shape[:2]
        chw = normalize_imagenet_chw(rgb, self.input_size)

        if self._ort_session is not None:
            inp_name = self._ort_session.get_inputs()[0].name
            pred_np = self._ort_session.run(None, {inp_name: chw})[0]
            depth_t = torch.from_numpy(pred_np)
            if depth_t.ndim == 3:
                depth_t = depth_t.unsqueeze(1)
        elif self._hf_model is not None:
            with torch.no_grad():
                pixel_values = torch.from_numpy(chw).to(self.device)
                pred = self._hf_model(pixel_values=pixel_values).predicted_depth.cpu()
                depth_t = pred.unsqueeze(1)
        else:
            assert self._synthetic_net is not None
            with torch.no_grad():
                depth_t = self._synthetic_net(torch.from_numpy(chw))

        full_depth = (
            F.interpolate(depth_t, size=(orig_h, orig_w), mode="bilinear", align_corners=False)[
                0, 0
            ]
            .numpy()
            .astype(np.float32)
        )
        full_depth = np.maximum(0.0, full_depth)

        stats = DepthStatistics(
            min_depth=round(float(np.min(full_depth)), 4),
            max_depth=round(float(np.max(full_depth)), 4),
            mean_depth=round(float(np.mean(full_depth)), 4),
            median_depth=round(float(np.median(full_depth)), 4),
            p95_depth=round(float(np.percentile(full_depth, 95)), 4),
            unit="relative_inverse_depth",
        )

        grid_arr = cv2.resize(full_depth, (16, 16), interpolation=cv2.INTER_AREA)
        grid = [[round(float(v), 4) for v in row] for row in grid_arr.tolist()]

        preview_b64: str | None = None
        if include_preview_png:
            denom = max(1e-6, float(np.max(full_depth) - np.min(full_depth)))
            norm_u8 = np.clip(
                ((full_depth - float(np.min(full_depth))) / denom) * 255.0, 0, 255
            ).astype(np.uint8)
            colored = cv2.applyColorMap(norm_u8, cv2.COLORMAP_INFERNO)
            colored_rgb = cv2.cvtColor(colored, cv2.COLOR_BGR2RGB)
            buf = io.BytesIO()
            Image.fromarray(colored_rgb).save(buf, format="PNG")
            preview_b64 = base64.b64encode(buf.getvalue()).decode("ascii")

        return stats, grid, preview_b64
