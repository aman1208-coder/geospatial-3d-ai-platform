"""Validated configuration for the isolated Phase 3 Computer Vision inference service."""

import socket
from pathlib import Path
from typing import Literal

from pydantic import model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class InferenceCVSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=("../../.env", ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    environment: Literal["development", "staging", "production", "test"] = "development"
    worker_instance_id: str = f"cv-worker-{socket.gethostname()}"
    inference_cv_port: int = 8001

    # Compute & ONNX/PyTorch Execution
    compute_device: Literal["cpu", "cuda"] = "cpu"
    onnx_execution_provider: Literal["CPUExecutionProvider", "CUDAExecutionProvider"] = (
        "CPUExecutionProvider"
    )
    model_cache_dir: str = "/tmp/model-cache"
    classes_config_path: str = str(
        Path(__file__).resolve().parent.parent / "configs" / "classes.example.json"
    )

    # Zero auto-downloads by default; synthetic fallback allowed ONLY in dev/test
    allow_synthetic_weights_fallback: bool = True

    # Confirmed Checkpoint Identifiers & Versions
    yolo_model_id: str = "yolo11n"
    yolo_model_version: str = "yolo11n-ultralytics-8.3.40"
    yolo_onnx_filename: str = "yolo11n.onnx"
    yolo_pt_filename: str = "yolo11n.pt"

    segformer_model_id: str = "nvidia/segformer-b0-finetuned-ade-512-512"
    segformer_model_version: str = "segformer-b0-ade-512-v1.0"
    segformer_onnx_filename: str = "segformer_b0.onnx"

    depth_model_id: str = "depth-anything/Depth-Anything-V2-Small-hf"
    depth_model_version: str = "depth-anything-v2-small-v1.0"
    depth_onnx_filename: str = "depth_anything_v2_small.onnx"

    # Input Validation Limits
    max_image_bytes: int = 15 * 1024 * 1024  # 15 MiB
    min_image_dim: int = 32
    max_image_dim: int = 4096
    max_image_pixels: int = 16_777_216  # 4096 x 4096

    # Version-Aware Inference Cache
    redis_url: str | None = "redis://localhost:6379/0"
    redis_socket_timeout_seconds: float = 1.5
    inference_cache_ttl_seconds: int = 600
    local_lru_max_entries: int = 128

    @model_validator(mode="after")
    def validate_production_weights_policy(self) -> "InferenceCVSettings":
        if self.environment in ("staging", "production") and (
            self.allow_synthetic_weights_fallback
        ):
            raise ValueError(
                "allow_synthetic_weights_fallback must be False in staging/production."
            )
        return self


settings = InferenceCVSettings()
