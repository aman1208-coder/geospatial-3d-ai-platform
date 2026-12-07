"""Strict Pydantic v2 request/response contracts for YOLO, SegFormer, and Depth Estimation."""

from typing import Any, Literal

from pydantic import BaseModel, Field

CVTaskLiteral = Literal["detect", "segment", "depth"]


class ModelTrace(BaseModel):
    task: CVTaskLiteral
    model_id: str
    model_version: str
    weights_sha256: str
    weights_source: str  # "onnx_local" | "pytorch_local" | "synthetic_untrained_dev"
    license: str
    backend: Literal["onnxruntime", "pytorch"]
    device: str
    preprocessing_hash: str
    is_mock: bool
    cached: bool = False
    inference_ms: float = Field(..., ge=0.0)


class BoundingBoxXYXY(BaseModel):
    x1: float
    y1: float
    x2: float
    y2: float


class DetectionItem(BaseModel):
    class_id: int = Field(..., ge=0)
    class_name: str
    confidence: float = Field(..., ge=0.0, le=1.0)
    bbox_px: BoundingBoxXYXY
    bbox_norm: BoundingBoxXYXY


class DetectionResponse(BaseModel):
    image_width: int
    image_height: int
    input_sha256: str
    confidence_threshold: float
    iou_threshold: float
    count: int
    detections: list[DetectionItem]
    model_trace: ModelTrace
    warning: str | None = None


class SegmentationClassSummary(BaseModel):
    class_id: int
    class_name: str
    pixel_count: int
    area_ratio: float = Field(..., ge=0.0, le=1.0)


class SegmentationResponse(BaseModel):
    image_width: int
    image_height: int
    input_sha256: str
    dominant_class: str
    classes: list[SegmentationClassSummary]
    mask_Downsampled_shape: list[int] = Field(..., alias="mask_downsampled_shape")
    mask_downsampled: list[list[int]]
    model_trace: ModelTrace
    warning: str | None = None

    model_config = {"populate_by_name": True}


class DepthStatistics(BaseModel):
    min_depth: float
    max_depth: float
    mean_depth: float
    median_depth: float
    p95_depth: float
    unit: Literal["relative_inverse_depth", "meters"] = "relative_inverse_depth"


class DepthEstimationResponse(BaseModel):
    image_width: int
    image_height: int
    input_sha256: str
    stats: DepthStatistics
    grid_shape: list[int]
    depth_grid: list[list[float]]
    preview_png_base64: str | None = None
    model_trace: ModelTrace
    warning: str | None = None


class LoadedModelCardSummary(BaseModel):
    task: CVTaskLiteral
    model_id: str
    model_version: str
    weights_sha256: str
    weights_source: str
    license: str
    backend: str
    device: str
    ready: bool
    is_mock: bool
    preprocessing_config: dict[str, Any]
    target_classes: list[str]


class ModelsCatalogResponse(BaseModel):
    worker_instance_id: str
    models: list[LoadedModelCardSummary]
