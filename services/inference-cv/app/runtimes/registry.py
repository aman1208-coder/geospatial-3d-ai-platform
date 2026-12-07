"""Centralized model registry managing YOLO, SegFormer, and Depth runtimes."""

from app.config import settings
from app.runtimes.base import load_class_taxonomy
from app.runtimes.depth_estimator import DepthEstimator
from app.runtimes.segformer_segmenter import SegFormerSegmenter
from app.runtimes.yolo_detector import YOLOObjectDetector
from app.schemas.vision import LoadedModelCardSummary, ModelsCatalogResponse


class VisionModelRegistry:
    def __init__(
        self,
        *,
        model_cache_dir: str | None = None,
        allow_synthetic: bool | None = None,
    ) -> None:
        taxonomy = load_class_taxonomy(settings.classes_config_path)
        self.yolo = YOLOObjectDetector(
            model_cache_dir=model_cache_dir,
            class_names=taxonomy["detection_classes"],
            allow_synthetic=allow_synthetic,
        )
        self.segformer = SegFormerSegmenter(
            model_cache_dir=model_cache_dir,
            class_names=taxonomy["segmentation_classes"],
            allow_synthetic=allow_synthetic,
        )
        self.depth = DepthEstimator(
            model_cache_dir=model_cache_dir,
            allow_synthetic=allow_synthetic,
        )

    @property
    def all_ready(self) -> bool:
        return self.yolo.ready and self.segformer.ready and self.depth.ready

    def catalog(self) -> ModelsCatalogResponse:
        return ModelsCatalogResponse(
            worker_instance_id=settings.worker_instance_id,
            models=[
                LoadedModelCardSummary(
                    task="detect",
                    model_id=self.yolo.model_id,
                    model_version=self.yolo.model_version,
                    weights_sha256=self.yolo.weights_sha256,
                    weights_source=self.yolo.weights_source,
                    license=self.yolo.license_name,
                    backend=self.yolo.backend,
                    device=self.yolo.device,
                    ready=self.yolo.ready,
                    is_mock=self.yolo.is_mock,
                    preprocessing_config=self.yolo.preprocessing_config,
                    target_classes=self.yolo.class_names,
                ),
                LoadedModelCardSummary(
                    task="segment",
                    model_id=self.segformer.model_id,
                    model_version=self.segformer.model_version,
                    weights_sha256=self.segformer.weights_sha256,
                    weights_source=self.segformer.weights_source,
                    license=self.segformer.license_name,
                    backend=self.segformer.backend,
                    device=self.segformer.device,
                    ready=self.segformer.ready,
                    is_mock=self.segformer.is_mock,
                    preprocessing_config=self.segformer.preprocessing_config,
                    target_classes=self.segformer.class_names,
                ),
                LoadedModelCardSummary(
                    task="depth",
                    model_id=self.depth.model_id,
                    model_version=self.depth.model_version,
                    weights_sha256=self.depth.weights_sha256,
                    weights_source=self.depth.weights_source,
                    license=self.depth.license_name,
                    backend=self.depth.backend,
                    device=self.depth.device,
                    ready=self.depth.ready,
                    is_mock=self.depth.is_mock,
                    preprocessing_config=self.depth.preprocessing_config,
                    target_classes=[],
                ),
            ],
        )
