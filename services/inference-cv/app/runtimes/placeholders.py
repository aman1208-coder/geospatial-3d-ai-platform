"""PyTorch and ONNX Runtime placeholders for YOLO, SegFormer, and Depth Estimation.

No model weights or inference business logic are loaded at scaffold stage.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class RuntimePlaceholderSpec:
    task: str
    backend: str
    device: str
    loaded: bool = False


YOLO_RUNTIME_PLACEHOLDER = RuntimePlaceholderSpec(
    task="object-detection-yolo",
    backend="onnxruntime/pytorch",
    device="cpu",
)

SEGFORMER_RUNTIME_PLACEHOLDER = RuntimePlaceholderSpec(
    task="semantic-segmentation-segformer",
    backend="onnxruntime/pytorch",
    device="cpu",
)

DEPTH_RUNTIME_PLACEHOLDER = RuntimePlaceholderSpec(
    task="monocular-depth-estimation",
    backend="onnxruntime/pytorch",
    device="cpu",
)
