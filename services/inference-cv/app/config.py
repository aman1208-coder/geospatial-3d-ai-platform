"""Configuration scaffold for CV inference service."""

from pydantic_settings import BaseSettings, SettingsConfigDict


class InferenceCVSettings(BaseSettings):
    model_config = SettingsConfigDict(env_file="../../.env", extra="ignore")

    inference_cv_port: int = 8001
    compute_device: str = "cpu"
    onnx_execution_provider: str = "CPUExecutionProvider"
    model_cache_dir: str = "/tmp/model-cache"


settings = InferenceCVSettings()
