"""Validated configuration for the Phase 2 3D Gaussian Splatting worker service."""

import socket
import tempfile
from pathlib import Path
from typing import Literal

from pydantic import model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class WorkerSettingsConfig(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=("../../.env", ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    environment: Literal["development", "staging", "production", "test"] = "development"
    worker_id: str = f"3dgs-worker-{socket.gethostname()}"

    # Database & Redis
    database_url: str = "postgresql+asyncpg://geo_admin:changeme_local_postgis_pwd@localhost:5432/geospatial_platform"
    redis_url: str = "redis://localhost:6379/0"
    celery_broker_url: str = "redis://localhost:6379/1"
    celery_result_backend: str = "redis://localhost:6379/2"
    arq_redis_url: str = "redis://localhost:6379/3"

    # S3 / MinIO Object Storage
    s3_endpoint_url: str = "http://localhost:9000"
    s3_access_key_id: str = "minioadmin_placeholder"
    s3_secret_access_key: str = "minioadmin_secret_placeholder"
    s3_region: str = "us-east-1"
    s3_use_ssl: bool = False
    s3_bucket_raw_imagery: str = "raw-imagery"
    s3_bucket_3dgs_assets: str = "3dgs-assets"

    # 3DGS Reconstruction Runtime (Nerfstudio splatfacto + gsplat, Apache-2.0)
    reconstruction_engine: Literal["splatfacto", "cpu_mock"] = "splatfacto"
    reconstruction_allow_cpu_mock: bool = True
    splatfacto_max_iterations: int = 15000
    nerfstudio_process_bin: str = "ns-process-data"
    nerfstudio_train_bin: str = "ns-train"
    nerfstudio_export_bin: str = "ns-export"
    work_scratch_dir: str = str(Path(tempfile.gettempdir()) / "geo-3dgs-scratch")
    gpu_heartbeat_interval_seconds: int = 15

    @model_validator(mode="after")
    def check_production_mock_guard(self) -> "WorkerSettingsConfig":
        if self.environment in ("staging", "production") and (
            self.reconstruction_engine == "cpu_mock" or self.reconstruction_allow_cpu_mock
        ):
            raise ValueError(
                "CPU mock reconstruction engine cannot be enabled in staging/production."
            )
        return self


settings = WorkerSettingsConfig()
