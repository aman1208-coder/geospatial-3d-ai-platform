"""Validated configuration for the Phase 4 Predictive Intelligence & Smart Routing service."""

from pathlib import Path
from typing import Literal

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class MLRoutingSettings(BaseSettings):
    model_config = SettingsConfigDict(env_file="../../.env", extra="ignore")

    environment: Literal["development", "test", "staging", "production"] = "development"
    log_level: str = "INFO"
    ml_routing_port: int = 8002
    compute_device: str = "cpu"
    random_seed: int = 42

    # Storage, Cache & MLflow Registry
    redis_url: str = "redis://localhost:6379/0"
    mlflow_tracking_uri: str = "http://localhost:5000"
    mlflow_enabled: bool = False
    mlflow_experiment_name: str = "phase4-predictive-smart-routing"
    model_registry_dir: Path = Path("./artifacts/registry")
    ml_dataset_path: str = ""
    allow_synthetic_sample_pipeline: bool = True

    # Time-series Horizon, Granularity & Staleness Rules
    bucket_minutes: int = Field(default=5, ge=1, le=60)
    horizon_minutes: int = Field(default=15, ge=5, le=180)
    lookback_steps: int = Field(default=12, ge=3, le=96)
    prediction_staleness_ttl_seconds: int = Field(default=900, ge=60, le=7200)

    # Scheduled Jobs & Controlled Resource Limits
    enable_background_scheduler: bool = False
    batch_predict_interval_seconds: int = Field(default=300, ge=30, le=3600)
    retrain_interval_seconds: int = Field(default=86400, ge=600)
    ml_max_concurrent_jobs: int = Field(default=1, ge=1, le=8)
    ml_max_queue_depth: int = Field(default=16, ge=1, le=256)
    ml_cpu_threads: int = Field(default=2, ge=1, le=16)

    # Promotion CI Gate & Monitoring Thresholds
    gate_min_relative_rmse_improvement: float = Field(default=0.01, ge=0.0, le=0.9)
    gate_max_single_predict_ms: float = Field(default=250.0, gt=1.0)
    drift_psi_warning_threshold: float = Field(default=0.10, gt=0.0)
    drift_psi_critical_threshold: float = Field(default=0.25, gt=0.0)

    # Smart Routing Objective Parameters
    smart_routing_risk_weight: float = Field(default=0.35, ge=0.0, le=5.0)
    smart_routing_min_segment_coverage: float = Field(default=0.50, ge=0.0, le=1.0)
    smart_routing_corridor_buffer_meters: float = Field(default=250.0, ge=10.0, le=5000.0)

    @property
    def horizon_steps(self) -> int:
        return max(1, self.horizon_minutes // self.bucket_minutes)

    @model_validator(mode="after")
    def validate_production_guards(self) -> "MLRoutingSettings":
        if self.horizon_minutes % self.bucket_minutes != 0:
            raise ValueError(
                f"horizon_minutes ({self.horizon_minutes}) must be an integer multiple "
                f"of bucket_minutes ({self.bucket_minutes})."
            )
        if self.environment in ("staging", "production") and self.allow_synthetic_sample_pipeline:
            raise ValueError(
                "ALLOW_SYNTHETIC_SAMPLE_PIPELINE must be False in staging/production; "
                "supply permitted real road-segment telemetry via ML_DATASET_PATH."
            )
        return self


settings = MLRoutingSettings()
