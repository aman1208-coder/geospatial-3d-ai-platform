"""Configuration scaffold for ML routing service."""

from pydantic_settings import BaseSettings, SettingsConfigDict


class MLRoutingSettings(BaseSettings):
    model_config = SettingsConfigDict(env_file="../../.env", extra="ignore")

    ml_routing_port: int = 8002
    compute_device: str = "cpu"
    mlflow_tracking_uri: str = "http://localhost:5000"
    redis_url: str = "redis://localhost:6379/0"


settings = MLRoutingSettings()
