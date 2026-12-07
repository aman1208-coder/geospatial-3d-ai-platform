"""Configuration scaffold for 3DGS worker service."""

from pydantic_settings import BaseSettings, SettingsConfigDict


class WorkerSettingsConfig(BaseSettings):
    model_config = SettingsConfigDict(env_file="../../.env", extra="ignore")

    celery_broker_url: str = "redis://localhost:6379/1"
    celery_result_backend: str = "redis://localhost:6379/2"
    arq_redis_url: str = "redis://localhost:6379/3"
    s3_endpoint_url: str = "http://localhost:9000"
    s3_access_key_id: str = "minioadmin_placeholder"
    s3_secret_access_key: str = "minioadmin_secret_placeholder"
    s3_region: str = "us-east-1"
    s3_bucket_3dgs_assets: str = "3dgs-assets"


settings = WorkerSettingsConfig()
