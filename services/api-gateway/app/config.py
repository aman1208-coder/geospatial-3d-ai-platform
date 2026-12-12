"""Validated configuration for the API Gateway (Phase 1 + Phase 2 3DGS)."""

from functools import lru_cache
from typing import Literal

from pydantic import model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

_PLACEHOLDER_PREFIXES = ("replace_with_", "changeme_", "minioadmin_")


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=("../../.env", ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    environment: Literal["development", "staging", "production", "test"] = "development"
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    api_gateway_port: int = 8000
    cors_origins: str = "http://localhost:3000"

    # PostgreSQL + PostGIS (Authoritative Source of Truth)
    database_url: str = "postgresql+asyncpg://geo_admin:changeme_local_postgis_pwd@localhost:5432/geospatial_platform"
    db_pool_size: int = 10
    db_max_overflow: int = 20
    db_connect_timeout_seconds: float = 5.0

    # Elasticsearch (Search & Geo Indexing)
    elasticsearch_host: str = "http://localhost:9200"
    elasticsearch_user: str | None = None
    elasticsearch_password: str | None = None
    elasticsearch_index_prefix: str = "geo_platform"
    elasticsearch_timeout_seconds: float = 5.0

    # Redis (TTL Cache, Rate Limits, WS Tickets, Pub/Sub & Queue)
    redis_url: str = "redis://localhost:6379/0"
    arq_redis_url: str = "redis://localhost:6379/3"
    redis_socket_timeout_seconds: float = 2.0
    cache_default_ttl_seconds: int = 120
    cache_search_ttl_seconds: int = 60
    cache_route_ttl_seconds: int = 300

    # S3 / MinIO Object Storage & CDN Delivery (Phase 2)
    s3_endpoint_url: str = "http://localhost:9000"
    s3_public_endpoint_url: str | None = None
    s3_access_key_id: str = "minioadmin_placeholder"
    s3_secret_access_key: str = "minioadmin_secret_placeholder"
    s3_region: str = "us-east-1"
    s3_use_ssl: bool = False
    s3_bucket_raw_imagery: str = "raw-imagery"
    s3_bucket_3dgs_assets: str = "3dgs-assets"
    s3_signed_url_ttl_seconds: int = 300
    cdn_public_base_url: str | None = None

    # Upload Validation, Quotas & 3DGS Job Lifecycle Limits (Phase 2)
    upload_max_bytes: int = 250 * 1024 * 1024  # 250 MiB
    archive_max_uncompressed_bytes: int = 1024 * 1024 * 1024  # 1 GiB
    archive_max_compression_ratio: float = 50.0
    archive_min_images: int = 3
    archive_max_files: int = 1000
    upload_rate_limit_per_hour: int = 10
    max_concurrent_jobs_per_user: int = 2
    job_default_max_retries: int = 2
    job_default_timeout_seconds: int = 3600
    ws_ticket_ttl_seconds: int = 60

    # JWT & RBAC Security
    jwt_secret_key: str = "replace_with_256bit_hex_secret_in_local_env_0000000000000000"
    jwt_refresh_secret_key: str = "replace_with_256bit_refresh_secret_in_local_env_000000000000"
    jwt_algorithm: str = "HS256"
    jwt_access_token_expire_minutes: int = 30
    jwt_refresh_token_expire_days: int = 7

    # Routing Engine (OSRM + Explicit Local Dev Mock Fallback)
    routing_provider: Literal["osrm", "mock"] = "osrm"
    osrm_base_url: str = "http://localhost:5001"
    osrm_timeout_seconds: float = 5.0
    routing_allow_dev_mock: bool = True

    # Phase 3 Computer Vision Worker Pool (Decoupled HTTP Inference Cluster)
    inference_cv_upstreams: str = "http://localhost:8001"
    inference_cv_timeout_seconds: float = 15.0
    vision_max_image_bytes: int = 15 * 1024 * 1024  # 15 MiB
    vision_rate_limit_per_minute: int = 60

    # Phase 4 Predictive Smart Routing Service (Decoupled ML Microservice)
    ml_routing_url: str = "http://localhost:8002"
    ml_routing_timeout_seconds: float = 4.0

    # Phase 5 MCP Agent (additive proxy target; caller JWT is forwarded, never replaced)
    mcp_agent_url: str = "http://localhost:8003"
    mcp_agent_timeout_seconds: float = 40.0

    # Circuit Breaker Thresholds
    circuit_breaker_failure_threshold: int = 3
    circuit_breaker_recovery_seconds: float = 30.0

    @property
    def cors_origin_list(self) -> list[str]:
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]

    @property
    def cv_upstream_list(self) -> list[str]:
        urls = [u.strip().rstrip("/") for u in self.inference_cv_upstreams.split(",") if u.strip()]
        return urls or ["http://localhost:8001"]

    @property
    def features_index_alias(self) -> str:
        return f"{self.elasticsearch_index_prefix}_features"

    @model_validator(mode="after")
    def validate_production_security(self) -> "Settings":
        if self.environment in ("staging", "production"):
            for field_name, secret_val in (
                ("JWT_SECRET_KEY", self.jwt_secret_key),
                ("JWT_REFRESH_SECRET_KEY", self.jwt_refresh_secret_key),
            ):
                if len(secret_val) < 32 or secret_val.startswith(_PLACEHOLDER_PREFIXES):
                    raise ValueError(
                        f"{field_name} must be a non-placeholder secret of at least 32 characters "
                        f"in {self.environment} environment."
                    )
            if self.jwt_secret_key == self.jwt_refresh_secret_key:
                raise ValueError(
                    "JWT_SECRET_KEY and JWT_REFRESH_SECRET_KEY must differ in staging/production."
                )
            if self.s3_access_key_id.startswith(_PLACEHOLDER_PREFIXES) or (
                self.s3_secret_access_key.startswith(_PLACEHOLDER_PREFIXES)
            ):
                raise ValueError(
                    "S3 credentials cannot use local placeholder values in staging/production."
                )
            if self.routing_allow_dev_mock or self.routing_provider == "mock":
                raise ValueError(
                    "Mock routing adapter cannot be enabled in staging/production environments."
                )
        return self


@lru_cache
def get_settings() -> Settings:
    return Settings()


settings = get_settings()
