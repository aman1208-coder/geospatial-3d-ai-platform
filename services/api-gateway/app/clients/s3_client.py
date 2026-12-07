"""Configurable S3 / MinIO object storage adapter with private presigned URLs and CDN rules."""

import asyncio
from dataclasses import dataclass
from typing import Any, Protocol

import boto3
from botocore.config import Config as BotoConfig
from botocore.exceptions import BotoCoreError, ClientError

from app.config import settings
from app.core.circuit_breaker import CircuitBreaker

S3_TRIP_EXCEPTIONS: tuple[type[BaseException], ...] = (
    OSError,
    TimeoutError,
    BotoCoreError,
    ClientError,
)


@dataclass(frozen=True)
class SignedAssetDelivery:
    url: str
    expires_in_seconds: int | None
    cache_control: str
    delivery_mode: str  # "presigned_private" | "cdn_public" | "presigned_public"


class ObjectStorageAdapterProtocol(Protocol):
    async def put_bytes(
        self,
        *,
        bucket: str,
        key: str,
        data: bytes,
        content_type: str,
        metadata: dict[str, str] | None = None,
        is_public: bool = False,
    ) -> None: ...

    async def delete_object(self, *, bucket: str, key: str) -> None: ...

    async def generate_delivery_url(
        self,
        *,
        bucket: str,
        key: str,
        filename: str,
        sha256: str,
        is_public: bool,
    ) -> SignedAssetDelivery: ...


class S3CompatibleStorageAdapter:
    """S3v4 storage adapter supporting MinIO locally and S3/R2 in cloud deployments."""

    def __init__(
        self,
        *,
        s3_client: Any | None = None,
        presign_client: Any | None = None,
        cdn_public_base_url: str | None = None,
        signed_url_ttl_seconds: int | None = None,
    ) -> None:
        boto_cfg = BotoConfig(
            signature_version="s3v4",
            s3={"addressing_style": "path"},
            connect_timeout=5,
            read_timeout=30,
            retries={"max_attempts": 2},
        )
        self._s3 = s3_client or boto3.client(
            "s3",
            endpoint_url=settings.s3_endpoint_url,
            aws_access_key_id=settings.s3_access_key_id,
            aws_secret_access_key=settings.s3_secret_access_key,
            region_name=settings.s3_region,
            use_ssl=settings.s3_use_ssl,
            config=boto_cfg,
        )
        public_ep = settings.s3_public_endpoint_url or settings.s3_endpoint_url
        self._presign_s3 = presign_client or (
            self._s3
            if public_ep == settings.s3_endpoint_url
            else boto3.client(
                "s3",
                endpoint_url=public_ep,
                aws_access_key_id=settings.s3_access_key_id,
                aws_secret_access_key=settings.s3_secret_access_key,
                region_name=settings.s3_region,
                use_ssl=public_ep.startswith("https://"),
                config=boto_cfg,
            )
        )
        self._cdn_base = (
            cdn_public_base_url if cdn_public_base_url is not None else settings.cdn_public_base_url
        )
        self._signed_ttl = (
            settings.s3_signed_url_ttl_seconds
            if signed_url_ttl_seconds is None
            else signed_url_ttl_seconds
        )
        self.breaker = CircuitBreaker(
            service_name="object_storage",
            failure_threshold=settings.circuit_breaker_failure_threshold,
            recovery_seconds=settings.circuit_breaker_recovery_seconds,
        )
        self._ensured_buckets: set[str] = set()

    def _ensure_bucket_sync(self, bucket: str) -> None:
        if bucket in self._ensured_buckets:
            return
        try:
            self._s3.head_bucket(Bucket=bucket)
        except ClientError as exc:
            err_code = str(exc.response.get("Error", {}).get("Code", ""))
            if err_code in ("404", "NoSuchBucket"):
                self._s3.create_bucket(Bucket=bucket)
            else:
                raise
        self._ensured_buckets.add(bucket)

    async def put_bytes(
        self,
        *,
        bucket: str,
        key: str,
        data: bytes,
        content_type: str,
        metadata: dict[str, str] | None = None,
        is_public: bool = False,
    ) -> None:
        cache_control = "public, max-age=31536000, immutable" if is_public else "private, no-store"

        def _upload() -> None:
            self._ensure_bucket_sync(bucket)
            self._s3.put_object(
                Bucket=bucket,
                Key=key,
                Body=data,
                ContentType=content_type,
                CacheControl=cache_control,
                Metadata=metadata or {},
            )

        await self.breaker.call(
            lambda: asyncio.to_thread(_upload),
            trip_exceptions=S3_TRIP_EXCEPTIONS,
        )

    async def delete_object(self, *, bucket: str, key: str) -> None:
        def _delete() -> None:
            self._s3.delete_object(Bucket=bucket, Key=key)

        await self.breaker.call(
            lambda: asyncio.to_thread(_delete),
            trip_exceptions=S3_TRIP_EXCEPTIONS,
        )

    async def generate_delivery_url(
        self,
        *,
        bucket: str,
        key: str,
        filename: str,
        sha256: str,
        is_public: bool,
    ) -> SignedAssetDelivery:
        if is_public and self._cdn_base:
            base = self._cdn_base.rstrip("/")
            return SignedAssetDelivery(
                url=f"{base}/{key}?v={sha256[:12]}",
                expires_in_seconds=None,
                cache_control="public, max-age=31536000, immutable",
                delivery_mode="cdn_public",
            )

        cache_hdr = "public, max-age=3600" if is_public else "private, no-store"
        ttl = 3600 if is_public else self._signed_ttl

        def _sign() -> str:
            return str(
                self._presign_s3.generate_presigned_url(
                    ClientMethod="get_object",
                    Params={
                        "Bucket": bucket,
                        "Key": key,
                        "ResponseCacheControl": cache_hdr,
                        "ResponseContentDisposition": f'attachment; filename="{filename}"',
                    },
                    ExpiresIn=ttl,
                )
            )

        signed_url = await asyncio.to_thread(_sign)
        return SignedAssetDelivery(
            url=signed_url,
            expires_in_seconds=ttl,
            cache_control=cache_hdr,
            delivery_mode="presigned_public" if is_public else "presigned_private",
        )


s3_storage_adapter = S3CompatibleStorageAdapter()
