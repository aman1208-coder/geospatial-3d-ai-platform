"""Async S3 / MinIO storage adapter for workers-3dgs source downloads and asset uploads."""

import asyncio
from typing import Any, Protocol

import boto3
from botocore.config import Config as BotoConfig
from botocore.exceptions import ClientError

from worker.config import settings


def create_s3_client() -> Any:
    boto_cfg = BotoConfig(
        signature_version="s3v4",
        s3={"addressing_style": "path"},
        connect_timeout=5,
        read_timeout=60,
        retries={"max_attempts": 2},
    )
    return boto3.client(
        "s3",
        endpoint_url=settings.s3_endpoint_url,
        aws_access_key_id=settings.s3_access_key_id,
        aws_secret_access_key=settings.s3_secret_access_key,
        region_name=settings.s3_region,
        use_ssl=settings.s3_use_ssl,
        config=boto_cfg,
    )


class WorkerStorageProtocol(Protocol):
    async def get_bytes(self, *, bucket: str, key: str) -> bytes: ...
    async def put_bytes(
        self,
        *,
        bucket: str,
        key: str,
        data: bytes,
        content_type: str,
        metadata: dict[str, str],
        is_public: bool,
    ) -> None: ...


class S3WorkerStorageAdapter:
    def __init__(self, s3_client: Any | None = None) -> None:
        self._s3 = s3_client or create_s3_client()
        self._ensured_buckets: set[str] = set()

    def _ensure_bucket(self, bucket: str) -> None:
        if bucket in self._ensured_buckets:
            return
        try:
            self._s3.head_bucket(Bucket=bucket)
        except ClientError as exc:
            code = str(exc.response.get("Error", {}).get("Code", ""))
            if code in ("404", "NoSuchBucket"):
                self._s3.create_bucket(Bucket=bucket)
            else:
                raise
        self._ensured_buckets.add(bucket)

    async def get_bytes(self, *, bucket: str, key: str) -> bytes:
        def _download() -> bytes:
            resp = self._s3.get_object(Bucket=bucket, Key=key)
            return bytes(resp["Body"].read())

        return await asyncio.to_thread(_download)

    async def put_bytes(
        self,
        *,
        bucket: str,
        key: str,
        data: bytes,
        content_type: str,
        metadata: dict[str, str],
        is_public: bool,
    ) -> None:
        cache_control = "public, max-age=31536000, immutable" if is_public else "private, no-store"

        def _upload() -> None:
            self._ensure_bucket(bucket)
            self._s3.put_object(
                Bucket=bucket,
                Key=key,
                Body=data,
                ContentType=content_type,
                CacheControl=cache_control,
                Metadata=metadata,
            )

        await asyncio.to_thread(_upload)
