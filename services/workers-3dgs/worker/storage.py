"""S3 / MinIO boto3 client factory scaffold (no domain upload/download logic)."""

from typing import Any

import boto3

from worker.config import settings


def create_s3_client() -> Any:
    return boto3.client(
        "s3",
        endpoint_url=settings.s3_endpoint_url,
        aws_access_key_id=settings.s3_access_key_id,
        aws_secret_access_key=settings.s3_secret_access_key,
        region_name=settings.s3_region,
    )
