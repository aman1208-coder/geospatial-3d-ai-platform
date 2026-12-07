"""Version-aware inference cache keyed by input hash, preprocessing, model version, and params."""

import hashlib
import json
import re
import time
from collections import OrderedDict
from typing import Any

from redis.asyncio import Redis
from redis.exceptions import RedisError

from app.config import settings


def canonical_dict_hash(data: dict[str, Any]) -> str:
    encoded = json.dumps(data, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:16]


def build_inference_cache_key(
    *,
    task: str,
    input_sha256: str,
    preprocessing_config: dict[str, Any],
    model_id: str,
    model_version: str,
    weights_sha256: str,
    params: dict[str, Any],
) -> tuple[str, str]:
    preproc_hash = canonical_dict_hash(preprocessing_config)
    params_hash = canonical_dict_hash(params)
    safe_model = re.sub(r"[^a-zA-Z0-9_.-]", "_", model_id)
    safe_ver = re.sub(r"[^a-zA-Z0-9_.-]", "_", model_version)
    key = (
        f"cv:cache:v1:{task}:{input_sha256}:{preproc_hash}:"
        f"{safe_model}:{safe_ver}:{weights_sha256[:16]}:{params_hash}"
    )
    return key, preproc_hash


class VersionAwareInferenceCache:
    """Two-tier Redis + bounded local LRU cache guaranteeing model-version isolation."""

    def __init__(
        self,
        *,
        redis_client: Redis | None = None,
        ttl_seconds: int | None = None,
        max_local_entries: int | None = None,
    ) -> None:
        self._redis: Redis | None = redis_client
        if self._redis is None and settings.redis_url:
            self._redis = Redis.from_url(
                settings.redis_url,
                decode_responses=True,
                socket_timeout=settings.redis_socket_timeout_seconds,
                socket_connect_timeout=settings.redis_socket_timeout_seconds,
            )
        self._ttl = settings.inference_cache_ttl_seconds if ttl_seconds is None else ttl_seconds
        self._max_local = (
            settings.local_lru_max_entries if max_local_entries is None else max_local_entries
        )
        self._local: OrderedDict[str, tuple[float, str]] = OrderedDict()
        self.hits = 0
        self.misses = 0

    async def close(self) -> None:
        if self._redis is not None:
            await self._redis.aclose()

    async def get(self, key: str) -> dict[str, Any] | None:
        if self._redis is not None:
            try:
                raw = await self._redis.get(key)
                if raw is not None:
                    self.hits += 1
                    return json.loads(raw)  # type: ignore[no-any-return]
            except (OSError, TimeoutError, RedisError):
                pass

        now = time.monotonic()
        entry = self._local.get(key)
        if entry is not None:
            exp, raw_json = entry
            if exp > now:
                self._local.move_to_end(key)
                self.hits += 1
                return json.loads(raw_json)  # type: ignore[no-any-return]
            self._local.pop(key, None)

        self.misses += 1
        return None

    async def set(self, key: str, payload: dict[str, Any]) -> None:
        if self._ttl <= 0:
            return
        serialized = json.dumps(payload, default=str)

        if self._redis is not None:
            try:
                await self._redis.set(key, serialized, ex=self._ttl)
            except (OSError, TimeoutError, RedisError):
                pass

        self._local[key] = (time.monotonic() + self._ttl, serialized)
        self._local.move_to_end(key)
        while len(self._local) > self._max_local:
            self._local.popitem(last=False)
