"""Per-user Redis upload rate limiter with in-memory fallback when Redis is degraded."""

import time
import uuid

from redis.exceptions import RedisError

from app.clients.redis_client import CacheManager
from app.config import settings
from app.core.exceptions import RateLimitExceededError


class UploadRateLimiter:
    def __init__(
        self,
        cache: CacheManager,
        *,
        hourly_limit: int | None = None,
    ) -> None:
        self._cache = cache
        self._hourly_limit = (
            settings.upload_rate_limit_per_hour if hourly_limit is None else hourly_limit
        )
        # In-memory fallback bucket: (user_id, hour_epoch) -> count
        self._local_counters: dict[tuple[str, int], int] = {}

    async def check_and_increment(self, user_id: uuid.UUID) -> None:
        now = int(time.time())
        hour_bucket = now // 3600
        retry_after = max(1, (hour_bucket + 1) * 3600 - now)
        redis_key = f"geo:rl:3dgs:upload:{user_id}:{hour_bucket}"

        if self._cache.breaker.state != "open":
            try:
                count = int(await self._cache.client.incr(redis_key))
                if count == 1:
                    await self._cache.client.expire(redis_key, retry_after + 5)
                if count > self._hourly_limit:
                    raise RateLimitExceededError(
                        f"Upload rate limit exceeded ({self._hourly_limit} jobs per hour).",
                        retry_after_seconds=retry_after,
                    )
                return
            except RateLimitExceededError:
                raise
            except (OSError, TimeoutError, RedisError):
                pass

        # Fallback local enforcement so Redis outages never disable upload abuse protection
        stale_keys = [k for k in self._local_counters if k[1] < hour_bucket]
        for k in stale_keys:
            self._local_counters.pop(k, None)

        bucket_key = (str(user_id), hour_bucket)
        current = self._local_counters.get(bucket_key, 0) + 1
        self._local_counters[bucket_key] = current
        if current > self._hourly_limit:
            raise RateLimitExceededError(
                f"Upload rate limit exceeded ({self._hourly_limit} jobs per hour).",
                retry_after_seconds=retry_after,
            )
