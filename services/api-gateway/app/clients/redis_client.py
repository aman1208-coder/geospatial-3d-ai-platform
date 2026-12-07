"""Namespaced Redis cache client with per-user isolation, O(1) invalidation, and token blocklist."""

import hashlib
import json
import logging
import secrets
import time
import uuid
from typing import Any

from redis.asyncio import Redis
from redis.exceptions import RedisError

from app.config import settings
from app.core.circuit_breaker import CircuitBreaker

logger = logging.getLogger(__name__)

REDIS_TRIP_EXCEPTIONS: tuple[type[BaseException], ...] = (OSError, TimeoutError, RedisError)


def _canonical_hash(params: dict[str, Any]) -> str:
    serialized = json.dumps(params, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()[:32]


class CacheManager:
    """Enforces strict separation between public (`pub:*`) and user-private (`usr:{id}:*`) keys."""

    def __init__(self, redis_client: Redis | None = None) -> None:
        self._redis: Redis = redis_client or Redis.from_url(
            settings.redis_url,
            decode_responses=True,
            socket_timeout=settings.redis_socket_timeout_seconds,
            socket_connect_timeout=settings.redis_socket_timeout_seconds,
        )
        self.breaker = CircuitBreaker(
            service_name="redis",
            failure_threshold=settings.circuit_breaker_failure_threshold,
            recovery_seconds=settings.circuit_breaker_recovery_seconds,
        )
        # In-process defense-in-depth fallback for revoked token JTIs -> expiry epoch
        self._local_revoked_jtis: dict[str, float] = {}
        # Single-use WebSocket tickets fallback: ticket -> (user_id, expiry_monotonic)
        self._local_ws_tickets: dict[str, tuple[uuid.UUID, float]] = {}

    @property
    def client(self) -> Redis:
        return self._redis

    async def close(self) -> None:
        await self._redis.aclose()

    async def ping_strict(self) -> bool:
        async def _ping() -> bool:
            return bool(await self._redis.ping())

        return await self.breaker.call(_ping, trip_exceptions=REDIS_TRIP_EXCEPTIONS)

    async def get_namespace_version(self, scope_key: str) -> int:
        if self.breaker.state == "open":
            return 1
        try:
            raw = await self._redis.get(f"geo:ver:{scope_key}")
            await self.breaker.record_success()
            return int(raw) if raw is not None else 0
        except REDIS_TRIP_EXCEPTIONS as exc:
            await self.breaker.record_failure(exc)
            logger.warning(
                "Redis unavailable while reading version '%s'; bypassing cache.", scope_key
            )
            return 0

    async def bump_public_namespace(self, namespace: str) -> None:
        if self.breaker.state == "open":
            return
        try:
            await self._redis.incr(f"geo:ver:pub:{namespace}")
            await self.breaker.record_success()
        except REDIS_TRIP_EXCEPTIONS as exc:
            await self.breaker.record_failure(exc)
            logger.warning("Redis unavailable while invalidating public namespace '%s'.", namespace)

    async def bump_user_namespace(self, user_id: uuid.UUID, namespace: str) -> None:
        if self.breaker.state == "open":
            return
        try:
            await self._redis.incr(f"geo:ver:usr:{user_id}:{namespace}")
            await self.breaker.record_success()
        except REDIS_TRIP_EXCEPTIONS as exc:
            await self.breaker.record_failure(exc)
            logger.warning("Redis unavailable while invalidating user namespace '%s'.", namespace)

    async def build_public_key(self, namespace: str, params: dict[str, Any]) -> str:
        ver = await self.get_namespace_version(f"pub:{namespace}")
        digest = _canonical_hash(params)
        return f"geo:cache:pub:{namespace}:v{ver}:{digest}"

    async def build_user_key(
        self, user_id: uuid.UUID, namespace: str, params: dict[str, Any]
    ) -> str:
        ver = await self.get_namespace_version(f"usr:{user_id}:{namespace}")
        # Also incorporate public version when user queries include public + own private records
        pub_ver = await self.get_namespace_version(f"pub:{namespace}")
        digest = _canonical_hash(params)
        return f"geo:cache:usr:{user_id}:{namespace}:uv{ver}:pv{pub_ver}:{digest}"

    async def get_json(self, key: str) -> dict[str, Any] | list[Any] | None:
        if self.breaker.state == "open":
            return None
        try:
            raw = await self._redis.get(key)
            await self.breaker.record_success()
            if raw is None:
                return None
            return json.loads(raw)  # type: ignore[no-any-return]
        except REDIS_TRIP_EXCEPTIONS as exc:
            await self.breaker.record_failure(exc)
            logger.warning("Redis cache read failed for key prefix '%s'; falling back.", key[:28])
            return None

    async def set_json(self, key: str, value: Any, ttl_seconds: int) -> bool:
        if self.breaker.state == "open" or ttl_seconds <= 0:
            return False
        try:
            payload = json.dumps(value, default=str)
            await self._redis.set(key, payload, ex=ttl_seconds)
            await self.breaker.record_success()
            return True
        except REDIS_TRIP_EXCEPTIONS as exc:
            await self.breaker.record_failure(exc)
            logger.warning("Redis cache write failed for key prefix '%s'.", key[:28])
            return False

    async def revoke_token_jti(self, jti: str, ttl_seconds: int) -> None:
        ttl = max(1, ttl_seconds)
        now = time.monotonic()
        # Prune expired in-memory entries
        self._local_revoked_jtis = {
            k: exp for k, exp in self._local_revoked_jtis.items() if exp > now
        }
        self._local_revoked_jtis[jti] = now + ttl
        if self.breaker.state == "open":
            return
        try:
            await self._redis.set(f"geo:auth:revoked:{jti}", "1", ex=ttl)
            await self.breaker.record_success()
        except REDIS_TRIP_EXCEPTIONS as exc:
            await self.breaker.record_failure(exc)
            logger.warning("Redis unavailable while persisting token revocation; kept in-memory.")

    async def is_token_jti_revoked(self, jti: str) -> bool:
        now = time.monotonic()
        local_exp = self._local_revoked_jtis.get(jti)
        if local_exp is not None:
            if local_exp > now:
                return True
            self._local_revoked_jtis.pop(jti, None)

        if self.breaker.state == "open":
            return False
        try:
            exists = await self._redis.exists(f"geo:auth:revoked:{jti}")
            await self.breaker.record_success()
            return bool(exists)
        except REDIS_TRIP_EXCEPTIONS as exc:
            await self.breaker.record_failure(exc)
            return False

    async def issue_ws_ticket(self, user_id: uuid.UUID, ttl_seconds: int = 60) -> str:
        ticket = secrets.token_urlsafe(32)
        ttl = max(5, ttl_seconds)
        now = time.monotonic()
        self._local_ws_tickets = {k: v for k, v in self._local_ws_tickets.items() if v[1] > now}
        self._local_ws_tickets[ticket] = (user_id, now + ttl)

        if self.breaker.state != "open":
            try:
                await self._redis.set(f"geo:ws:ticket:{ticket}", str(user_id), ex=ttl)
                await self.breaker.record_success()
            except REDIS_TRIP_EXCEPTIONS as exc:
                await self.breaker.record_failure(exc)
        return ticket

    async def consume_ws_ticket(self, ticket: str) -> uuid.UUID | None:
        now = time.monotonic()
        local_hit = self._local_ws_tickets.pop(ticket, None)

        redis_uid: str | None = None
        if self.breaker.state != "open":
            try:
                raw = await self._redis.getdel(f"geo:ws:ticket:{ticket}")
                await self.breaker.record_success()
                if raw is not None:
                    redis_uid = str(raw)
            except REDIS_TRIP_EXCEPTIONS as exc:
                await self.breaker.record_failure(exc)

        if redis_uid is not None:
            return uuid.UUID(redis_uid)
        if local_hit is not None and local_hit[1] > now:
            return local_hit[0]
        return None


cache_manager = CacheManager()
