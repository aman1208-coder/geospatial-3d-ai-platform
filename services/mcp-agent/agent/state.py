"""Ephemeral state backends: Redis (default) and in-memory (dev/test only)."""

import time
from typing import Protocol

import redis.asyncio as aioredis

NAMESPACE = "mcp-agent:"


class StateStore(Protocol):
    async def set(self, key: str, value: str, ttl_seconds: int) -> None: ...
    async def getdel(self, key: str) -> str | None: ...
    async def get(self, key: str) -> str | None: ...
    async def incr_window(self, key: str, window_seconds: int) -> int: ...
    async def close(self) -> None: ...


class InMemoryStateStore:
    def __init__(self) -> None:
        self._data: dict[str, tuple[str, float]] = {}
        self._counters: dict[str, tuple[int, float]] = {}

    def _alive(self, key: str) -> str | None:
        item = self._data.get(key)
        if item is None:
            return None
        if item[1] < time.monotonic():
            self._data.pop(key, None)
            return None
        return item[0]

    async def set(self, key: str, value: str, ttl_seconds: int) -> None:
        self._data[key] = (value, time.monotonic() + ttl_seconds)

    async def get(self, key: str) -> str | None:
        return self._alive(key)

    async def getdel(self, key: str) -> str | None:
        value = self._alive(key)
        self._data.pop(key, None)
        return value

    async def incr_window(self, key: str, window_seconds: int) -> int:
        count, expires = self._counters.get(key, (0, 0.0))
        now = time.monotonic()
        if expires < now:
            count, expires = 0, now + window_seconds
        count += 1
        self._counters[key] = (count, expires)
        return count

    async def close(self) -> None:
        return None


class RedisStateStore:
    def __init__(self, url: str) -> None:
        self._redis = aioredis.from_url(url, decode_responses=True, socket_timeout=2.0)

    async def set(self, key: str, value: str, ttl_seconds: int) -> None:
        await self._redis.set(NAMESPACE + key, value, ex=ttl_seconds)

    async def get(self, key: str) -> str | None:
        return await self._redis.get(NAMESPACE + key)

    async def getdel(self, key: str) -> str | None:
        # GETDEL is atomic: exactly one concurrent caller can consume a token.
        return await self._redis.getdel(NAMESPACE + key)

    async def incr_window(self, key: str, window_seconds: int) -> int:
        full = NAMESPACE + key
        count = await self._redis.incr(full)
        if count == 1:
            await self._redis.expire(full, window_seconds)
        return int(count)

    async def close(self) -> None:
        await self._redis.aclose()
