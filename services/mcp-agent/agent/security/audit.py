"""Secret-redacted structured audit trail for agent requests and tool decisions."""

import json
import logging
import time
import uuid
from collections import deque
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from typing import Any

import redis.asyncio as aioredis
from redis.exceptions import RedisError

from agent.security.redaction import redact_structure

logger = logging.getLogger("mcp_agent.audit")


@dataclass
class AuditEvent:
    event_type: str  # chat_request | tool_call | confirmation | rate_limited | injection_detected
    actor_id: str
    decision: str  # allowed | denied | pending_confirmation | executed | failed | blocked
    tool_name: str | None = None
    tool_category: str | None = None
    request_id: str | None = None
    latency_ms: float | None = None
    detail: dict[str, Any] = field(default_factory=dict)
    event_id: str = field(default_factory=lambda: f"aud-{uuid.uuid4().hex[:12]}")
    timestamp_utc: str = field(
        default_factory=lambda: datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    )


class AuditLogger:
    """Writes redacted audit events to a bounded Redis list and an in-memory ring buffer."""

    REDIS_KEY = "mcp:audit:events"

    def __init__(
        self,
        *,
        redis_client: aioredis.Redis | None = None,
        history_limit: int = 200,
    ) -> None:
        self._redis = redis_client
        self._limit = history_limit
        self._memory: deque[dict[str, Any]] = deque(maxlen=history_limit)

    async def record(self, event: AuditEvent) -> dict[str, Any]:
        safe = redact_structure(asdict(event))
        self._memory.append(safe)
        logger.info("agent_audit %s", json.dumps(safe, default=str))
        if self._redis is not None:
            try:
                pipe = self._redis.pipeline()
                pipe.lpush(self.REDIS_KEY, json.dumps(safe, default=str))
                pipe.ltrim(self.REDIS_KEY, 0, self._limit - 1)
                await pipe.execute()
            except (RedisError, OSError):
                pass
        return safe

    def recent(self, limit: int = 50) -> list[dict[str, Any]]:
        items = list(self._memory)[-limit:]
        items.reverse()
        return items


class SlidingWindowRateLimiter:
    """Per-actor sliding 60-second window rate limiter (in-process, deterministic)."""

    def __init__(self, *, limit_per_minute: int = 30) -> None:
        self.limit = limit_per_minute
        self._hits: dict[str, deque[float]] = {}

    def check_and_record(self, actor_key: str, now: float | None = None) -> tuple[bool, float]:
        ts = now if now is not None else time.monotonic()
        window = self._hits.setdefault(actor_key, deque())
        while window and ts - window[0] >= 60.0:
            window.popleft()
        if len(window) >= self.limit:
            retry_after = max(0.0, 60.0 - (ts - window[0]))
            return False, round(retry_after, 2)
        window.append(ts)
        return True, 0.0
