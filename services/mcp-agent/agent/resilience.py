"""Per-user rate limiting and a small async circuit breaker."""

import time
from collections.abc import Awaitable, Callable
from typing import TypeVar

from agent.state import StateStore

T = TypeVar("T")


class AgentError(Exception):
    status_code = 400
    code = "agent_error"

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


class RateLimitedError(AgentError):
    status_code = 429
    code = "rate_limited"


class UpstreamUnavailableError(AgentError):
    status_code = 503
    code = "upstream_unavailable"


class AuthRequiredError(AgentError):
    status_code = 401
    code = "authentication_required"


class ForbiddenError(AgentError):
    status_code = 403
    code = "forbidden"


class NotFoundError(AgentError):
    status_code = 404
    code = "not_found"


class ValidationFailure(AgentError):
    status_code = 422
    code = "validation_error"


class UserRateLimiter:
    def __init__(self, store: StateStore, per_minute: int) -> None:
        self._store = store
        self._limit = per_minute

    async def check(self, user_id: str, bucket: str = "chat") -> None:
        window = int(time.time() // 60)
        count = await self._store.incr_window(f"rl:{bucket}:{user_id}:{window}", 60)
        if count > self._limit:
            raise RateLimitedError("Rate limit exceeded. Retry in a minute.")


class CircuitBreaker:
    def __init__(self, name: str, failure_threshold: int, reset_seconds: float) -> None:
        self.name = name
        self._threshold = failure_threshold
        self._reset = reset_seconds
        self._failures = 0
        self._opened_at: float | None = None

    @property
    def is_open(self) -> bool:
        if self._opened_at is None:
            return False
        if time.monotonic() - self._opened_at >= self._reset:
            return False  # half-open: allow a probe
        return True

    async def call(self, fn: Callable[[], Awaitable[T]]) -> T:
        if self.is_open:
            raise UpstreamUnavailableError(f"{self.name} circuit is open; try again shortly.")
        try:
            result = await fn()
        except UpstreamUnavailableError:
            self._record_failure()
            raise
        self._failures = 0
        self._opened_at = None
        return result

    def _record_failure(self) -> None:
        self._failures += 1
        if self._failures >= self._threshold:
            self._opened_at = time.monotonic()
