"""Lightweight async circuit breaker for external backing stores (PostGIS, ES, Redis, OSRM)."""

import asyncio
import logging
import math
import time
from collections.abc import Awaitable, Callable
from enum import StrEnum
from typing import TypeVar

from app.core.exceptions import UpstreamUnavailableError

logger = logging.getLogger(__name__)
T = TypeVar("T")


class CircuitState(StrEnum):
    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


class CircuitBreaker:
    """Tracks consecutive upstream errors and short-circuits with 503 while open."""

    def __init__(
        self,
        service_name: str,
        failure_threshold: int = 3,
        recovery_seconds: float = 30.0,
    ) -> None:
        self.service_name = service_name
        self.failure_threshold = max(1, failure_threshold)
        self.recovery_seconds = max(1.0, recovery_seconds)
        self._state = CircuitState.CLOSED
        self._failure_count = 0
        self._opened_at: float | None = None
        self._lock = asyncio.Lock()

    @property
    def state(self) -> CircuitState:
        if (
            self._state == CircuitState.OPEN
            and self._opened_at is not None
            and (time.monotonic() - self._opened_at) >= self.recovery_seconds
        ):
            return CircuitState.HALF_OPEN
        return self._state

    def retry_after_seconds(self) -> int:
        if self._state != CircuitState.OPEN or self._opened_at is None:
            return 1
        remaining = self.recovery_seconds - (time.monotonic() - self._opened_at)
        return max(1, math.ceil(remaining))

    def snapshot(self) -> dict[str, object]:
        current = self.state
        return {
            "service": self.service_name,
            "state": current.value,
            "failure_count": self._failure_count,
            "retry_after_seconds": self.retry_after_seconds()
            if current == CircuitState.OPEN
            else 0,
        }

    async def record_success(self) -> None:
        async with self._lock:
            if self._state != CircuitState.CLOSED or self._failure_count > 0:
                logger.info(
                    "Circuit breaker closed for upstream '%s'",
                    self.service_name,
                    extra={"upstream": self.service_name},
                )
            self._state = CircuitState.CLOSED
            self._failure_count = 0
            self._opened_at = None

    async def record_failure(self, exc: BaseException) -> None:
        async with self._lock:
            self._failure_count += 1
            if (
                self._failure_count >= self.failure_threshold
                or self._state == CircuitState.HALF_OPEN
            ):
                self._state = CircuitState.OPEN
                self._opened_at = time.monotonic()
                logger.warning(
                    "Circuit breaker OPEN for upstream '%s' after %d failures: %s",
                    self.service_name,
                    self._failure_count,
                    type(exc).__name__,
                    extra={"upstream": self.service_name},
                )

    async def call(
        self,
        func: Callable[[], Awaitable[T]],
        *,
        trip_exceptions: tuple[type[BaseException], ...] = (Exception,),
    ) -> T:
        current = self.state
        if current == CircuitState.OPEN:
            raise UpstreamUnavailableError(
                service_name=self.service_name,
                message=(
                    f"Dependency '{self.service_name}' circuit is open due to recent failures."
                ),
                retry_after_seconds=self.retry_after_seconds(),
            )
        if current == CircuitState.HALF_OPEN:
            async with self._lock:
                if (
                    self._state == CircuitState.OPEN
                    and self._opened_at is not None
                    and (time.monotonic() - self._opened_at) >= self.recovery_seconds
                ):
                    self._state = CircuitState.HALF_OPEN

        try:
            result = await func()
        except UpstreamUnavailableError as exc:
            await self.record_failure(exc)
            raise
        except trip_exceptions as exc:
            await self.record_failure(exc)
            raise UpstreamUnavailableError(
                service_name=self.service_name,
                message=f"Dependency '{self.service_name}' failed to respond.",
                retry_after_seconds=self.retry_after_seconds(),
            ) from exc

        await self.record_success()
        return result

    def reset(self) -> None:
        """Synchronous reset helper for deterministic test isolation."""
        self._state = CircuitState.CLOSED
        self._failure_count = 0
        self._opened_at = None
