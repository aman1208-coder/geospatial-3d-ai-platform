"""Decoupled HTTP client for Phase 4 `ml-routing` predictive scoring with circuit breaker."""

from typing import Any

import httpx

from app.config import settings
from app.core.circuit_breaker import CircuitBreaker
from app.core.exceptions import UpstreamUnavailableError
from app.core.logging import request_id_ctx

ML_ROUTING_NET_EXCEPTIONS: tuple[type[BaseException], ...] = (
    OSError,
    TimeoutError,
    httpx.TimeoutException,
    httpx.NetworkError,
)


class SmartRoutingClient:
    """Communicates with `/services/ml-routing` strictly through its documented HTTP API."""

    def __init__(
        self,
        *,
        base_url: str | None = None,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self._base_url = (base_url or settings.ml_routing_url).rstrip("/")
        self._client = http_client or httpx.AsyncClient(timeout=settings.ml_routing_timeout_seconds)
        self._owns_client = http_client is None
        self.breaker = CircuitBreaker(
            service_name="ml-routing",
            failure_threshold=settings.circuit_breaker_failure_threshold,
            recovery_seconds=settings.circuit_breaker_recovery_seconds,
        )

    async def close(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    async def score_candidate_routes(
        self,
        *,
        objective: str,
        candidates: list[dict[str, Any]],
        risk_weight: float | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "objective": objective,
            "candidates": candidates,
        }
        if risk_weight is not None:
            payload["risk_weight"] = risk_weight

        headers: dict[str, str] = {}
        req_id = request_id_ctx.get()
        if req_id:
            headers["X-Request-ID"] = req_id

        async def _call() -> dict[str, Any]:
            resp = await self._client.post(
                f"{self._base_url}/v1/smart-route/score",
                json=payload,
                headers=headers,
            )
            if resp.status_code >= 500:
                raise UpstreamUnavailableError(
                    service_name="ml-routing",
                    message=f"ml-routing returned HTTP {resp.status_code}.",
                )
            if resp.status_code >= 400:
                raise UpstreamUnavailableError(
                    service_name="ml-routing",
                    message=f"ml-routing rejected scoring payload (HTTP {resp.status_code}).",
                )
            data: dict[str, Any] = resp.json()
            return data

        return await self.breaker.call(_call, trip_exceptions=ML_ROUTING_NET_EXCEPTIONS)

    async def fetch_ml_metrics(self) -> dict[str, Any]:
        async def _call() -> dict[str, Any]:
            resp = await self._client.get(f"{self._base_url}/v1/metrics")
            if resp.status_code >= 400:
                raise UpstreamUnavailableError(
                    service_name="ml-routing",
                    message=f"ml-routing metrics endpoint returned HTTP {resp.status_code}.",
                )
            data: dict[str, Any] = resp.json()
            return data

        return await self.breaker.call(_call, trip_exceptions=ML_ROUTING_NET_EXCEPTIONS)


smart_routing_client = SmartRoutingClient()
