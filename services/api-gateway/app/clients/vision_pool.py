"""Health-aware least-inflight load balancer with circuit breakers across CV worker replicas."""

import logging
import time
from dataclasses import dataclass
from typing import Any

import httpx

from app.config import settings
from app.core.circuit_breaker import CircuitBreaker, CircuitState
from app.core.exceptions import (
    PayloadTooLargeError,
    UpstreamUnavailableError,
    ValidationAppError,
)
from app.core.logging import request_id_ctx

logger = logging.getLogger(__name__)

CV_NET_EXCEPTIONS: tuple[type[BaseException], ...] = (
    OSError,
    TimeoutError,
    httpx.TimeoutException,
    httpx.NetworkError,
)


@dataclass
class VisionWorkerNode:
    base_url: str
    breaker: CircuitBreaker
    inflight: int = 0
    ewma_latency_ms: float = 25.0
    total_requests: int = 0
    total_failures: int = 0
    last_probe_healthy: bool = True


class VisionWorkerPool:
    """Balances requests across healthy `inference-cv` replicas (least-inflight + EWMA)."""

    def __init__(
        self,
        *,
        upstreams: list[str] | None = None,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        urls = upstreams or settings.cv_upstream_list
        self._nodes: list[VisionWorkerNode] = [
            VisionWorkerNode(
                base_url=u.rstrip("/"),
                breaker=CircuitBreaker(
                    service_name=f"inference-cv[{u}]",
                    failure_threshold=settings.circuit_breaker_failure_threshold,
                    recovery_seconds=settings.circuit_breaker_recovery_seconds,
                ),
            )
            for u in urls
        ]
        self._client = http_client or httpx.AsyncClient(
            timeout=settings.inference_cv_timeout_seconds
        )
        self._owns_client = http_client is None

    @property
    def nodes(self) -> list[VisionWorkerNode]:
        return self._nodes

    async def close(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    def _select_candidates(self) -> list[VisionWorkerNode]:
        eligible = [n for n in self._nodes if n.breaker.state != CircuitState.OPEN]
        # Prefer healthy readiness-probed nodes, then least inflight, then fastest EWMA
        eligible.sort(
            key=lambda n: (
                0 if n.last_probe_healthy else 1,
                n.inflight,
                round(n.ewma_latency_ms, 2),
                n.total_requests,
            )
        )
        return eligible

    def pool_snapshot(self) -> dict[str, Any]:
        healthy_cnt = sum(
            1 for n in self._nodes if n.breaker.state != CircuitState.OPEN and n.last_probe_healthy
        )
        return {
            "strategy": "least_inflight_ewma_failover",
            "total_workers": len(self._nodes),
            "healthy_workers": healthy_cnt,
            "workers": [
                {
                    "base_url": n.base_url,
                    "inflight": n.inflight,
                    "ewma_latency_ms": round(n.ewma_latency_ms, 2),
                    "total_requests": n.total_requests,
                    "total_failures": n.total_failures,
                    "last_probe_healthy": n.last_probe_healthy,
                    "circuit": n.breaker.snapshot(),
                }
                for n in self._nodes
            ],
        }

    async def probe_all_workers(self) -> dict[str, Any]:
        for node in self._nodes:
            try:
                resp = await self._client.get(f"{node.base_url}/health/ready", timeout=3.0)
                if resp.status_code == 200:
                    node.last_probe_healthy = True
                    await node.breaker.record_success()
                else:
                    node.last_probe_healthy = False
            except CV_NET_EXCEPTIONS as exc:
                node.last_probe_healthy = False
                await node.breaker.record_failure(exc)
        return self.pool_snapshot()

    async def forward_multipart_inference(
        self,
        *,
        path: str,
        filename: str,
        content_type: str,
        image_bytes: bytes,
        form_fields: dict[str, str],
    ) -> tuple[dict[str, Any], str]:
        candidates = self._select_candidates()
        if not candidates:
            min_retry = min((n.breaker.retry_after_seconds() for n in self._nodes), default=15)
            raise UpstreamUnavailableError(
                service_name="inference-cv",
                message="All Computer Vision inference workers have open circuits.",
                retry_after_seconds=min_retry,
            )

        last_exc: Exception | None = None
        for node in candidates:
            node.inflight += 1
            node.total_requests += 1
            t0 = time.perf_counter()
            try:
                resp = await self._client.post(
                    f"{node.base_url}{path}",
                    headers={"X-Request-ID": request_id_ctx.get()},
                    files={"file": (filename, image_bytes, content_type)},
                    data=form_fields,
                )
                elapsed_ms = (time.perf_counter() - t0) * 1000.0

                if resp.status_code >= 500:
                    node.total_failures += 1
                    node.last_probe_healthy = False
                    err = UpstreamUnavailableError(
                        service_name="inference-cv",
                        message=f"Worker '{node.base_url}' returned HTTP {resp.status_code}.",
                    )
                    await node.breaker.record_failure(err)
                    last_exc = err
                    continue

                await node.breaker.record_success()
                node.last_probe_healthy = True
                node.ewma_latency_ms = 0.7 * node.ewma_latency_ms + 0.3 * elapsed_ms

                payload: dict[str, Any] = resp.json()
                if resp.status_code == 413:
                    msg = payload.get("error", {}).get("message", "Uploaded image is too large.")
                    raise PayloadTooLargeError(msg)
                if resp.status_code >= 400:
                    msg = payload.get("error", {}).get("message", "Invalid vision request.")
                    raise ValidationAppError(msg)

                return payload, node.base_url
            except CV_NET_EXCEPTIONS as exc:
                node.total_failures += 1
                node.last_probe_healthy = False
                await node.breaker.record_failure(exc)
                last_exc = exc
                logger.warning(
                    "CV worker '%s' unreachable (%s); failing over to next healthy worker.",
                    node.base_url,
                    type(exc).__name__,
                )
                continue
            finally:
                node.inflight = max(0, node.inflight - 1)

        raise UpstreamUnavailableError(
            service_name="inference-cv",
            message="No healthy Computer Vision inference workers were able to serve the request.",
            retry_after_seconds=15,
        ) from last_exc

    async def forward_get_json(self, path: str) -> tuple[dict[str, Any], str]:
        candidates = self._select_candidates()
        if not candidates:
            raise UpstreamUnavailableError(
                service_name="inference-cv",
                message="All Computer Vision inference workers are currently unavailable.",
            )

        for node in candidates:
            try:
                resp = await self._client.get(
                    f"{node.base_url}{path}",
                    headers={"X-Request-ID": request_id_ctx.get()},
                )
                if resp.status_code >= 500:
                    node.last_probe_healthy = False
                    await node.breaker.record_failure(RuntimeError(f"HTTP {resp.status_code}"))
                    continue
                await node.breaker.record_success()
                node.last_probe_healthy = True
                return resp.json(), node.base_url
            except CV_NET_EXCEPTIONS as exc:
                node.last_probe_healthy = False
                await node.breaker.record_failure(exc)
                continue

        raise UpstreamUnavailableError(
            service_name="inference-cv",
            message="Unable to reach any healthy Computer Vision inference worker.",
        )

    async def collect_cluster_metrics(self) -> dict[str, Any]:
        worker_metrics: list[dict[str, Any]] = []
        for node in self._nodes:
            try:
                resp = await self._client.get(f"{node.base_url}/v1/metrics", timeout=3.0)
                if resp.status_code == 200:
                    worker_metrics.append(
                        {"worker_url": node.base_url, "status": "ok", "telemetry": resp.json()}
                    )
                else:
                    worker_metrics.append(
                        {"worker_url": node.base_url, "status": f"http_{resp.status_code}"}
                    )
            except CV_NET_EXCEPTIONS:
                worker_metrics.append({"worker_url": node.base_url, "status": "unreachable"})

        return {
            "load_balancer": self.pool_snapshot(),
            "worker_telemetry": worker_metrics,
        }


vision_worker_pool = VisionWorkerPool()
