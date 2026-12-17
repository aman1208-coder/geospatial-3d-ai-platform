"""Decoupled HTTP client forwarding conversational AI/MCP calls to `/services/mcp-agent`."""

from typing import Any

import httpx

from app.config import settings
from app.core.circuit_breaker import CircuitBreaker
from app.core.exceptions import (
    AppError,
    AuthenticationError,
    AuthorizationError,
    RateLimitExceededError,
    UpstreamUnavailableError,
    ValidationAppError,
)
from app.core.logging import request_id_ctx

MCP_AGENT_NET_EXCEPTIONS: tuple[type[BaseException], ...] = (
    OSError,
    TimeoutError,
    httpx.TimeoutException,
    httpx.NetworkError,
)


class MCPAgentClient:
    """Forwards caller Authorization JWT and X-Request-ID safely to `mcp-agent`."""

    def __init__(
        self,
        *,
        base_url: str | None = None,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self._base_url = (base_url or settings.mcp_agent_url).rstrip("/")
        self._client = http_client or httpx.AsyncClient(
            timeout=settings.mcp_agent_timeout_seconds
        )
        self._owns_client = http_client is None
        self.breaker = CircuitBreaker(
            service_name="mcp-agent",
            failure_threshold=settings.circuit_breaker_failure_threshold,
            recovery_seconds=settings.circuit_breaker_recovery_seconds,
        )

    async def close(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    def _build_headers(self, auth_header: str | None) -> dict[str, str]:
        headers: dict[str, str] = {}
        if auth_header:
            headers["Authorization"] = auth_header
        req_id = request_id_ctx.get()
        if req_id:
            headers["X-Request-ID"] = req_id
        return headers

    @staticmethod
    def _raise_for_upstream_error(resp: httpx.Response) -> None:
        detail = f"MCP Agent returned HTTP {resp.status_code}."
        try:
            body = resp.json()
            if isinstance(body, dict) and body.get("detail"):
                detail = str(body["detail"])
        except Exception:
            pass

        if resp.status_code >= 500:
            raise UpstreamUnavailableError(service_name="mcp-agent", message=detail)
        if resp.status_code == 401:
            raise AuthenticationError(detail)
        if resp.status_code == 403:
            raise AuthorizationError(detail)
        if resp.status_code == 429:
            raise RateLimitExceededError(detail)
        if resp.status_code in (400, 422):
            raise ValidationAppError(detail)
        raise AppError(
            status_code=resp.status_code,
            error_code="mcp_agent_error",
            message=detail,
        )

    async def _request(
        self,
        method: str,
        path: str,
        *,
        auth_header: str | None = None,
        json_body: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        headers = self._build_headers(auth_header)

        async def _call() -> dict[str, Any]:
            resp = await self._client.request(
                method,
                f"{self._base_url}{path}",
                headers=headers,
                json=json_body,
            )
            if resp.status_code >= 400:
                self._raise_for_upstream_error(resp)
            data: dict[str, Any] = resp.json()
            return data

        return await self.breaker.call(_call, trip_exceptions=MCP_AGENT_NET_EXCEPTIONS)

    async def get_tools(self) -> dict[str, Any]:
        return await self._request("GET", "/v1/tools")

    async def get_benchmarks(self) -> dict[str, Any]:
        return await self._request("GET", "/v1/benchmarks")

    async def chat(self, *, message: str, auth_header: str | None) -> dict[str, Any]:
        return await self._request(
            "POST",
            "/v1/chat",
            auth_header=auth_header,
            json_body={"message": message},
        )

    async def confirm(
        self,
        *,
        payload: dict[str, Any],
        auth_header: str,
    ) -> dict[str, Any]:
        return await self._request(
            "POST",
            "/v1/confirm",
            auth_header=auth_header,
            json_body=payload,
        )

    async def get_audit(self, *, limit: int = 50) -> dict[str, Any]:
        return await self._request("GET", f"/v1/audit/recent?limit={limit}")


mcp_agent_client = MCPAgentClient()
