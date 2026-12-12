"""HTTP client for the api-gateway. Always forwards the CALLER's bearer token.

The agent never holds a service credential: the gateway (the owning backend) is the
single authority for RBAC, so a viewer's token can never perform editor/admin actions.
"""

from typing import Any

import httpx

from agent.resilience import (
    AgentError,
    AuthRequiredError,
    CircuitBreaker,
    ForbiddenError,
    NotFoundError,
    UpstreamUnavailableError,
    ValidationFailure,
)


class GatewayClient:
    def __init__(
        self,
        base_url: str,
        timeout: float,
        breaker: CircuitBreaker,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self._client = client or httpx.AsyncClient(base_url=base_url.rstrip("/"), timeout=timeout)
        self._breaker = breaker

    async def close(self) -> None:
        await self._client.aclose()

    async def request(
        self,
        method: str,
        path: str,
        bearer: str,
        *,
        params: dict[str, Any] | None = None,
        json: Any = None,
        data: dict[str, Any] | None = None,
        files: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
    ) -> Any:
        if not bearer:
            raise AuthRequiredError("Authorization bearer token is required.")
        merged = {"Authorization": f"Bearer {bearer}", **(headers or {})}

        async def _do() -> httpx.Response:
            try:
                return await self._client.request(
                    method, path, params=params, json=json, data=data, files=files, headers=merged
                )
            except httpx.HTTPError as exc:
                raise UpstreamUnavailableError("API gateway is unreachable.") from exc

        response = await self._breaker.call(_do)
        if response.status_code >= 500:
            self._breaker._record_failure()
            raise UpstreamUnavailableError(f"Gateway error (HTTP {response.status_code}).")
        if response.status_code == 401:
            raise AuthRequiredError("Gateway rejected the access token.")
        if response.status_code == 403:
            raise ForbiddenError(_error_message(response, "Your role is not permitted."))
        if response.status_code == 404:
            raise NotFoundError(_error_message(response, "Resource not found."))
        if response.status_code in (400, 409, 413, 415, 422):
            raise ValidationFailure(_error_message(response, "Gateway rejected the request."))
        if response.status_code >= 400:
            raise AgentError(_error_message(response, f"Gateway HTTP {response.status_code}."))
        return response.json() if response.content else {}


def _error_message(response: httpx.Response, default: str) -> str:
    try:
        body = response.json()
        err = body.get("error") if isinstance(body, dict) else None
        if isinstance(err, dict) and err.get("message"):
            return str(err["message"])[:300]
        if isinstance(body, dict) and body.get("detail"):
            return str(body["detail"])[:300]
    except ValueError:
        pass
    return default
