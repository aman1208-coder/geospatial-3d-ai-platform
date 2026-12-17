"""Caller-JWT HTTP proxy client to `/services/api-gateway` (holds zero elevated credentials)."""

from typing import Any

import httpx

from agent.security.redaction import redact_sensitive_text


class GatewayToolError(RuntimeError):
    """Raised when api-gateway rejects or fails to process a proxied tool request."""

    def __init__(self, status_code: int, detail: str) -> None:
        self.status_code = status_code
        self.detail = redact_sensitive_text(detail)
        super().__init__(self.detail)


class GatewayProxyClient:
    """Forwards the caller's own Authorization header cleanly so api-gateway enforces RBAC."""

    def __init__(
        self,
        *,
        base_url: str = "http://localhost:8000",
        timeout_seconds: float = 8.0,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._owns_client = http_client is None
        self._client = http_client or httpx.AsyncClient(
            base_url=self._base_url,
            timeout=timeout_seconds,
        )

    async def close(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    def _headers(self, auth_header: str | None, request_id: str | None) -> dict[str, str]:
        hdrs: dict[str, str] = {}
        if auth_header:
            hdrs["Authorization"] = auth_header
        if request_id:
            hdrs["X-Request-ID"] = request_id
        return hdrs

    async def _request(
        self,
        method: str,
        path: str,
        *,
        auth_header: str | None = None,
        request_id: str | None = None,
        params: dict[str, Any] | None = None,
        json_body: dict[str, Any] | None = None,
    ) -> Any:
        try:
            resp = await self._client.request(
                method,
                path,
                headers=self._headers(auth_header, request_id),
                params=params,
                json=json_body,
            )
        except (httpx.TimeoutException, httpx.NetworkError, OSError) as exc:
            raise GatewayToolError(
                503, f"API Gateway unreachable for '{path}': {type(exc).__name__}"
            ) from exc

        if resp.status_code >= 400:
            detail = f"Gateway returned HTTP {resp.status_code}."
            try:
                body = resp.json()
                if isinstance(body, dict):
                    err_obj = body.get("error")
                    if isinstance(err_obj, dict) and err_obj.get("message"):
                        detail = str(err_obj["message"])
                    elif body.get("detail"):
                        detail = str(body["detail"])
            except Exception:
                pass
            raise GatewayToolError(resp.status_code, detail)

        if resp.status_code == 204:
            return {"ok": True}
        return resp.json()

    async def get_me(self, auth_header: str, request_id: str | None = None) -> dict[str, Any]:
        return dict(
            await self._request(
                "GET", "/api/v1/auth/me", auth_header=auth_header, request_id=request_id
            )
        )

    async def search_features(
        self,
        *,
        params: dict[str, Any],
        auth_header: str | None,
        request_id: str | None = None,
    ) -> dict[str, Any]:
        return dict(
            await self._request(
                "GET",
                "/api/v1/search",
                auth_header=auth_header,
                request_id=request_id,
                params=params,
            )
        )

    async def compute_route(
        self,
        *,
        payload: dict[str, Any],
        auth_header: str | None,
        request_id: str | None = None,
    ) -> dict[str, Any]:
        return dict(
            await self._request(
                "POST",
                "/api/v1/routing/compute",
                auth_header=auth_header,
                request_id=request_id,
                json_body=payload,
            )
        )

    async def get_jobs(
        self,
        *,
        job_id: str | None,
        auth_header: str,
        request_id: str | None = None,
    ) -> dict[str, Any]:
        path = f"/api/v1/jobs/{job_id}" if job_id else "/api/v1/jobs?limit=5"
        return dict(
            await self._request("GET", path, auth_header=auth_header, request_id=request_id)
        )

    async def list_vision_models(
        self,
        *,
        auth_header: str,
        request_id: str | None = None,
    ) -> dict[str, Any]:
        return dict(
            await self._request(
                "GET", "/api/v1/vision/models", auth_header=auth_header, request_id=request_id
            )
        )

    async def create_point_feature(
        self,
        *,
        payload: dict[str, Any],
        auth_header: str,
        request_id: str | None = None,
    ) -> dict[str, Any]:
        return dict(
            await self._request(
                "POST",
                "/api/v1/features",
                auth_header=auth_header,
                request_id=request_id,
                json_body=payload,
            )
        )

    async def save_route(
        self,
        *,
        payload: dict[str, Any],
        auth_header: str,
        request_id: str | None = None,
    ) -> dict[str, Any]:
        return dict(
            await self._request(
                "POST",
                "/api/v1/routing/saved",
                auth_header=auth_header,
                request_id=request_id,
                json_body=payload,
            )
        )

    async def cancel_job(
        self,
        *,
        job_id: str,
        auth_header: str,
        request_id: str | None = None,
    ) -> dict[str, Any]:
        return dict(
            await self._request(
                "POST",
                f"/api/v1/jobs/{job_id}/cancel",
                auth_header=auth_header,
                request_id=request_id,
            )
        )
