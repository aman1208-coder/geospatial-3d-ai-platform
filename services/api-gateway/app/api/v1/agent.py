"""Phase 5 additive proxy to the MCP agent service (`/services/mcp-agent`).

The gateway authenticates the caller, then forwards the caller's OWN bearer token. The agent
re-forwards it on every tool call, so RBAC stays enforced by the owning gateway endpoints.
No service/elevated credential exists anywhere in this path.
"""

from collections.abc import AsyncIterator

import httpx
from fastapi import APIRouter, Depends, Request, Response

from app.api.v1.auth import get_current_user
from app.config import settings
from app.core.exceptions import (
    PayloadTooLargeError,
    UpstreamUnavailableError,
    ValidationAppError,
)
from app.db.models.user import User

router = APIRouter(prefix="/agent", tags=["ai-agent"])

_FORWARD_CONTENT_TYPES = ("application/json", "multipart/form-data")
_MULTIPART_OVERHEAD_BYTES = 1024 * 1024


async def get_agent_http_client() -> AsyncIterator[httpx.AsyncClient]:
    async with httpx.AsyncClient(
        base_url=settings.mcp_agent_url.rstrip("/"),
        timeout=settings.mcp_agent_timeout_seconds,
    ) as client:
        yield client


async def _forward(
    request: Request,
    client: httpx.AsyncClient,
    method: str,
    path: str,
    *,
    params: dict[str, str] | None = None,
) -> Response:
    declared = request.headers.get("content-length")
    if declared and declared.isdigit():
        if int(declared) > settings.upload_max_bytes + _MULTIPART_OVERHEAD_BYTES:
            raise PayloadTooLargeError("Request body exceeds the maximum upload size.")
    headers = {"Authorization": request.headers.get("authorization", "")}
    content_type = request.headers.get("content-type", "")
    if content_type.startswith(_FORWARD_CONTENT_TYPES):
        headers["Content-Type"] = content_type
    body = await request.body() if method == "POST" else None
    try:
        upstream = await client.request(
            method, path, headers=headers, content=body, params=params
        )
    except httpx.HTTPError as exc:
        raise UpstreamUnavailableError("mcp-agent") from exc
    return Response(
        content=upstream.content,
        status_code=upstream.status_code,
        media_type=upstream.headers.get("content-type", "application/json"),
        headers={"Cache-Control": "private, no-store"},
    )


@router.get("/tools")
async def agent_list_tools(
    request: Request,
    _user: User = Depends(get_current_user),
    client: httpx.AsyncClient = Depends(get_agent_http_client),
) -> Response:
    return await _forward(request, client, "GET", "/v1/tools")


@router.post("/chat")
async def agent_chat(
    request: Request,
    _user: User = Depends(get_current_user),
    client: httpx.AsyncClient = Depends(get_agent_http_client),
) -> Response:
    return await _forward(request, client, "POST", "/v1/chat")


@router.post("/confirm/{action_id}")
async def agent_confirm(
    action_id: str,
    request: Request,
    _user: User = Depends(get_current_user),
    client: httpx.AsyncClient = Depends(get_agent_http_client),
) -> Response:
    if not action_id.replace("-", "").isalnum() or len(action_id) > 64:
        raise ValidationAppError("Invalid action id.")
    return await _forward(request, client, "POST", f"/v1/confirm/{action_id}")


@router.post("/rag/ingest")
async def agent_rag_ingest(
    request: Request,
    force: bool = False,
    _user: User = Depends(get_current_user),
    client: httpx.AsyncClient = Depends(get_agent_http_client),
) -> Response:
    # Admin-only authorization is enforced by the agent via the gateway identity check.
    return await _forward(
        request, client, "POST", "/v1/rag/ingest", params={"force": str(force).lower()}
    )
