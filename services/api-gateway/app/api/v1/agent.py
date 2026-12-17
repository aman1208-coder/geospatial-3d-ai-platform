"""Gateway proxy routes for Phase 5 AI Copilot, MCP tools, confirmations, and benchmarks."""

from typing import Any

from fastapi import APIRouter, Depends, Header, Query, Response
from pydantic import BaseModel, Field

from app.api.v1.auth import get_current_user, require_roles
from app.clients.mcp_agent_client import MCPAgentClient, mcp_agent_client
from app.db.models.user import User, UserRole

router = APIRouter(prefix="/agent", tags=["ai-copilot"])
require_admin = require_roles(UserRole.ADMIN.value)


def get_mcp_agent_client() -> MCPAgentClient:
    return mcp_agent_client


class GatewayAgentChatRequest(BaseModel):
    message: str = Field(..., min_length=2, max_length=4000)


class GatewayAgentConfirmRequest(BaseModel):
    tool_name: str = Field(..., min_length=1, max_length=80)
    arguments: dict[str, Any] = Field(default_factory=dict)
    confirmation_token: str = Field(..., min_length=6, max_length=128)


@router.get("/tools")
async def list_agent_tools(
    client: MCPAgentClient = Depends(get_mcp_agent_client),
) -> dict[str, Any]:
    return await client.get_tools()


@router.get("/benchmarks")
async def get_agent_benchmarks(
    client: MCPAgentClient = Depends(get_mcp_agent_client),
) -> dict[str, Any]:
    return await client.get_benchmarks()


@router.post("/chat")
async def agent_chat(
    payload: GatewayAgentChatRequest,
    response: Response,
    authorization: str | None = Header(default=None),
    client: MCPAgentClient = Depends(get_mcp_agent_client),
) -> dict[str, Any]:
    response.headers["Cache-Control"] = "no-store"
    return await client.chat(message=payload.message, auth_header=authorization)


@router.post("/confirm")
async def agent_confirm_side_effect(
    payload: GatewayAgentConfirmRequest,
    response: Response,
    _actor: User = Depends(get_current_user),
    authorization: str | None = Header(default=None),
    client: MCPAgentClient = Depends(get_mcp_agent_client),
) -> dict[str, Any]:
    response.headers["Cache-Control"] = "private, no-store"
    assert authorization is not None
    return await client.confirm(
        payload=payload.model_dump(),
        auth_header=authorization,
    )


@router.get("/audit")
async def get_agent_audit(
    response: Response,
    limit: int = Query(default=50, ge=1, le=200),
    _admin: User = Depends(require_admin),
    client: MCPAgentClient = Depends(get_mcp_agent_client),
) -> dict[str, Any]:
    response.headers["Cache-Control"] = "private, no-store"
    return await client.get_audit(limit=limit)
