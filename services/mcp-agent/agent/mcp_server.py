"""MCP-compliant tool server (streamable HTTP) built from the same allowlisted registry.

Every call must carry the caller's bearer token (HTTP Authorization header). Read tools run
through the gateway with that token; write tools only create a confirmation proposal that
must be approved via POST /v1/confirm/{action_id}.
"""

import json
from collections.abc import Callable
from typing import Any

from mcp.server.fastmcp import Context, FastMCP

from agent.resilience import AgentError, AuthRequiredError
from agent.tools.registry import TOOLS, ToolSpec


def _bearer(ctx: Context) -> str:  # type: ignore[type-arg]
    request = getattr(ctx.request_context, "request", None)
    header = request.headers.get("authorization", "") if request is not None else ""
    scheme, _, token = header.partition(" ")
    if scheme.lower() != "bearer" or not token.strip():
        raise AuthRequiredError("Authorization bearer token is required.")
    return token.strip()


def build_mcp(get_runtime: Callable[[], Any]) -> FastMCP:
    mcp = FastMCP("geo-platform-mcp", stateless_http=True, streamable_http_path="/")

    def register(spec: ToolSpec) -> None:
        async def tool_fn(args: Any, ctx: Context) -> str:  # type: ignore[type-arg]
            rt = get_runtime()
            try:
                bearer = _bearer(ctx)
                user = await rt.orchestrator.identify(bearer)
                await rt.orchestrator.limiter.check(user["id"], "mcp")
                if spec.kind == "write":
                    proposal = await rt.confirmations.propose(
                        user["id"], spec.name, args.model_dump(mode="json")
                    )
                    return json.dumps(
                        {
                            "status": "confirmation_required",
                            "action_id": proposal.action_id,
                            "confirmation_token": proposal.confirmation_token,
                            "confirm_endpoint": f"/v1/confirm/{proposal.action_id}",
                        }
                    )
                from agent.tools.registry import ToolContext

                out = await spec.handler(
                    args, ToolContext(rt.gateway, bearer, rt.rag, rt.settings.rag_min_score)
                )
                return json.dumps(out, default=str)
            except AgentError as exc:
                return json.dumps({"error": exc.message, "code": exc.code})

        tool_fn.__annotations__["args"] = spec.args_model
        mcp.tool(name=spec.name, description=spec.description)(tool_fn)

    for spec in TOOLS.values():
        register(spec)
    return mcp
