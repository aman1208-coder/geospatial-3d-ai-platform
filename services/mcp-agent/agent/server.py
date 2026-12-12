"""Phase 5 MCP agent service: chat, tools, confirmation, RAG ingest, health, metrics."""

import logging
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, PlainTextResponse

from agent import __version__
from agent.config import MCPAgentSettings, get_settings
from agent.confirmation import ConfirmationService
from agent.gateway_client import GatewayClient
from agent.llm.base import LLMAdapter
from agent.llm.factory import build_llm
from agent.logging_utils import audit
from agent.metrics import metrics
from agent.orchestrator import Orchestrator
from agent.rag.pipeline import RagPipeline
from agent.rag.store import VectorStore
from agent.resilience import (
    AgentError,
    AuthRequiredError,
    CircuitBreaker,
    ForbiddenError,
    UserRateLimiter,
    ValidationFailure,
)
from agent.schemas import ChatRequest, ChatResponse, ConfirmBody, ConfirmResponse
from agent.state import InMemoryStateStore, RedisStateStore, StateStore

logger = logging.getLogger("mcp_agent")
MAX_UPLOAD_BYTES = 250 * 1024 * 1024


def ping() -> str:
    """Backward-compatible scaffold readiness helper (not exposed as an MCP tool)."""
    return "pong"


@dataclass
class Runtime:
    settings: MCPAgentSettings
    store: StateStore
    gateway: GatewayClient
    llm: LLMAdapter
    rag: RagPipeline
    orchestrator: Orchestrator
    confirmations: ConfirmationService


def build_runtime(
    settings: MCPAgentSettings,
    *,
    store: StateStore | None = None,
    gateway: GatewayClient | None = None,
    llm: LLMAdapter | None = None,
) -> Runtime:
    if store is None:
        if settings.use_in_memory_state and settings.environment in ("development", "test"):
            store = InMemoryStateStore()
        else:
            store = RedisStateStore(settings.redis_url)
    gateway = gateway or GatewayClient(
        settings.gateway_base_url,
        settings.gateway_timeout_seconds,
        CircuitBreaker(
            "gateway", settings.circuit_failure_threshold, settings.circuit_reset_seconds
        ),
    )
    llm = llm or build_llm(settings)
    root = Path(settings.rag_docs_root)
    rag = RagPipeline(
        VectorStore(settings.rag_index_dir),
        root,
        settings.rag_chunk_max_chars,
        settings.rag_chunk_overlap_chars,
    )
    if settings.rag_auto_ingest and not rag.store.chunks:
        try:
            rag.ingest()
        except OSError as exc:  # docs root missing: serve without grounding
            logger.warning("RAG auto-ingest skipped: %s", exc)
    confirmations = ConfirmationService(store, settings.confirmation_ttl_seconds)
    limiter = UserRateLimiter(store, settings.rate_limit_per_minute)
    orch = Orchestrator(settings, gateway, llm, rag, confirmations, limiter)
    return Runtime(settings, store, gateway, llm, rag, orch, confirmations)


def bearer_from(request: Request) -> str:
    header = request.headers.get("authorization", "")
    scheme, _, token = header.partition(" ")
    if scheme.lower() != "bearer" or not token.strip():
        raise AuthRequiredError("Authorization bearer token is required.")
    return token.strip()


def create_app(settings: MCPAgentSettings | None = None, runtime: Runtime | None = None) -> FastAPI:
    cfg = settings or get_settings()
    holder: dict[str, Runtime] = {}
    if runtime is not None:
        holder["rt"] = runtime

    def get_runtime() -> Runtime:
        if "rt" not in holder:
            holder["rt"] = build_runtime(cfg)
        return holder["rt"]

    mcp_app = None
    try:
        from agent.mcp_server import build_mcp  # local import keeps /health resilient

        mcp = build_mcp(get_runtime)
        mcp_app = mcp.streamable_http_app()
        session_manager = mcp.session_manager
    except Exception as exc:  # pragma: no cover - defensive
        logger.warning("MCP transport unavailable: %s", exc)
        session_manager = None

    @asynccontextmanager
    async def lifespan(_app: FastAPI):  # type: ignore[no-untyped-def]
        if session_manager is not None:
            async with session_manager.run():
                yield
        else:
            yield
        if "rt" in holder:
            await holder["rt"].gateway.close()
            await holder["rt"].llm.close()
            await holder["rt"].store.close()

    app = FastAPI(
        title="Geospatial Platform - MCP Agent",
        version=__version__,
        description="Phase 5 MCP server, permission-preserving tools and grounded RAG.",
        lifespan=lifespan,
    )

    @app.exception_handler(AgentError)
    async def _agent_error(_req: Request, exc: AgentError) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content={"error": {"code": exc.code, "message": exc.message}},
        )

    @app.exception_handler(RuntimeError)
    async def _runtime_error(_req: Request, exc: RuntimeError) -> JSONResponse:
        audit("agent.runtime_error", error=str(exc))
        return JSONResponse(
            status_code=503,
            content={"error": {"code": "agent_unavailable", "message": "Agent is not configured."}},
        )

    @app.get("/health", tags=["system"])
    async def healthcheck() -> dict[str, str]:
        return {"status": "ok", "service": "mcp-agent", "version": __version__}

    @app.get("/metrics", tags=["system"], response_class=PlainTextResponse)
    async def metrics_endpoint() -> str:
        return metrics.render()

    @app.get("/v1/tools", tags=["agent"])
    async def list_tools(request: Request) -> dict[str, Any]:
        bearer_from(request)
        return {"tools": get_runtime().orchestrator.tool_descriptors()}

    @app.post("/v1/chat", response_model=ChatResponse, tags=["agent"])
    async def chat(payload: ChatRequest, request: Request) -> ChatResponse:
        return await get_runtime().orchestrator.chat(bearer_from(request), payload.message)

    @app.post("/v1/confirm/{action_id}", response_model=ConfirmResponse, tags=["agent"])
    async def confirm(action_id: str, request: Request) -> ConfirmResponse:
        bearer = bearer_from(request)
        upload: tuple[str, bytes, str] | None = None
        if request.headers.get("content-type", "").startswith("multipart/form-data"):
            form = await request.form()
            token = str(form.get("confirmation_token", ""))
            approve = str(form.get("approve", "true")).lower() != "false"
            file = form.get("file")
            if file is not None and hasattr(file, "read"):
                content = await file.read(MAX_UPLOAD_BYTES + 1)  # type: ignore[union-attr]
                if len(content) > MAX_UPLOAD_BYTES:
                    raise ValidationFailure("Archive exceeds the maximum upload size.")
                upload = (
                    getattr(file, "filename", None) or "upload.zip",
                    content,
                    getattr(file, "content_type", None) or "application/zip",
                )
        else:
            body = ConfirmBody.model_validate(await request.json())
            token, approve = body.confirmation_token, body.approve
        if len(token) < 16:
            raise ValidationFailure("confirmation_token is required.")
        return await get_runtime().orchestrator.confirm(bearer, action_id, token, approve, upload)

    @app.post("/v1/rag/ingest", tags=["agent"])
    async def rag_ingest(request: Request, force: bool = False) -> dict[str, Any]:
        rt = get_runtime()
        user = await rt.orchestrator.identify(bearer_from(request))
        if user["role"] != "admin":
            raise ForbiddenError("Only admins can re-ingest documentation.")
        return rt.rag.ingest(force=force)

    if mcp_app is not None:
        app.mount("/mcp", mcp_app)
    return app


app = create_app()
