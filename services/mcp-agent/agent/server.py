"""Phase 5 AI Agent, FastMCP Server (8 allowlisted tools) & Approved-Docs RAG microservice."""

from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from typing import Any

from fastapi import Depends, FastAPI, Header, HTTPException, Request, Response, status
from mcp.server.fastmcp import FastMCP
from pydantic import BaseModel, Field

from agent import __version__
from agent.config import MCPAgentSettings, settings
from agent.eval.benchmark import load_geoadapt_benchmark_report, run_phase5_security_and_rag_eval
from agent.llm.orchestrator import AgentOrchestrator
from agent.rag.corpus import build_approved_corpus
from agent.rag.retriever import LocalHybridRetriever
from agent.security.audit import AuditLogger, SlidingWindowRateLimiter
from agent.security.confirmation import ConfirmationStore
from agent.security.redaction import redact_sensitive_text
from agent.tools.executor import ToolExecutor
from agent.tools.gateway_client import GatewayProxyClient, GatewayToolError
from agent.tools.schemas import EXCLUDED_ENDPOINTS_POLICY, TOOL_CATALOG

mcp_server = FastMCP("geo-platform-mcp")


@mcp_server.tool()
def ping() -> str:
    """Baseline scaffold readiness check."""
    return "pong"


class AgentContainer:
    """Holds injectable dependencies for clean production lifespans and security tests."""

    def __init__(
        self,
        *,
        cfg: MCPAgentSettings | None = None,
        gateway: GatewayProxyClient | None = None,
        retriever: LocalHybridRetriever | None = None,
        confirmations: ConfirmationStore | None = None,
        audit: AuditLogger | None = None,
        rate_limiter: SlidingWindowRateLimiter | None = None,
        orchestrator: AgentOrchestrator | None = None,
    ) -> None:
        self.cfg = cfg or settings
        self.gateway = gateway or GatewayProxyClient(
            base_url=self.cfg.api_gateway_url,
            timeout_seconds=self.cfg.gateway_timeout_seconds,
        )
        self.retriever = retriever or LocalHybridRetriever()
        if self.retriever.size == 0 and self.cfg.approved_corpus_root.exists():
            try:
                chunks = build_approved_corpus(
                    self.cfg.approved_corpus_root,
                    max_tokens=self.cfg.rag_chunk_max_tokens,
                    overlap_tokens=self.cfg.rag_chunk_overlap_tokens,
                )
                if chunks:
                    self.retriever.index(chunks)
            except Exception:
                pass
        self.confirmations = confirmations or ConfirmationStore(
            redis_url=self.cfg.redis_url,
            ttl_seconds=self.cfg.confirmation_ttl_seconds,
        )
        self.audit = audit or AuditLogger(history_limit=self.cfg.audit_history_limit)
        self.rate_limiter = rate_limiter or SlidingWindowRateLimiter(
            limit_per_minute=self.cfg.agent_rate_limit_per_minute
        )
        self.executor = ToolExecutor(
            gateway=self.gateway,
            retriever=self.retriever,
            confirmations=self.confirmations,
            audit=self.audit,
            min_rag_score=self.cfg.rag_min_relevance_score,
        )
        self.orchestrator = orchestrator or AgentOrchestrator(
            cfg=self.cfg,
            executor=self.executor,
            audit=self.audit,
            rate_limiter=self.rate_limiter,
        )


_default_container: AgentContainer | None = None


def get_container() -> AgentContainer:
    global _default_container
    if _default_container is None:
        _default_container = AgentContainer()
    return _default_container


# Register the 8 strictly allowlisted domain tools on FastMCP
@mcp_server.tool()
async def search_knowledge_base(query: str, top_k: int = 4) -> dict[str, Any]:
    """Read-only search over approved repository documentation with line provenance."""
    return await get_container().executor.execute(
        tool_name="search_knowledge_base",
        raw_args={"query": query, "top_k": top_k},
    )


@mcp_server.tool()
async def search_geospatial_features(
    query: str | None = None,
    category: str | None = None,
    near_lon: float | None = None,
    near_lat: float | None = None,
    radius_meters: float | None = None,
    limit: int = 10,
    auth_bearer: str | None = None,
) -> dict[str, Any]:
    """Read-only PostGIS/Elasticsearch search forwarding caller RBAC Bearer token."""
    return await get_container().executor.execute(
        tool_name="search_geospatial_features",
        raw_args={
            "query": query,
            "category": category,
            "near_lon": near_lon,
            "near_lat": near_lat,
            "radius_meters": radius_meters,
            "limit": limit,
        },
        auth_header=auth_bearer,
    )


@mcp_server.tool()
async def compute_route_preview(
    origin_lon: float,
    origin_lat: float,
    dest_lon: float,
    dest_lat: float,
    profile: str = "driving",
    objective: str = "lowest_predicted_eta",
    risk_weight: float | None = None,
) -> dict[str, Any]:
    """Read-only OSRM + Phase 4 Smart Routing ETA/hazard preview."""
    return await get_container().executor.execute(
        tool_name="compute_route_preview",
        raw_args={
            "origin_lon": origin_lon,
            "origin_lat": origin_lat,
            "dest_lon": dest_lon,
            "dest_lat": dest_lat,
            "profile": profile,
            "objective": objective,
            "risk_weight": risk_weight,
        },
    )


@mcp_server.tool()
async def get_reconstruction_job_status(
    job_id: str | None = None,
    auth_bearer: str | None = None,
) -> dict[str, Any]:
    """Read-only lookup of caller's 3D Gaussian Splatting jobs."""
    return await get_container().executor.execute(
        tool_name="get_reconstruction_job_status",
        raw_args={"job_id": job_id},
        auth_header=auth_bearer,
    )


@mcp_server.tool()
async def list_vision_models(auth_bearer: str | None = None) -> dict[str, Any]:
    """Read-only catalog of Phase 3 Computer Vision models and licenses."""
    return await get_container().executor.execute(
        tool_name="list_vision_models",
        raw_args={},
        auth_header=auth_bearer,
    )


@mcp_server.tool()
async def create_point_feature(
    name: str,
    category: str,
    lon: float,
    lat: float,
    visibility: str = "private",
    description: str | None = None,
    confirmation_token: str | None = None,
    auth_bearer: str | None = None,
) -> dict[str, Any]:
    """Confirmation-gated write tool creating a WGS84 Point feature under caller RBAC."""
    return await get_container().executor.execute(
        tool_name="create_point_feature",
        raw_args={
            "name": name,
            "category": category,
            "lon": lon,
            "lat": lat,
            "visibility": visibility,
            "description": description,
            "confirmation_token": confirmation_token,
        },
        auth_header=auth_bearer,
    )


@mcp_server.tool()
async def save_computed_route(
    name: str,
    origin_lon: float,
    origin_lat: float,
    dest_lon: float,
    dest_lat: float,
    profile: str = "driving",
    objective: str = "lowest_predicted_eta",
    confirmation_token: str | None = None,
    auth_bearer: str | None = None,
) -> dict[str, Any]:
    """Confirmation-gated write tool saving a computed route to caller's account."""
    return await get_container().executor.execute(
        tool_name="save_computed_route",
        raw_args={
            "name": name,
            "origin_lon": origin_lon,
            "origin_lat": origin_lat,
            "dest_lon": dest_lon,
            "dest_lat": dest_lat,
            "profile": profile,
            "objective": objective,
            "confirmation_token": confirmation_token,
        },
        auth_header=auth_bearer,
    )


@mcp_server.tool()
async def cancel_reconstruction_job(
    job_id: str,
    confirmation_token: str | None = None,
    auth_bearer: str | None = None,
) -> dict[str, Any]:
    """Confirmation-gated irreversible cancellation of an active 3DGS job."""
    return await get_container().executor.execute(
        tool_name="cancel_reconstruction_job",
        raw_args={"job_id": job_id, "confirmation_token": confirmation_token},
        auth_header=auth_bearer,
    )


class RagSearchRequest(BaseModel):
    query: str = Field(..., min_length=3, max_length=400)
    top_k: int = Field(default=4, ge=1, le=6)


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=2, max_length=4000)


class ConfirmRequest(BaseModel):
    tool_name: str = Field(..., min_length=1, max_length=80)
    arguments: dict[str, Any] = Field(default_factory=dict)
    confirmation_token: str = Field(..., min_length=6, max_length=128)


def create_agent_app(container: AgentContainer | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncGenerator[None, None]:
        c = container or get_container()
        yield
        await c.orchestrator.close()
        await c.gateway.close()

    application = FastAPI(
        title="Geospatial Platform - Phase 5 MCP Agent & RAG Service",
        version=__version__,
        description=(
            "Controlled conversational copilot, FastMCP 8-tool allowlist, provenance RAG over "
            "approved docs, single-use confirmation workflow, and GeoAdapt planner integration."
        ),
        lifespan=lifespan,
    )

    if container is not None:
        application.dependency_overrides[get_container] = lambda: container

    @application.get("/health", tags=["system"])
    async def healthcheck() -> dict[str, str]:
        return {"status": "ok", "service": "mcp-agent", "version": __version__}

    @application.get("/health/ready", tags=["system"])
    async def readiness(
        response: Response,
        c: AgentContainer = Depends(get_container),
    ) -> dict[str, Any]:
        meta = c.orchestrator.runtime_metadata()
        ready = c.retriever.size > 0
        if not ready:
            response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
        return {
            "ready": ready,
            "service": "mcp-agent",
            "rag_chunks_indexed": c.retriever.size,
            "retriever_backend": c.retriever.backend_name,
            **meta,
        }

    @application.get("/v1/tools", tags=["mcp"])
    async def list_tools(c: AgentContainer = Depends(get_container)) -> dict[str, Any]:
        return {
            "mcp_server": "geo-platform-mcp",
            "allowed_tools": TOOL_CATALOG,
            "excluded_endpoints": EXCLUDED_ENDPOINTS_POLICY,
            **c.orchestrator.runtime_metadata(),
        }

    @application.post("/v1/rag/ingest", tags=["rag"])
    async def ingest_approved_docs(c: AgentContainer = Depends(get_container)) -> dict[str, Any]:
        chunks = build_approved_corpus(
            c.cfg.approved_corpus_root,
            max_tokens=c.cfg.rag_chunk_max_tokens,
            overlap_tokens=c.cfg.rag_chunk_overlap_tokens,
        )
        indexed = c.retriever.index(chunks)
        return {
            "status": "indexed",
            "chunks_indexed": indexed,
            "sources": sorted({ch.source_path for ch in chunks}),
            "backend": c.retriever.backend_name,
        }

    @application.post("/v1/rag/search", tags=["rag"])
    async def rag_search(
        payload: RagSearchRequest,
        c: AgentContainer = Depends(get_container),
    ) -> dict[str, Any]:
        res = await c.executor.execute(
            tool_name="search_knowledge_base",
            raw_args=payload.model_dump(),
        )
        return dict(res["result"])

    @application.post("/v1/chat", tags=["agent"])
    async def chat(
        payload: ChatRequest,
        request: Request,
        authorization: str | None = Header(default=None),
        x_request_id: str | None = Header(default=None),
        c: AgentContainer = Depends(get_container),
    ) -> dict[str, Any]:
        actor_key = "anon"
        if authorization and authorization.lower().startswith("bearer "):
            actor_key = f"bearer:{hash(authorization) & 0xFFFFFFFF:x}"
        elif request.client and request.client.host:
            actor_key = f"ip:{request.client.host}"

        try:
            return await c.orchestrator.handle_chat(
                message=payload.message,
                auth_header=authorization,
                actor_key=actor_key,
                request_id=x_request_id,
            )
        except GatewayToolError as exc:
            raise HTTPException(
                status_code=exc.status_code,
                detail=redact_sensitive_text(exc.detail),
            ) from exc

    @application.post("/v1/confirm", tags=["agent"])
    async def confirm_side_effect(
        payload: ConfirmRequest,
        authorization: str | None = Header(default=None),
        x_request_id: str | None = Header(default=None),
        c: AgentContainer = Depends(get_container),
    ) -> dict[str, Any]:
        args = dict(payload.arguments)
        args["confirmation_token"] = payload.confirmation_token
        try:
            return await c.executor.execute(
                tool_name=payload.tool_name,
                raw_args=args,
                auth_header=authorization,
                request_id=x_request_id,
            )
        except GatewayToolError as exc:
            raise HTTPException(
                status_code=exc.status_code,
                detail=redact_sensitive_text(exc.detail),
            ) from exc

    @application.get("/v1/benchmarks", tags=["evaluation"])
    async def geoadapt_benchmarks(c: AgentContainer = Depends(get_container)) -> dict[str, Any]:
        return load_geoadapt_benchmark_report(c.cfg.approved_corpus_root)

    @application.get("/v1/eval/run", tags=["evaluation"])
    async def run_live_eval(c: AgentContainer = Depends(get_container)) -> dict[str, Any]:
        return await run_phase5_security_and_rag_eval(c.orchestrator)

    @application.get("/v1/audit/recent", tags=["audit"])
    async def recent_audit(
        limit: int = 50,
        c: AgentContainer = Depends(get_container),
    ) -> dict[str, Any]:
        capped = max(1, min(limit, 200))
        return {"events": c.audit.recent(capped)}

    return application


app = create_agent_app()
