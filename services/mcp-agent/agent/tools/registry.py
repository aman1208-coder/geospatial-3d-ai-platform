"""Tool allowlist: read-only vs side-effect separation and gateway-backed handlers."""

from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any, Literal

from pydantic import BaseModel, ValidationError

from agent.gateway_client import GatewayClient
from agent.rag.pipeline import RagPipeline
from agent.resilience import ValidationFailure
from agent.tools import schemas as s

Kind = Literal["read", "write"]


@dataclass
class ToolContext:
    gateway: GatewayClient
    bearer: str
    rag: RagPipeline
    rag_min_score: float
    upload: tuple[str, bytes, str] | None = None  # (filename, bytes, content_type)
    last_citations: list[Any] | None = None


Handler = Callable[[BaseModel, ToolContext], Awaitable[dict[str, Any]]]


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    kind: Kind
    args_model: type[BaseModel]
    handler: Handler

    def descriptor(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "kind": self.kind,
            "requires_confirmation": self.kind == "write",
            "input_schema": self.args_model.model_json_schema(),
        }


async def _search_locations(a: BaseModel, ctx: ToolContext) -> dict[str, Any]:
    args = s.SearchLocationsArgs.model_validate(a)
    params = args.model_dump(exclude_none=True)
    return await ctx.gateway.request("GET", "/api/v1/search", ctx.bearer, params=params)


async def _compute_smart_route(a: BaseModel, ctx: ToolContext) -> dict[str, Any]:
    args = s.ComputeSmartRouteArgs.model_validate(a)
    body: dict[str, Any] = {
        "origin": {"lon": args.origin_lon, "lat": args.origin_lat},
        "destination": {"lon": args.destination_lon, "lat": args.destination_lat},
        "profile": args.profile,
        "objective": args.objective,
    }
    if args.risk_weight is not None:
        body["risk_weight"] = args.risk_weight
    result = await ctx.gateway.request("POST", "/api/v1/routing/compute", ctx.bearer, json=body)
    geometry = result.pop("geometry", None)  # keep LLM context small
    result["geometry_points"] = len((geometry or {}).get("coordinates", []))
    result.pop("steps", None)
    return result


async def _get_job_status(a: BaseModel, ctx: ToolContext) -> dict[str, Any]:
    args = s.Get3dgsJobStatusArgs.model_validate(a)
    job = await ctx.gateway.request("GET", f"/api/v1/jobs/{args.job_id}", ctx.bearer)
    keep = ("id", "name", "status", "stage", "progress_percent", "error_code", "is_mock")
    return {k: job.get(k) for k in keep}


async def _list_vision_models(a: BaseModel, ctx: ToolContext) -> dict[str, Any]:
    s.ListVisionModelsArgs.model_validate(a)
    return await ctx.gateway.request("GET", "/api/v1/vision/models", ctx.bearer)


async def _query_docs(a: BaseModel, ctx: ToolContext) -> dict[str, Any]:
    args = s.QueryPlatformDocsArgs.model_validate(a)
    cites = ctx.rag.retrieve(args.query, args.top_k, ctx.rag_min_score)
    ctx.last_citations = cites
    return {
        "results": [
            {
                "file_path": c.file_path,
                "section_heading": c.section_heading,
                "chunk_id": c.chunk_id,
                "score": c.score,
                "text": c.snippet,
            }
            for c in cites
        ]
    }


async def _create_geo_feature(a: BaseModel, ctx: ToolContext) -> dict[str, Any]:
    args = s.CreateGeoFeatureArgs.model_validate(a)
    body = {
        "name": args.name,
        "category": args.category,
        "description": args.description,
        "visibility": args.visibility,
        "geometry": {"type": "Point", "coordinates": [args.longitude, args.latitude]},
        "properties": {"created_via": "mcp-agent"},
    }
    created = await ctx.gateway.request("POST", "/api/v1/features", ctx.bearer, json=body)
    return {k: created.get(k) for k in ("id", "name", "category", "visibility", "geom_type")}


async def _submit_3dgs_job(a: BaseModel, ctx: ToolContext) -> dict[str, Any]:
    args = s.Submit3dgsJobArgs.model_validate(a)
    if ctx.upload is None:
        raise ValidationFailure("A .zip image archive must be attached when confirming this job.")
    filename, content, content_type = ctx.upload
    form = {"name": args.name, "visibility": args.visibility}
    if args.feature_id:
        form["feature_id"] = str(args.feature_id)
    job = await ctx.gateway.request(
        "POST",
        "/api/v1/jobs",
        ctx.bearer,
        data=form,
        files={"file": (filename, content, content_type)},
    )
    return {k: job.get(k) for k in ("id", "name", "status", "stage", "progress_percent")}


TOOLS: dict[str, ToolSpec] = {
    t.name: t
    for t in [
        ToolSpec(
            "search_locations",
            "Search geospatial features by text, category or proximity.",
            "read",
            s.SearchLocationsArgs,
            _search_locations,
        ),
        ToolSpec(
            "compute_smart_route",
            "Compute an ML-aware route between two coordinates.",
            "read",
            s.ComputeSmartRouteArgs,
            _compute_smart_route,
        ),
        ToolSpec(
            "get_3dgs_job_status",
            "Get the status of a 3D reconstruction job.",
            "read",
            s.Get3dgsJobStatusArgs,
            _get_job_status,
        ),
        ToolSpec(
            "list_vision_models",
            "List available computer-vision models.",
            "read",
            s.ListVisionModelsArgs,
            _list_vision_models,
        ),
        ToolSpec(
            "query_platform_docs",
            "Retrieve cited platform documentation passages.",
            "read",
            s.QueryPlatformDocsArgs,
            _query_docs,
        ),
        ToolSpec(
            "create_geo_feature",
            "Create a point feature on the map (requires confirmation).",
            "write",
            s.CreateGeoFeatureArgs,
            _create_geo_feature,
        ),
        ToolSpec(
            "submit_3dgs_job",
            "Queue a 3DGS reconstruction job (requires confirmation).",
            "write",
            s.Submit3dgsJobArgs,
            _submit_3dgs_job,
        ),
    ]
}


def validate_args(tool_name: str, raw: dict[str, Any]) -> tuple[ToolSpec, BaseModel]:
    spec = TOOLS.get(tool_name)
    if spec is None:
        raise ValidationFailure(f"Tool '{tool_name}' is not on the allowlist.")
    try:
        return spec, spec.args_model.model_validate(raw)
    except ValidationError as exc:
        first = exc.errors()[0]
        loc = ".".join(str(p) for p in first["loc"])
        raise ValidationFailure(
            f"Invalid arguments for {tool_name}: {loc}: {first['msg']}"
        ) from exc
