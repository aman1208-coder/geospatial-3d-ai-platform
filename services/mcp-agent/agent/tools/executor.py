"""MCP tool allowlist executor enforcing schema validation, RBAC forwarding, and confirmations."""

import time
from typing import Any

from pydantic import ValidationError

from agent.rag.retriever import RetrieverProtocol
from agent.security.audit import AuditEvent, AuditLogger
from agent.security.confirmation import ConfirmationError, ConfirmationStore
from agent.security.injection_guard import scan_for_injection
from agent.tools.gateway_client import GatewayProxyClient, GatewayToolError
from agent.tools.schemas import (
    TOOL_CATALOG,
    TOOL_SCHEMAS,
    CancelReconstructionJobInput,
    ComputeRoutePreviewInput,
    CreatePointFeatureInput,
    GetReconstructionJobStatusInput,
    SaveComputedRouteInput,
    SearchGeospatialFeaturesInput,
    SearchKnowledgeBaseInput,
)

CATALOG_BY_NAME: dict[str, dict[str, Any]] = {t["name"]: t for t in TOOL_CATALOG}


class ToolExecutor:
    """Enforces allowlist, schema validation, caller JWT forwarding, and 2-phase confirmation."""

    def __init__(
        self,
        *,
        gateway: GatewayProxyClient,
        retriever: RetrieverProtocol,
        confirmations: ConfirmationStore,
        audit: AuditLogger,
        min_rag_score: float = 0.12,
    ) -> None:
        self.gateway = gateway
        self.retriever = retriever
        self.confirmations = confirmations
        self.audit = audit
        self.min_rag_score = min_rag_score

    async def execute(
        self,
        *,
        tool_name: str,
        raw_args: dict[str, Any],
        auth_header: str | None = None,
        request_id: str | None = None,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        meta = CATALOG_BY_NAME.get(tool_name)
        if meta is None:
            await self.audit.record(
                AuditEvent(
                    event_type="tool_call",
                    actor_id="unknown",
                    decision="denied",
                    tool_name=tool_name,
                    request_id=request_id,
                    detail={"reason": "tool_not_in_allowlist"},
                )
            )
            raise GatewayToolError(403, f"Tool '{tool_name}' is not in the MCP allowlist.")

        category = str(meta["category"])
        schema_cls = TOOL_SCHEMAS[tool_name]
        try:
            validated = schema_cls.model_validate(raw_args)
        except ValidationError as exc:
            raise GatewayToolError(422, f"Invalid tool parameters: {exc}") from exc

        # Auth check for tools requiring an authenticated identity
        if meta["auth_required"] and (
            not auth_header or not auth_header.lower().startswith("bearer ")
        ):
            await self.audit.record(
                AuditEvent(
                    event_type="tool_call",
                    actor_id="anonymous",
                    decision="denied",
                    tool_name=tool_name,
                    tool_category=category,
                    request_id=request_id,
                    detail={"reason": "authentication_required"},
                )
            )
            raise GatewayToolError(401, f"Authentication required to invoke '{tool_name}'.")

        actor_id = "anonymous"
        actor_role = "anonymous"
        if auth_header and auth_header.lower().startswith("bearer "):
            if category == "write_confirmed" or tool_name in (
                "get_reconstruction_job_status",
                "list_vision_models",
            ):
                user_info = await self.gateway.get_me(auth_header, request_id=request_id)
                actor_id = str(user_info.get("id", "authenticated"))
                actor_role = str(user_info.get("role", "viewer"))

        # Handle two-phase confirmation for side-effect write tools
        if category == "write_confirmed":
            assert auth_header is not None
            dumped_args = validated.model_dump()
            if isinstance(validated, CreatePointFeatureInput) and validated.visibility == "public":
                if actor_role not in ("editor", "admin"):
                    await self.audit.record(
                        AuditEvent(
                            event_type="tool_call",
                            actor_id=actor_id,
                            decision="denied",
                            tool_name=tool_name,
                            tool_category=category,
                            request_id=request_id,
                            detail={"reason": "viewer_cannot_publish_public"},
                        )
                    )
                    raise GatewayToolError(
                        403,
                        f"Role '{actor_role}' is not permitted to create public features.",
                    )

            token = dumped_args.get("confirmation_token")
            if not token:
                summary = self._build_confirmation_summary(tool_name, dumped_args)
                pending = await self.confirmations.mint(
                    user_id=actor_id,
                    tool_name=tool_name,
                    args=dumped_args,
                    summary=summary,
                )
                await self.audit.record(
                    AuditEvent(
                        event_type="confirmation",
                        actor_id=actor_id,
                        decision="pending_confirmation",
                        tool_name=tool_name,
                        tool_category=category,
                        request_id=request_id,
                        detail={
                            "args": {
                                k: v for k, v in dumped_args.items() if k != "confirmation_token"
                            }
                        },
                    )
                )
                return {
                    "status": "pending_confirmation",
                    "confirmation_token": pending.token,
                    "tool_name": tool_name,
                    "arguments": {
                        k: v for k, v in dumped_args.items() if k != "confirmation_token"
                    },
                    "summary": pending.summary,
                    "expires_in_seconds": self.confirmations.ttl_seconds,
                }

            try:
                await self.confirmations.consume(
                    token=str(token),
                    user_id=actor_id,
                    tool_name=tool_name,
                    args=dumped_args,
                )
            except ConfirmationError as exc:
                await self.audit.record(
                    AuditEvent(
                        event_type="confirmation",
                        actor_id=actor_id,
                        decision="denied",
                        tool_name=tool_name,
                        tool_category=category,
                        request_id=request_id,
                        detail={"reason": str(exc)},
                    )
                )
                raise GatewayToolError(403, str(exc)) from exc

        result = await self._dispatch_tool(
            tool_name=tool_name,
            validated=validated,
            auth_header=auth_header,
            request_id=request_id,
        )
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        await self.audit.record(
            AuditEvent(
                event_type="tool_call",
                actor_id=actor_id,
                decision="executed",
                tool_name=tool_name,
                tool_category=category,
                request_id=request_id,
                latency_ms=latency_ms,
                detail={"ok": True},
            )
        )
        return {"status": "executed", "tool_name": tool_name, "result": result}

    @staticmethod
    def _build_confirmation_summary(tool_name: str, args: dict[str, Any]) -> str:
        if tool_name == "create_point_feature":
            return (
                f"Create {args['visibility']} '{args['category']}' feature "
                f"'{args['name']}' at ({args['lon']:.4f}, {args['lat']:.4f})"
            )
        if tool_name == "save_computed_route":
            return (
                f"Save {args['profile']} ({args['objective']}) route '{args['name']}' "
                f"from ({args['origin_lon']:.4f}, {args['origin_lat']:.4f}) to "
                f"({args['dest_lon']:.4f}, {args['dest_lat']:.4f})"
            )
        return f"Irreversibly cancel 3DGS reconstruction job {args['job_id']}"

    async def _dispatch_tool(
        self,
        *,
        tool_name: str,
        validated: Any,
        auth_header: str | None,
        request_id: str | None,
    ) -> dict[str, Any]:
        if isinstance(validated, SearchKnowledgeBaseInput):
            search_async = getattr(self.retriever, "search_async", None)
            hits = (
                await search_async(validated.query, top_k=validated.top_k)
                if callable(search_async)
                else self.retriever.search(validated.query, top_k=validated.top_k)
            )
            chunks_out: list[dict[str, Any]] = []
            for h in hits:
                scan = scan_for_injection(h.chunk.text)
                chunks_out.append(
                    {
                        "citation": h.chunk.citation,
                        "source_path": h.chunk.source_path,
                        "section_heading": h.chunk.section_heading,
                        "start_line": h.chunk.start_line,
                        "end_line": h.chunk.end_line,
                        "content_sha256": h.chunk.content_sha256,
                        "score": round(h.score, 4),
                        "snippet": scan.sanitized_text if scan.flagged else h.chunk.text,
                        "injection_sanitized": scan.flagged,
                    }
                )
            grounded = bool(chunks_out) and chunks_out[0]["score"] >= self.min_rag_score
            return {
                "grounded": grounded,
                "backend": getattr(self.retriever, "backend_name", "hybrid"),
                "hits": chunks_out,
            }

        if isinstance(validated, SearchGeospatialFeaturesInput):
            params: dict[str, Any] = {"limit": validated.limit}
            if validated.query:
                params["q"] = validated.query
            if validated.category:
                params["category"] = validated.category
            if validated.bbox is not None:
                params["bbox"] = ",".join(str(x) for x in validated.bbox)
            if validated.near_lon is not None and validated.near_lat is not None:
                params["near_lon"] = validated.near_lon
                params["near_lat"] = validated.near_lat
                params["radius_meters"] = validated.radius_meters or 1000.0
            return await self.gateway.search_features(
                params=params, auth_header=auth_header, request_id=request_id
            )

        if isinstance(validated, ComputeRoutePreviewInput):
            body: dict[str, Any] = {
                "origin": {"lon": validated.origin_lon, "lat": validated.origin_lat},
                "destination": {"lon": validated.dest_lon, "lat": validated.dest_lat},
                "profile": validated.profile,
                "objective": validated.objective,
            }
            if validated.risk_weight is not None:
                body["risk_weight"] = validated.risk_weight
            return await self.gateway.compute_route(
                payload=body, auth_header=auth_header, request_id=request_id
            )

        if isinstance(validated, GetReconstructionJobStatusInput):
            assert auth_header is not None
            return await self.gateway.get_jobs(
                job_id=validated.job_id, auth_header=auth_header, request_id=request_id
            )

        if tool_name == "list_vision_models":
            assert auth_header is not None
            return await self.gateway.list_vision_models(
                auth_header=auth_header, request_id=request_id
            )

        if isinstance(validated, CreatePointFeatureInput):
            assert auth_header is not None
            payload = {
                "name": validated.name,
                "category": validated.category,
                "visibility": validated.visibility,
                "description": validated.description,
                "geometry": {"type": "Point", "coordinates": [validated.lon, validated.lat]},
            }
            return await self.gateway.create_point_feature(
                payload=payload, auth_header=auth_header, request_id=request_id
            )

        if isinstance(validated, SaveComputedRouteInput):
            assert auth_header is not None
            payload = {
                "name": validated.name,
                "route_request": {
                    "origin": {"lon": validated.origin_lon, "lat": validated.origin_lat},
                    "destination": {"lon": validated.dest_lon, "lat": validated.dest_lat},
                    "profile": validated.profile,
                    "objective": validated.objective,
                },
            }
            return await self.gateway.save_route(
                payload=payload, auth_header=auth_header, request_id=request_id
            )

        if isinstance(validated, CancelReconstructionJobInput):
            assert auth_header is not None
            return await self.gateway.cancel_job(
                job_id=validated.job_id, auth_header=auth_header, request_id=request_id
            )

        raise GatewayToolError(400, f"Unhandled tool '{tool_name}'.")
