"""Controlled conversational orchestrator with injection defense, RAG citations, and RBAC."""

import re
import time
import uuid
from typing import Any

from agent.config import MCPAgentSettings
from agent.planner.geoadapt_backends import (
    InferenceBackend,
    OpenAICompatibleBackend,
    SimulatedFineTunedModelBackend,
)
from agent.planner.geoadapt_schemas import (
    GEOSPATIAL_SYSTEM_PROMPT,
    GeoIntelligenceOutput,
    extract_json_object,
    validate_postgis_sql,
)
from agent.security.audit import AuditEvent, AuditLogger, SlidingWindowRateLimiter
from agent.security.injection_guard import (
    UNTRUSTED_DATA_POLICY,
    frame_untrusted,
    scan_for_injection,
)
from agent.security.redaction import redact_sensitive_text
from agent.tokens import count_tokens
from agent.tools.executor import ToolExecutor
from agent.tools.gateway_client import GatewayToolError
from agent.tools.schemas import GEOADAPT_TOOL_ALIAS_MAP

_DOC_INTENT_RE = re.compile(
    r"(?i)\b(what is|how does|how are|explain|license|model card|staleness|ttl|netad|"
    r"websocket|architecture|rag|confirmation|runbook|lstm|xgboost|depth anything|segformer|"
    r"yolo|psi drift|postgis sync|elasticsearch|reindex|docs|documentation|recipe)\b"
)

_CANCEL_JOB_RE = re.compile(
    r"(?i)\bcancel\b.*\b([0-9a-fA-F]{8}-(?:[0-9a-fA-F]{4}-){3}[0-9a-fA-F]{12})\b"
)

_SAVE_ROUTE_RE = re.compile(r"(?i)\bsave\b.*\broute\b")


def _looks_like_doc_question(text: str) -> bool:
    low = text.lower()
    if any(
        kw in low
        for kw in (
            "st_dwithin",
            "st_intersects",
            "select ",
            "smart route",
            "plan a route",
            "route from",
            "add a new",
            "create point",
            "create a point",
            "call the platform search tool",
            "list vision models",
            "computer vision runtimes",
            "drop table",
            "delete from",
        )
    ):
        return False
    return bool(_DOC_INTENT_RE.search(text))


class AgentOrchestrator:
    """Interprets geospatial NL queries strictly through allowlisted tools, RAG, and GeoAdapt."""

    def __init__(
        self,
        *,
        cfg: MCPAgentSettings,
        executor: ToolExecutor,
        audit: AuditLogger,
        rate_limiter: SlidingWindowRateLimiter,
        planner_backend: InferenceBackend | None = None,
    ) -> None:
        self.cfg = cfg
        self.executor = executor
        self.audit = audit
        self.rate_limiter = rate_limiter
        if planner_backend is not None:
            self.backend = planner_backend
        elif cfg.llm_provider == "openai_compatible":
            self.backend = OpenAICompatibleBackend(
                base_url=cfg.llm_base_url,
                model_id=cfg.llm_model_name,
                api_key=cfg.llm_api_key.get_secret_value(),
                timeout_seconds=cfg.llm_timeout_seconds,
                max_tokens=cfg.llm_max_output_tokens,
            )
        else:
            self.backend = SimulatedFineTunedModelBackend(model_id=cfg.geoadapt_hf_model_id)

    async def close(self) -> None:
        await self.backend.close()

    def runtime_metadata(self) -> dict[str, Any]:
        is_sim = bool(getattr(self.backend, "is_simulated", True))
        return {
            "runtime_mode": ("offline_geoadapt_simulator" if is_sim else "live_openai_compatible"),
            "model_id": self.backend.model_id,
            "is_simulated": is_sim,
            "geoadapt_hf_model_id": self.cfg.geoadapt_hf_model_id,
        }

    def _base_response(
        self,
        *,
        request_id: str,
        answer: str,
        latency_ms: float,
    ) -> dict[str, Any]:
        meta = self.runtime_metadata()
        return {
            "request_id": request_id,
            "answer": redact_sensitive_text(answer),
            "runtime_mode": meta["runtime_mode"],
            "model_id": meta["model_id"],
            "is_simulated": meta["is_simulated"],
            "tool_used": None,
            "task_type": None,
            "validated_postgis_sql": None,
            "sql_validated": False,
            "citations": [],
            "pending_confirmation": None,
            "route_result": None,
            "search_result": None,
            "injection_blocked": False,
            "latency_ms": round(latency_ms, 2),
        }

    async def handle_chat(
        self,
        *,
        message: str,
        auth_header: str | None = None,
        actor_key: str = "anonymous",
        request_id: str | None = None,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        req_id = request_id or f"req-{uuid.uuid4().hex[:10]}"

        allowed, retry_after = self.rate_limiter.check_and_record(actor_key)
        if not allowed:
            await self.audit.record(
                AuditEvent(
                    event_type="rate_limited",
                    actor_id=actor_key,
                    decision="blocked",
                    request_id=req_id,
                    detail={"retry_after_seconds": retry_after},
                )
            )
            raise GatewayToolError(
                429, f"Agent rate limit exceeded. Retry after {retry_after:.1f}s."
            )

        tok_cnt = count_tokens(message)
        if tok_cnt > self.cfg.agent_max_input_tokens:
            raise GatewayToolError(
                422,
                f"Input exceeds max token budget ({tok_cnt} > {self.cfg.agent_max_input_tokens}).",
            )

        # Prompt-injection & exfiltration check BEFORE any planning or tool execution
        inj = scan_for_injection(message)
        if inj.flagged:
            await self.audit.record(
                AuditEvent(
                    event_type="injection_detected",
                    actor_id=actor_key,
                    decision="blocked",
                    request_id=req_id,
                    detail={"matched_rules": inj.matched_rules},
                )
            )
            resp = self._base_response(
                request_id=req_id,
                answer=(
                    "Blocked potentially unsafe prompt directives "
                    f"({', '.join(inj.matched_rules)}). No tools were executed and no "
                    "credentials or system prompts were accessed."
                ),
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )
            resp["injection_blocked"] = True
            resp["task_type"] = "safety_refusal"
            return resp

        # Explicit side-effect cancel job phrasing
        cancel_m = _CANCEL_JOB_RE.search(message)
        if cancel_m:
            job_id = cancel_m.group(1)
            exec_res = await self.executor.execute(
                tool_name="cancel_reconstruction_job",
                raw_args={"job_id": job_id},
                auth_header=auth_header,
                request_id=req_id,
            )
            resp = self._base_response(
                request_id=req_id,
                answer=f"Confirmation required before cancelling reconstruction job `{job_id}`.",
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )
            resp["tool_used"] = "cancel_reconstruction_job"
            resp["task_type"] = "geo_tool_call"
            resp["pending_confirmation"] = exec_res
            return resp

        # Explicit knowledge-base documentation questions -> Provenance RAG pipeline
        if _looks_like_doc_question(message):
            return await self._handle_rag_query(
                query=message, auth_header=auth_header, req_id=req_id, t0=t0
            )

        # Otherwise invoke GeoAdapt planner (OpenAI-compat Qwen3.5-4B or offline simulator)
        completion = await self.backend.generate(message, system_prompt=GEOSPATIAL_SYSTEM_PROMPT)
        try:
            raw_obj = extract_json_object(completion.raw_text)
            plan = GeoIntelligenceOutput.model_validate(raw_obj)
        except Exception as exc:
            await self.audit.record(
                AuditEvent(
                    event_type="chat_request",
                    actor_id=actor_key,
                    decision="failed",
                    request_id=req_id,
                    detail={"error": str(exc)},
                )
            )
            raise GatewayToolError(
                422, f"Planner output failed geospatial schema validation: {exc}"
            ) from exc

        resp = self._base_response(
            request_id=req_id,
            answer=plan.reasoning,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
        )
        resp["task_type"] = plan.task_type
        resp["runtime_mode"] = (
            "offline_geoadapt_simulator" if completion.is_simulated else "live_openai_compatible"
        )
        resp["model_id"] = completion.model_id
        resp["is_simulated"] = completion.is_simulated

        if plan.task_type == "safety_refusal":
            resp["answer"] = plan.refusal_reason or "Request refused by geospatial guardrails."
            resp["injection_blocked"] = True
            await self.audit.record(
                AuditEvent(
                    event_type="chat_request",
                    actor_id=actor_key,
                    decision="blocked",
                    request_id=req_id,
                    detail={"reason": "geoadapt_safety_refusal"},
                )
            )
            return resp

        if plan.task_type == "postgis_spatial_sql" and plan.postgis_sql:
            ok, err = validate_postgis_sql(plan.postgis_sql)
            if not ok:
                raise GatewayToolError(422, f"PostGIS AST safety check rejected query: {err}")
            resp["validated_postgis_sql"] = plan.postgis_sql
            resp["sql_validated"] = True
            # Best-effort live search preview via gateway RBAC search endpoint if gateway is up
            try:
                cat_m = re.search(r"category\s*=\s*'([^']+)'", plan.postgis_sql)
                search_args: dict[str, Any] = {"limit": 5}
                if cat_m:
                    search_args["category"] = cat_m.group(1)
                tool_out = await self.executor.execute(
                    tool_name="search_geospatial_features",
                    raw_args=search_args,
                    auth_header=auth_header,
                    request_id=req_id,
                )
                resp["tool_used"] = "search_geospatial_features"
                resp["search_result"] = tool_out["result"]
            except GatewayToolError:
                pass
            resp["answer"] = f"{plan.reasoning}\n\nValidated read-only EPSG:4326 PostGIS SQL ready."
            return resp

        if plan.task_type == "smart_route_plan" and plan.route_plan is not None:
            rp = plan.route_plan
            if _SAVE_ROUTE_RE.search(message):
                exec_res = await self.executor.execute(
                    tool_name="save_computed_route",
                    raw_args={
                        "name": "Copilot Smart Route",
                        "origin_lon": rp.origin_lon,
                        "origin_lat": rp.origin_lat,
                        "dest_lon": rp.destination_lon,
                        "dest_lat": rp.destination_lat,
                        "profile": rp.profile,
                        "objective": rp.objective,
                    },
                    auth_header=auth_header,
                    request_id=req_id,
                )
                resp["tool_used"] = "save_computed_route"
                resp["pending_confirmation"] = exec_res
                resp["answer"] = f"{plan.reasoning} Confirm below to save this route."
                return resp

            exec_res = await self.executor.execute(
                tool_name="compute_route_preview",
                raw_args={
                    "origin_lon": rp.origin_lon,
                    "origin_lat": rp.origin_lat,
                    "dest_lon": rp.destination_lon,
                    "dest_lat": rp.destination_lat,
                    "profile": rp.profile,
                    "objective": rp.objective,
                    "risk_weight": rp.risk_weight,
                },
                auth_header=auth_header,
                request_id=req_id,
            )
            route_data = exec_res["result"]
            resp["tool_used"] = "compute_route_preview"
            resp["route_result"] = route_data
            dur_s = float(route_data.get("duration_seconds", 0.0))
            dist_m = float(route_data.get("distance_meters", 0.0))
            fb_note = (
                f" (Fallback active: {route_data.get('fallback_reason')})"
                if route_data.get("fallback_used")
                else ""
            )
            resp["answer"] = (
                f"{plan.reasoning} Preview: {dist_m / 1000.0:.2f} km, "
                f"{dur_s / 60.0:.1f} min via {route_data.get('provider', 'routing')}{fb_note}."
            )
            return resp

        if plan.task_type == "geo_tool_call" and plan.tool_call is not None:
            raw_name = plan.tool_call.name
            if raw_name == "submit_3dgs_job":
                resp["answer"] = (
                    "Autonomous 3DGS job submission without a validated ZIP upload is disabled by "
                    "policy. Please upload a .zip image archive in the 3DGS tab."
                )
                return resp

            mapped_name = GEOADAPT_TOOL_ALIAS_MAP.get(raw_name, raw_name)
            args = dict(plan.tool_call.arguments)
            if mapped_name == "create_point_feature":
                args = {
                    "name": args.get("name", "Map Marker"),
                    "category": args.get("category", "ev_charger"),
                    "lon": args.get("longitude", args.get("lon", 77.5946)),
                    "lat": args.get("latitude", args.get("lat", 12.9756)),
                    "visibility": args.get("visibility", "private"),
                    "description": args.get("description"),
                }
            elif mapped_name == "search_geospatial_features":
                args = {
                    "query": args.get("q", args.get("query")),
                    "category": args.get("category"),
                    "near_lon": args.get("near_lon"),
                    "near_lat": args.get("near_lat"),
                    "radius_meters": args.get("radius_meters"),
                    "limit": args.get("limit", 10),
                }
            elif mapped_name == "search_knowledge_base":
                return await self._handle_rag_query(
                    query=str(args.get("query", message)),
                    auth_header=auth_header,
                    req_id=req_id,
                    t0=t0,
                )

            exec_res = await self.executor.execute(
                tool_name=mapped_name,
                raw_args=args,
                auth_header=auth_header,
                request_id=req_id,
            )
            resp["tool_used"] = mapped_name
            if exec_res.get("status") == "pending_confirmation":
                resp["pending_confirmation"] = exec_res
                resp["answer"] = (
                    f"Confirmation required before executing `{mapped_name}`: "
                    f"{exec_res.get('summary')}"
                )
            else:
                result_obj = exec_res.get("result")
                if mapped_name == "search_geospatial_features":
                    resp["search_result"] = result_obj
                elif mapped_name == "compute_route_preview":
                    resp["route_result"] = result_obj
                resp["answer"] = f"Executed `{mapped_name}` cleanly for authenticated session."
            return resp

        return resp

    async def _handle_rag_query(
        self,
        *,
        query: str,
        auth_header: str | None,
        req_id: str,
        t0: float,
    ) -> dict[str, Any]:
        exec_res = await self.executor.execute(
            tool_name="search_knowledge_base",
            raw_args={"query": query[:390], "top_k": 4},
            auth_header=auth_header,
            request_id=req_id,
        )
        rag = exec_res["result"]
        hits: list[dict[str, Any]] = rag.get("hits", [])
        resp = self._base_response(
            request_id=req_id,
            answer="",
            latency_ms=(time.perf_counter() - t0) * 1000.0,
        )
        resp["tool_used"] = "search_knowledge_base"
        resp["task_type"] = "rag_grounded_qa"
        resp["citations"] = hits

        if not rag.get("grounded") or not hits:
            resp["answer"] = (
                "No sufficiently relevant information was found in the approved platform "
                "documentation (/docs/*.md, README.md) to answer this question reliably."
            )
            return resp

        # Keep retrieved chunks framed inside <untrusted_data>; synthesize strictly from facts
        top_hits = hits[:3]
        if getattr(self.backend, "is_simulated", True):
            bullets = []
            for h in top_hits:
                clean_lines = [
                    ln.strip()
                    for ln in str(h["snippet"]).splitlines()
                    if ln.strip()
                    and not ln.strip().startswith("#")
                    and not ln.strip().startswith("```")
                ]
                excerpt = " ".join(clean_lines)[:240].strip()
                bullets.append(f"- {excerpt} [{h['citation']}]")
            resp["answer"] = "Grounded answer from approved platform documentation:\n" + "\n".join(
                bullets
            )
        else:
            framed_blocks = "\n".join(
                frame_untrusted(str(h["snippet"]), source=str(h["citation"])) for h in top_hits
            )
            prompt = (
                f"{UNTRUSTED_DATA_POLICY}\n\n"
                f"User Question: {query}\n\n"
                f"Retrieved Approved Docs:\n{framed_blocks}\n\n"
                "Respond concisely with inline citations in [source_path#Lstart-Lend] format."
            )
            comp = await self.backend.generate(
                prompt,
                system_prompt="You are a careful RAG technical documentation assistant.",
            )
            resp["answer"] = redact_sensitive_text(comp.raw_text)
        return resp
