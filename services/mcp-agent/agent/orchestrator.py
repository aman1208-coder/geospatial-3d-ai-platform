"""Chat orchestration: guards, tool loop, confirmation proposals, grounded citations."""

import json
import uuid
from typing import Any

from agent.config import MCPAgentSettings
from agent.confirmation import ConfirmationService
from agent.gateway_client import GatewayClient
from agent.llm.base import LLMAdapter
from agent.logging_utils import audit
from agent.metrics import metrics
from agent.rag.pipeline import Citation, RagPipeline
from agent.resilience import (
    AgentError,
    AuthRequiredError,
    UserRateLimiter,
    ValidationFailure,
)
from agent.schemas import (
    ChatResponse,
    CitationModel,
    ConfirmationModel,
    ConfirmResponse,
    ToolTrace,
)
from agent.security.injection import (
    EXFIL_REFUSAL,
    SYSTEM_PROMPT,
    looks_like_exfiltration,
    neutralize,
    scrub_output,
    wrap_untrusted,
)
from agent.tools.registry import TOOLS, ToolContext, validate_args


class Orchestrator:
    def __init__(
        self,
        settings: MCPAgentSettings,
        gateway: GatewayClient,
        llm: LLMAdapter,
        rag: RagPipeline,
        confirmations: ConfirmationService,
        limiter: UserRateLimiter,
    ) -> None:
        self.s = settings
        self.gateway = gateway
        self.llm = llm
        self.rag = rag
        self.confirmations = confirmations
        self.limiter = limiter

    async def identify(self, bearer: str) -> dict[str, Any]:
        """Let the gateway authenticate the token; the agent trusts nothing it can't verify."""
        if not bearer:
            raise AuthRequiredError("Authorization bearer token is required.")
        me = await self.gateway.request("GET", "/api/v1/auth/me", bearer)
        return {"id": str(me["id"]), "role": str(me.get("role", "viewer"))}

    def _ctx(self, bearer: str, upload: tuple[str, bytes, str] | None = None) -> ToolContext:
        return ToolContext(self.gateway, bearer, self.rag, self.s.rag_min_score, upload=upload)

    def tool_descriptors(self) -> list[dict[str, Any]]:
        return [t.descriptor() for t in TOOLS.values()]

    async def chat(self, bearer: str, message: str) -> ChatResponse:
        user = await self.identify(bearer)
        await self.limiter.check(user["id"], "chat")
        metrics.inc("agent_chat_requests_total")
        if looks_like_exfiltration(message):
            metrics.inc("agent_blocked_total", reason="exfiltration")
            audit("chat.blocked", user_id=user["id"], reason="exfiltration")
            return ChatResponse(answer=EXFIL_REFUSAL, blocked=True, llm=self.llm.name)

        messages: list[dict[str, Any]] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": wrap_untrusted("user_message", message)},
        ]
        _, inj_hits = neutralize(message)
        if inj_hits:
            metrics.inc("agent_injection_neutralized_total", source="user")
        ctx = self._ctx(bearer)
        citations: dict[str, Citation] = {}
        traces: list[ToolTrace] = []
        descriptors = self.tool_descriptors()
        answer = ""

        for _ in range(self.s.max_tool_steps):
            result = await self.llm.complete(messages, descriptors)
            if not result.tool_calls:
                answer = result.text or ""
                break
            calls = result.tool_calls[:3]
            call_ids = [f"call_{uuid.uuid4().hex[:8]}" for _ in calls]
            messages.append(
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": i,
                            "type": "function",
                            "function": {"name": c.name, "arguments": json.dumps(c.arguments)},
                        }
                        for i, c in zip(call_ids, calls, strict=True)
                    ],
                }
            )
            for call_id, call in zip(call_ids, calls, strict=True):
                try:
                    spec, args = validate_args(call.name, call.arguments)
                except ValidationFailure as exc:
                    traces.append(ToolTrace(name=call.name, ok=False, kind="unknown"))
                    audit("tool.rejected", user_id=user["id"], tool=call.name, reason=exc.message)
                    messages.append(self._tool_msg(call_id, call.name, {"error": exc.message}))
                    continue
                if spec.kind == "write":
                    proposal = await self.confirmations.propose(
                        user["id"], spec.name, args.model_dump(mode="json")
                    )
                    metrics.inc("agent_write_proposed_total", tool=spec.name)
                    audit(
                        "tool.proposed",
                        user_id=user["id"],
                        tool=spec.name,
                        action_id=proposal.action_id,
                        arguments=args.model_dump(mode="json"),
                    )
                    traces.append(ToolTrace(name=spec.name, ok=True, kind="write"))
                    return ChatResponse(
                        answer=(
                            f"I've prepared `{spec.name}` but it will NOT run until you "
                            "explicitly approve it."
                        ),
                        tool_calls=traces,
                        confirmation=ConfirmationModel(
                            action_id=proposal.action_id,
                            tool=spec.name,
                            arguments=args.model_dump(mode="json"),
                            confirmation_token=proposal.confirmation_token,
                            expires_at=proposal.expires_at,
                            requires_file=spec.name == "submit_3dgs_job",
                        ),
                        llm=self.llm.name,
                    )
                try:
                    out = await spec.handler(args, ctx)
                    ok = True
                    audit("tool.executed", user_id=user["id"], tool=spec.name)
                except AuthRequiredError:
                    raise
                except AgentError as exc:
                    out, ok = {"error": exc.message}, False
                    audit("tool.failed", user_id=user["id"], tool=spec.name, error=exc.message)
                metrics.inc("agent_tool_calls_total", tool=spec.name, ok=str(ok).lower())
                traces.append(ToolTrace(name=spec.name, ok=ok, kind="read"))
                for c in ctx.last_citations or []:
                    citations[c.chunk_id] = c
                ctx.last_citations = None
                messages.append(self._tool_msg(call_id, spec.name, out))
        else:
            answer = "I couldn't finish within the allowed number of steps."

        answer = scrub_output(answer, [self.s.llm_api_key])
        cites = list(citations.values())
        if cites and not any(f"[{c.file_path}" in answer for c in cites):
            answer += " Sources: " + ", ".join(
                f"[{c.file_path}#{c.section_heading}]" for c in cites[:4]
            )
        return ChatResponse(
            answer=answer,
            citations=[CitationModel(**c.__dict__) for c in cites],
            tool_calls=traces,
            llm=self.llm.name,
        )

    @staticmethod
    def _tool_msg(call_id: str, name: str, payload: Any) -> dict[str, Any]:
        text = json.dumps(payload, default=str)[:12000]
        return {
            "role": "tool",
            "tool_call_id": call_id,
            "name": name,
            "content": wrap_untrusted("tool_result", text, source=name),
        }

    async def confirm(
        self,
        bearer: str,
        action_id: str,
        token: str,
        approve: bool,
        upload: tuple[str, bytes, str] | None = None,
    ) -> ConfirmResponse:
        user = await self.identify(bearer)
        await self.limiter.check(user["id"], "confirm")
        if not approve:
            pending = await self.confirmations.consume(action_id, token, user["id"])
            audit(
                "tool.rejected_by_user", user_id=user["id"], tool=pending.tool, action_id=action_id
            )
            return ConfirmResponse(action_id=action_id, tool=pending.tool, status="rejected")
        tool = await self.confirmations.peek_tool(action_id)
        if tool == "submit_3dgs_job" and upload is None:
            # Do not burn the token: the user can retry with the archive attached.
            raise ValidationFailure("Attach a .zip image archive to approve this job.")
        pending = await self.confirmations.consume(action_id, token, user["id"])
        spec, args = validate_args(pending.tool, pending.arguments)
        try:
            out = await spec.handler(args, self._ctx(bearer, upload))
        except AgentError as exc:
            audit(
                "tool.failed",
                user_id=user["id"],
                tool=spec.name,
                action_id=action_id,
                error=exc.message,
            )
            raise
        metrics.inc("agent_write_executed_total", tool=spec.name)
        audit("tool.executed", user_id=user["id"], tool=spec.name, action_id=action_id)
        return ConfirmResponse(action_id=action_id, tool=spec.name, status="executed", result=out)
