"""Single-use confirmation tokens for write/side-effect tools."""

import hashlib
import hmac
import json
import secrets
import time
import uuid
from dataclasses import dataclass
from typing import Any

from agent.resilience import ForbiddenError, NotFoundError
from agent.state import StateStore


@dataclass
class PendingAction:
    action_id: str
    tool: str
    arguments: dict[str, Any]
    user_id: str


@dataclass
class Proposal:
    action_id: str
    confirmation_token: str
    expires_at: float


def _digest(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


class ConfirmationService:
    def __init__(self, store: StateStore, ttl_seconds: int) -> None:
        self._store = store
        self._ttl = ttl_seconds

    async def propose(self, user_id: str, tool: str, arguments: dict[str, Any]) -> Proposal:
        action_id = str(uuid.uuid4())
        token = secrets.token_urlsafe(32)
        record = {
            "tool": tool,
            "arguments": arguments,
            "user_id": user_id,
            "token_sha256": _digest(token),
        }
        await self._store.set(f"action:{action_id}", json.dumps(record), self._ttl)
        return Proposal(action_id, token, time.time() + self._ttl)

    async def consume(self, action_id: str, token: str, user_id: str) -> PendingAction:
        """Atomically burn the action. A wrong token or wrong user also burns it (no oracle)."""
        raw = await self._store.getdel(f"action:{action_id}")
        if raw is None:
            raise NotFoundError("Action not found, expired, or already used.")
        record = json.loads(raw)
        if not hmac.compare_digest(record["token_sha256"], _digest(token)):
            raise ForbiddenError("Invalid confirmation token.")
        if not hmac.compare_digest(record["user_id"], user_id):
            raise ForbiddenError("This action belongs to a different user.")
        return PendingAction(action_id, record["tool"], record["arguments"], record["user_id"])

    async def peek_tool(self, action_id: str) -> str | None:
        raw = await self._store.get(f"action:{action_id}")
        return json.loads(raw)["tool"] if raw else None

    async def reject(self, action_id: str, token: str, user_id: str) -> None:
        await self.consume(action_id, token, user_id)
