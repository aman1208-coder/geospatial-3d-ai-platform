"""Single-use, user/tool/argument-bound confirmation tokens for side-effect tool calls."""

import hashlib
import json
import secrets
import time
from dataclasses import dataclass
from typing import Any

import redis.asyncio as aioredis
from redis.exceptions import RedisError


class ConfirmationError(PermissionError):
    """Raised when a confirmation token is missing, expired, replayed, or mismatched."""


@dataclass(frozen=True)
class PendingConfirmation:
    token: str
    user_id: str
    tool_name: str
    args_sha256: str
    expires_at_epoch: float
    summary: str


def canonical_args_digest(tool_name: str, args: dict[str, Any]) -> str:
    """Deterministic SHA-256 over tool name + canonical JSON args (excluding the token itself)."""
    filtered = {k: v for k, v in args.items() if k != "confirmation_token"}
    payload = json.dumps({"tool": tool_name, "args": filtered}, sort_keys=True, default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class ConfirmationStore:
    """Redis-backed (with in-process fallback) atomic mint/consume of confirmation tokens."""

    KEY_PREFIX = "mcp:confirm:"

    def __init__(
        self,
        *,
        redis_client: aioredis.Redis | None = None,
        redis_url: str | None = None,
        ttl_seconds: int = 300,
    ) -> None:
        if redis_client is not None:
            self._redis: aioredis.Redis | None = redis_client
        elif redis_url:
            self._redis = aioredis.from_url(
                redis_url, decode_responses=True, socket_connect_timeout=1.0, socket_timeout=1.0
            )
        else:
            self._redis = None
        self.ttl_seconds = ttl_seconds
        self._memory: dict[str, dict[str, Any]] = {}

    async def mint(
        self,
        *,
        user_id: str,
        tool_name: str,
        args: dict[str, Any],
        summary: str,
    ) -> PendingConfirmation:
        token = f"cfm_{secrets.token_urlsafe(16)}"
        digest = canonical_args_digest(tool_name, args)
        expires = time.time() + self.ttl_seconds
        record = {
            "user_id": user_id,
            "tool_name": tool_name,
            "args_sha256": digest,
            "expires_at_epoch": expires,
            "summary": summary,
        }
        stored = False
        if self._redis is not None:
            try:
                await self._redis.setex(
                    f"{self.KEY_PREFIX}{token}", self.ttl_seconds, json.dumps(record)
                )
                stored = True
            except (RedisError, OSError):
                stored = False
        if not stored:
            self._memory[token] = record
        return PendingConfirmation(token=token, **record)

    async def _pop_record(self, token: str) -> dict[str, Any] | None:
        if self._redis is not None:
            try:
                key = f"{self.KEY_PREFIX}{token}"
                pipe = self._redis.pipeline(transaction=True)
                pipe.get(key)
                pipe.delete(key)
                raw, _deleted = await pipe.execute()
                if isinstance(raw, str):
                    return dict(json.loads(raw))
            except (RedisError, OSError):
                pass
        return self._memory.pop(token, None)

    async def consume(
        self,
        *,
        token: str,
        user_id: str,
        tool_name: str,
        args: dict[str, Any],
    ) -> PendingConfirmation:
        """Atomically consume a token; any mismatch burns the token and fails closed."""
        if not token or not token.startswith("cfm_"):
            raise ConfirmationError("Missing or malformed confirmation token.")
        record = await self._pop_record(token)
        if record is None:
            raise ConfirmationError("Confirmation token is invalid, expired, or already used.")
        if time.time() > float(record["expires_at_epoch"]):
            raise ConfirmationError("Confirmation token has expired.")
        if record["user_id"] != user_id:
            raise ConfirmationError("Confirmation token was issued to a different user.")
        if record["tool_name"] != tool_name:
            raise ConfirmationError("Confirmation token was issued for a different tool.")
        if record["args_sha256"] != canonical_args_digest(tool_name, args):
            raise ConfirmationError("Tool arguments changed after confirmation was requested.")
        return PendingConfirmation(token=token, **record)
