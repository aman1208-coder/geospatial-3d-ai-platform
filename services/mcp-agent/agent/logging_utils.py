"""Structured JSON audit logging with secret/token redaction."""

import json
import logging
import re
import time
from typing import Any

_JWT_RE = re.compile(r"eyJ[A-Za-z0-9_-]{5,}\.[A-Za-z0-9_-]{5,}\.[A-Za-z0-9_-]{5,}")
_BEARER_RE = re.compile(r"(?i)bearer\s+[A-Za-z0-9._~+/=-]{8,}")
_KEY_RE = re.compile(r"\b(?:sk|pk|rk)-[A-Za-z0-9_-]{12,}")
_SENSITIVE_KEYS = {
    "authorization",
    "token",
    "password",
    "secret",
    "api_key",
    "llm_api_key",
    "confirmation_token",
    "access_token",
    "refresh_token",
}

REDACTED = "[REDACTED]"


def redact_text(text: str) -> str:
    text = _JWT_RE.sub(REDACTED, text)
    text = _BEARER_RE.sub(f"Bearer {REDACTED}", text)
    return _KEY_RE.sub(REDACTED, text)


def redact(value: Any) -> Any:
    if isinstance(value, dict):
        return {
            k: (REDACTED if str(k).lower() in _SENSITIVE_KEYS else redact(v))
            for k, v in value.items()
        }
    if isinstance(value, list | tuple):
        return [redact(v) for v in value]
    if isinstance(value, str):
        return redact_text(value)
    return value


_audit_logger = logging.getLogger("mcp_agent.audit")


def audit(event: str, **fields: Any) -> dict[str, Any]:
    """Emit one structured JSON audit record (always redacted) and return it."""
    record = {"ts": round(time.time(), 3), "event": event, **redact(fields)}
    _audit_logger.info(json.dumps(record, default=str, sort_keys=True))
    return record
