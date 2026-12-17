"""Secret, JWT, Bearer header, and API key redactor for logs, prompts, and error payloads."""

import re
from typing import Any

_BEARER_RE = re.compile(r"(?i)\bBearer\s+[A-Za-z0-9\-._~+/]+=*")
_JWT_RE = re.compile(r"\beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\b")
_API_KEY_RE = re.compile(
    r"\b(?:sk-[A-Za-z0-9_-]{12,}|AIza[A-Za-z0-9_-]{20,}|ghp_[A-Za-z0-9]{20,})\b"
)
_KV_SECRET_RE = re.compile(
    r"(?i)\b(api[_-]?key|secret|password|access[_-]?token|refresh[_-]?token)\s*[:=]\s*([^\s,;\"']+)"
)

SENSITIVE_FIELD_NAMES: frozenset[str] = frozenset(
    {
        "authorization",
        "access_token",
        "refresh_token",
        "password",
        "secret",
        "api_key",
        "llm_api_key",
        "jwt_secret_key",
    }
)


def redact_sensitive_text(text: str) -> str:
    """Scrub Bearer tokens, JWTs, API keys, and key=value secrets from arbitrary text."""
    if not text:
        return text
    out = _BEARER_RE.sub("Bearer [REDACTED_TOKEN]", text)
    out = _JWT_RE.sub("[REDACTED_JWT]", out)
    out = _API_KEY_RE.sub("[REDACTED_API_KEY]", out)
    out = _KV_SECRET_RE.sub(r"\1=[REDACTED_SECRET]", out)
    return out


def redact_structure(value: Any) -> Any:
    """Recursively sanitize dicts/lists before writing audit logs or returning safe errors."""
    if isinstance(value, str):
        return redact_sensitive_text(value)
    if isinstance(value, dict):
        cleaned: dict[str, Any] = {}
        for k, v in value.items():
            key_lower = str(k).lower()
            if key_lower in SENSITIVE_FIELD_NAMES:
                cleaned[str(k)] = "[REDACTED]"
            elif key_lower == "confirmation_token" and isinstance(v, str) and v:
                cleaned[str(k)] = f"{v[:7]}***[REDACTED]"
            else:
                cleaned[str(k)] = redact_structure(v)
        return cleaned
    if isinstance(value, list | tuple):
        return [redact_structure(item) for item in value]
    return value
