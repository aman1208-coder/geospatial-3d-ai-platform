"""Token counting helper using tiktoken `cl100k_base` with an offline regex fallback."""

import re
from functools import lru_cache
from typing import Any

_WORDISH_RE = re.compile(r"\w+|[^\w\s]")


@lru_cache(maxsize=1)
def _load_encoding() -> Any | None:
    try:
        import tiktoken

        return tiktoken.get_encoding("cl100k_base")
    except Exception:
        return None


def count_tokens(text: str) -> int:
    """Count tokens with tiktoken when available; otherwise approximate with word/punct units."""
    if not text:
        return 0
    enc = _load_encoding()
    if enc is not None:
        return len(enc.encode(text, disallowed_special=()))
    return len(_WORDISH_RE.findall(text))


def truncate_to_tokens(text: str, max_tokens: int) -> str:
    enc = _load_encoding()
    if enc is not None:
        ids = enc.encode(text, disallowed_special=())
        if len(ids) <= max_tokens:
            return text
        return str(enc.decode(ids[:max_tokens]))
    parts = _WORDISH_RE.findall(text)
    return " ".join(parts[:max_tokens])
