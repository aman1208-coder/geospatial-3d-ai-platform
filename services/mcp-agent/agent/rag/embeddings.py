"""Deterministic offline hashed embeddings (no model downloads; stable across machines)."""

import re
import zlib

import numpy as np

DIM = 384
_TOKEN_RE = re.compile(r"[a-z0-9_]+")
_STOP = frozenset(
    "a an and are as at be by for from has have in is it of on or that the this to was "
    "were will with what how do does can i me my you your".split()
)


def _tokens(text: str) -> list[str]:
    return [t for t in _TOKEN_RE.findall(text.lower()) if t not in _STOP and len(t) > 1]


def embed_text(text: str, dim: int = DIM) -> np.ndarray:
    vec = np.zeros(dim, dtype=np.float32)
    toks = _tokens(text)
    counts: dict[str, float] = {}
    for tok in toks:
        counts[tok] = counts.get(tok, 0.0) + 1.0
    for a, b in zip(toks, toks[1:], strict=False):
        counts[f"{a}_{b}"] = counts.get(f"{a}_{b}", 0.0) + 0.5
    for tok, count in counts.items():
        h = zlib.crc32(tok.encode("utf-8"))
        sign = 1.0 if (h >> 31) & 1 else -1.0
        vec[h % dim] += sign * (1.0 + np.log(count))
    norm = float(np.linalg.norm(vec))
    return vec / norm if norm > 0 else vec


def embed_many(texts: list[str]) -> np.ndarray:
    if not texts:
        return np.zeros((0, DIM), dtype=np.float32)
    return np.stack([embed_text(t) for t in texts]).astype(np.float32)
