"""Deterministic heading-aware markdown chunking with provenance."""

import hashlib
import re
from dataclasses import dataclass

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.*?)\s*#*\s*$")


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    file_path: str
    section_heading: str
    text: str
    doc_sha256: str
    ordinal: int


def sha256_hex(data: bytes | str) -> str:
    raw = data.encode("utf-8") if isinstance(data, str) else data
    return hashlib.sha256(raw).hexdigest()


def _split_sections(markdown: str) -> list[tuple[str, str]]:
    sections: list[tuple[str, list[str]]] = [("(document start)", [])]
    in_fence = False
    stack: list[str] = []
    for line in markdown.splitlines():
        if line.lstrip().startswith("```"):
            in_fence = not in_fence
        match = None if in_fence else _HEADING_RE.match(line)
        if match:
            level = len(match.group(1))
            stack = stack[: level - 1] + [match.group(2)]
            sections.append((" > ".join(stack), []))
        else:
            sections[-1][1].append(line)
    return [(h, "\n".join(body).strip()) for h, body in sections if "\n".join(body).strip()]


def _pack(text: str, max_chars: int, overlap: int) -> list[str]:
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    pieces: list[str] = []
    for para in paragraphs:
        while len(para) > max_chars:
            cut = para.rfind(" ", 0, max_chars)
            cut = cut if cut > max_chars // 2 else max_chars
            pieces.append(para[:cut].strip())
            para = para[max(cut - overlap, 1) :].strip()
        if para:
            pieces.append(para)
    chunks: list[str] = []
    current = ""
    for piece in pieces:
        if current and len(current) + len(piece) + 2 > max_chars:
            chunks.append(current)
            tail = current[-overlap:] if overlap else ""
            current = (tail + "\n\n" + piece).strip() if tail else piece
        else:
            current = f"{current}\n\n{piece}".strip() if current else piece
    if current:
        chunks.append(current)
    return chunks


def chunk_markdown(
    file_path: str, markdown: str, max_chars: int = 900, overlap: int = 120
) -> list[Chunk]:
    doc_sha = sha256_hex(markdown)
    result: list[Chunk] = []
    ordinal = 0
    for heading, body in _split_sections(markdown):
        for text in _pack(body, max_chars, overlap):
            chunk_id = sha256_hex(f"{file_path}|{heading}|{ordinal}|{text}")[:16]
            result.append(Chunk(chunk_id, file_path, heading, text, doc_sha, ordinal))
            ordinal += 1
    return result
