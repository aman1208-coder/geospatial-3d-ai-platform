"""Approved-corpus markdown loader with path allowlisting and line-accurate provenance chunks."""

import hashlib
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from agent.tokens import count_tokens

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
MAX_SOURCE_FILE_BYTES = 512 * 1024


class CorpusPolicyError(PermissionError):
    """Raised when a requested source falls outside the approved knowledge corpus."""


@dataclass(frozen=True)
class DocumentChunk:
    chunk_id: str
    source_path: str  # repo-relative POSIX path, e.g. docs/phase4-evaluation-and-ops.md
    section_heading: str
    start_line: int  # 1-based inclusive
    end_line: int  # 1-based inclusive
    text: str
    content_sha256: str
    token_count: int

    @property
    def citation(self) -> str:
        return f"{self.source_path}#L{self.start_line}-L{self.end_line}"

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["citation"] = self.citation
        return data


def resolve_approved_sources(corpus_root: Path) -> list[Path]:
    """Return the approved knowledge files: `README.md` and `docs/**/*.md` (no symlinks)."""
    root = corpus_root.resolve()
    candidates: list[Path] = []
    readme = root / "README.md"
    if readme.is_file():
        candidates.append(readme)
    docs_dir = root / "docs"
    if docs_dir.is_dir():
        candidates.extend(sorted(docs_dir.rglob("*.md")))

    approved: list[Path] = []
    for path in candidates:
        assert_path_is_approved(path, root)
        approved.append(path.resolve())
    return approved


def assert_path_is_approved(path: Path, corpus_root: Path) -> Path:
    """Reject traversal, symlinks, non-markdown, oversized, or out-of-allowlist files."""
    root = corpus_root.resolve()
    if path.is_symlink():
        raise CorpusPolicyError(f"Symlinked sources are not allowed: {path.name}")
    resolved = path.resolve()
    try:
        rel = resolved.relative_to(root)
    except ValueError as exc:
        raise CorpusPolicyError("Source path escapes the approved corpus root.") from exc

    rel_posix = rel.as_posix()
    is_readme = rel_posix == "README.md"
    is_doc = rel_posix.startswith("docs/") and resolved.suffix.lower() == ".md"
    if not (is_readme or is_doc):
        raise CorpusPolicyError(f"Source '{rel_posix}' is not in the approved knowledge allowlist.")
    if resolved.stat().st_size > MAX_SOURCE_FILE_BYTES:
        raise CorpusPolicyError(f"Source '{rel_posix}' exceeds the maximum ingest size.")
    return resolved


def chunk_markdown_file(
    path: Path,
    corpus_root: Path,
    *,
    max_tokens: int = 280,
    overlap_tokens: int = 40,
) -> list[DocumentChunk]:
    """Heading-aware line chunker that preserves exact 1-based line ranges for citations."""
    resolved = assert_path_is_approved(path, corpus_root)
    rel_path = resolved.relative_to(corpus_root.resolve()).as_posix()
    lines = resolved.read_text(encoding="utf-8", errors="replace").splitlines()

    # Split into heading-delimited sections first
    sections: list[tuple[str, int, list[str]]] = []
    current_heading = rel_path
    current_start = 1
    buffer: list[str] = []
    in_code_fence = False
    for idx, line in enumerate(lines, start=1):
        if line.strip().startswith("```"):
            in_code_fence = not in_code_fence
        match = None if in_code_fence else _HEADING_RE.match(line)
        if match and buffer:
            sections.append((current_heading, current_start, buffer))
            buffer = []
            current_start = idx
        if match:
            current_heading = match.group(2).strip()
        buffer.append(line)
    if buffer:
        sections.append((current_heading, current_start, buffer))

    chunks: list[DocumentChunk] = []
    for heading, sec_start, sec_lines in sections:
        line_tokens = [max(1, count_tokens(ln)) if ln.strip() else 0 for ln in sec_lines]
        i = 0
        while i < len(sec_lines):
            total = 0
            j = i
            while j < len(sec_lines) and (total + line_tokens[j] <= max_tokens or j == i):
                total += line_tokens[j]
                j += 1
            body = "\n".join(sec_lines[i:j]).strip()
            if body and any(ch.isalnum() for ch in body):
                start_line = sec_start + i
                end_line = sec_start + j - 1
                digest = hashlib.sha256(body.encode("utf-8")).hexdigest()
                chunks.append(
                    DocumentChunk(
                        chunk_id=f"{rel_path}:{start_line}-{end_line}:{digest[:10]}",
                        source_path=rel_path,
                        section_heading=heading,
                        start_line=start_line,
                        end_line=end_line,
                        text=body,
                        content_sha256=digest,
                        token_count=total,
                    )
                )
            if j >= len(sec_lines):
                break
            # Step back by overlap tokens (line granularity) while guaranteeing progress
            back_tokens = 0
            k = j
            while k > i + 1 and back_tokens < overlap_tokens:
                k -= 1
                back_tokens += line_tokens[k]
            i = max(i + 1, k)
    return chunks


def build_approved_corpus(
    corpus_root: Path,
    *,
    max_tokens: int = 280,
    overlap_tokens: int = 40,
) -> list[DocumentChunk]:
    chunks: list[DocumentChunk] = []
    for src in resolve_approved_sources(corpus_root):
        chunks.extend(
            chunk_markdown_file(
                src, corpus_root, max_tokens=max_tokens, overlap_tokens=overlap_tokens
            )
        )
    return chunks
