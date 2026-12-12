"""Ingestion (approved docs only) and retrieval with citations."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from agent.logging_utils import audit
from agent.rag.chunking import Chunk, chunk_markdown, sha256_hex
from agent.rag.embeddings import embed_many, embed_text
from agent.rag.store import VectorStore


@dataclass(frozen=True)
class Citation:
    file_path: str
    section_heading: str
    chunk_id: str
    score: float
    doc_sha256: str
    snippet: str

    def label(self) -> str:
        return f"{self.file_path}#{self.section_heading}"


def approved_documents(root: Path) -> list[Path]:
    """Only README.md, docs/*.md and docs/model-cards/*.md; never user-supplied paths."""
    root = root.resolve()
    found: list[Path] = []
    readme = root / "README.md"
    if readme.is_file():
        found.append(readme)
    for pattern in ("docs/*.md", "docs/model-cards/*.md"):
        found.extend(sorted(p for p in root.glob(pattern) if p.is_file()))
    return sorted({p for p in found if not p.is_symlink() and root in p.resolve().parents})


class RagPipeline:
    def __init__(self, store: VectorStore, docs_root: str | Path, max_chars: int, overlap: int):
        self.store = store
        self.root = Path(docs_root)
        self.max_chars = max_chars
        self.overlap = overlap

    def ingest(self, force: bool = False) -> dict[str, object]:
        root = self.root.resolve()
        paths = approved_documents(root)
        new_docs: dict[str, str] = {}
        kept: list[Chunk] = []
        fresh: list[Chunk] = []
        added: list[str] = []
        unchanged: list[str] = []
        for path in paths:
            rel = path.relative_to(root).as_posix()
            content = path.read_text(encoding="utf-8")
            sha = sha256_hex(content)
            new_docs[rel] = sha
            if not force and self.store.documents.get(rel) == sha:
                kept.extend(c for c in self.store.chunks if c.file_path == rel)
                unchanged.append(rel)
            else:
                fresh.extend(chunk_markdown(rel, content, self.max_chars, self.overlap))
                added.append(rel)
        removed = sorted(set(self.store.documents) - set(new_docs))
        old_by_id = {c.chunk_id: i for i, c in enumerate(self.store.chunks)}
        parts = [self.store.vectors[old_by_id[c.chunk_id]] for c in kept]
        all_chunks = kept + fresh
        blocks = [embed_many([c.text for c in fresh])]
        if parts:
            blocks.insert(0, np.stack(parts))
        matrix = np.vstack(blocks).astype(np.float32)
        self.store.replace(all_chunks, matrix, new_docs)
        report = {
            "documents_total": len(new_docs),
            "ingested": added,
            "unchanged": unchanged,
            "removed": removed,
            "chunks_total": len(all_chunks),
        }
        audit("rag.ingest", **{k: v for k, v in report.items() if k != "ingested"})
        return report

    def retrieve(self, query: str, top_k: int, min_score: float) -> list[Citation]:
        hits = self.store.search(embed_text(query), top_k)
        return [
            Citation(c.file_path, c.section_heading, c.chunk_id, round(s, 4), c.doc_sha256, c.text)
            for c, s in hits
            if s >= min_score
        ]
