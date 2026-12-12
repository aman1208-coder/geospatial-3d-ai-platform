"""Local persistent vector store (JSON metadata + .npy matrix, atomic writes)."""

import json
import os
import tempfile
from dataclasses import asdict
from pathlib import Path

import numpy as np

from agent.rag.chunking import Chunk
from agent.rag.embeddings import DIM


class VectorStore:
    def __init__(self, directory: str | Path) -> None:
        self.dir = Path(directory)
        self.chunks: list[Chunk] = []
        self.vectors = np.zeros((0, DIM), dtype=np.float32)
        self.documents: dict[str, str] = {}  # file_path -> sha256
        self.load()

    @property
    def _meta_path(self) -> Path:
        return self.dir / "index.json"

    @property
    def _vec_path(self) -> Path:
        return self.dir / "vectors.npy"

    def load(self) -> None:
        if not (self._meta_path.exists() and self._vec_path.exists()):
            return
        meta = json.loads(self._meta_path.read_text(encoding="utf-8"))
        self.chunks = [Chunk(**c) for c in meta["chunks"]]
        self.documents = dict(meta["documents"])
        self.vectors = np.load(self._vec_path)

    def replace(self, chunks: list[Chunk], vectors: np.ndarray, documents: dict[str, str]) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        meta = {"chunks": [asdict(c) for c in chunks], "documents": documents}
        fd, tmp_meta = tempfile.mkstemp(dir=self.dir, suffix=".json")
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(meta, fh, sort_keys=True)
        fd2, tmp_vec = tempfile.mkstemp(dir=self.dir, suffix=".npy")
        with os.fdopen(fd2, "wb") as fh:
            np.save(fh, vectors.astype(np.float32))
        os.replace(tmp_vec, self._vec_path)
        os.replace(tmp_meta, self._meta_path)
        self.chunks, self.vectors, self.documents = chunks, vectors, documents

    def search(self, query_vec: np.ndarray, top_k: int) -> list[tuple[Chunk, float]]:
        if not self.chunks:
            return []
        scores = self.vectors @ query_vec
        order = np.argsort(-scores, kind="stable")[:top_k]
        return [(self.chunks[i], float(scores[i])) for i in order]
