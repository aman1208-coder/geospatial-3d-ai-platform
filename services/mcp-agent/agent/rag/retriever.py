"""Hybrid lexical (BM25) + vector (TF-IDF n-gram cosine) retriever with provenance results."""

import logging
import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np

from agent.rag.corpus import DocumentChunk

logger = logging.getLogger(__name__)

_TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9_\-]*")
_STOPWORDS: frozenset[str] = frozenset(
    "a an and are as at be by can do does for from how i in is it of on or our should the "
    "this to was we what when where which who why will with you your me my".split()
)


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN_RE.findall(text.lower()) if t not in _STOPWORDS and len(t) > 1]


def char_ngrams(text: str, n: int = 3) -> list[str]:
    grams: list[str] = []
    for tok in tokenize(text):
        padded = f"#{tok}#"
        if len(padded) <= n:
            grams.append(padded)
        else:
            grams.extend(padded[i : i + n] for i in range(len(padded) - n + 1))
    return grams


@dataclass(frozen=True)
class RetrievedChunk:
    chunk: DocumentChunk
    score: float
    lexical_score: float
    vector_score: float
    rank: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "rank": self.rank,
            "score": round(self.score, 4),
            "lexical_score": round(self.lexical_score, 4),
            "vector_score": round(self.vector_score, 4),
            **self.chunk.to_dict(),
        }


class RetrieverProtocol(Protocol):
    backend_name: str

    def index(self, chunks: list[DocumentChunk]) -> int: ...

    def search(self, query: str, *, top_k: int = 4) -> list[RetrievedChunk]: ...

    @property
    def size(self) -> int: ...


class LocalHybridRetriever:
    """
    Deterministic offline retriever (no external embedding weights):
      score = 0.4 * saturate(BM25) + 0.6 * cosine(word TF-IDF ⊕ char-trigram TF-IDF)
    """

    backend_name = "local_hybrid_bm25_tfidf"

    def __init__(self, *, k1: float = 1.4, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self._chunks: list[DocumentChunk] = []
        self._doc_tokens: list[Counter[str]] = []
        self._doc_lens: np.ndarray = np.zeros(0)
        self._avg_len = 1.0
        self._df: Counter[str] = Counter()
        self._vocab: dict[str, int] = {}
        self._idf_vec: np.ndarray = np.zeros(0)
        self._doc_matrix: np.ndarray = np.zeros((0, 0))

    @property
    def size(self) -> int:
        return len(self._chunks)

    def _features(self, text: str) -> Counter[str]:
        feats: Counter[str] = Counter(f"w:{t}" for t in tokenize(text))
        feats.update(f"c:{g}" for g in char_ngrams(text))
        return feats

    def index(self, chunks: list[DocumentChunk]) -> int:
        self._chunks = list(chunks)
        searchable = [f"{c.section_heading}\n{c.source_path}\n{c.text}" for c in self._chunks]
        self._doc_tokens = [Counter(tokenize(t)) for t in searchable]
        self._doc_lens = np.asarray([sum(c.values()) for c in self._doc_tokens], dtype=np.float64)
        self._avg_len = float(self._doc_lens.mean()) if len(self._doc_lens) else 1.0
        self._df = Counter()
        for toks in self._doc_tokens:
            self._df.update(toks.keys())

        feature_counts = [self._features(t) for t in searchable]
        feat_df: Counter[str] = Counter()
        for fc in feature_counts:
            feat_df.update(fc.keys())
        self._vocab = {f: i for i, f in enumerate(sorted(feat_df))}
        n_docs = max(1, len(searchable))
        self._idf_vec = np.zeros(len(self._vocab), dtype=np.float64)
        for feat, idx in self._vocab.items():
            self._idf_vec[idx] = math.log((1 + n_docs) / (1 + feat_df[feat])) + 1.0

        mat = np.zeros((len(searchable), len(self._vocab)), dtype=np.float64)
        for row, fc in enumerate(feature_counts):
            for feat, cnt in fc.items():
                mat[row, self._vocab[feat]] = (1.0 + math.log(cnt)) * self._idf_vec[
                    self._vocab[feat]
                ]
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        self._doc_matrix = mat / np.where(norms == 0.0, 1.0, norms)
        return len(self._chunks)

    def _bm25_scores(self, q_tokens: list[str]) -> np.ndarray:
        n_docs = len(self._chunks)
        scores = np.zeros(n_docs, dtype=np.float64)
        for term in set(q_tokens):
            df = self._df.get(term, 0)
            if df == 0:
                continue
            idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
            for i, toks in enumerate(self._doc_tokens):
                tf = toks.get(term, 0)
                if tf == 0:
                    continue
                denom = tf + self.k1 * (1 - self.b + self.b * self._doc_lens[i] / self._avg_len)
                scores[i] += idf * (tf * (self.k1 + 1)) / denom
        return scores

    def _query_vector(self, query: str) -> np.ndarray:
        vec = np.zeros(len(self._vocab), dtype=np.float64)
        for feat, cnt in self._features(query).items():
            idx = self._vocab.get(feat)
            if idx is not None:
                vec[idx] = (1.0 + math.log(cnt)) * self._idf_vec[idx]
        norm = float(np.linalg.norm(vec))
        return vec / norm if norm > 0 else vec

    def search(self, query: str, *, top_k: int = 4) -> list[RetrievedChunk]:
        if not self._chunks or not query.strip():
            return []
        q_tokens = tokenize(query)
        bm25 = self._bm25_scores(q_tokens)
        lexical = bm25 / (bm25 + 6.0)  # absolute saturation into [0, 1)
        vector = np.clip(self._doc_matrix @ self._query_vector(query), 0.0, 1.0)
        combined = 0.4 * lexical + 0.6 * vector

        # Deterministic ordering: score desc, then source path & start line asc
        order = sorted(
            range(len(self._chunks)),
            key=lambda i: (
                -combined[i],
                self._chunks[i].source_path,
                self._chunks[i].start_line,
            ),
        )
        results: list[RetrievedChunk] = []
        for rank, idx in enumerate(order[:top_k], start=1):
            results.append(
                RetrievedChunk(
                    chunk=self._chunks[idx],
                    score=float(combined[idx]),
                    lexical_score=float(lexical[idx]),
                    vector_score=float(vector[idx]),
                    rank=rank,
                )
            )
        return results


class ElasticsearchHybridRetriever:
    """
    Optional Elasticsearch BM25 adapter that re-ranks with the local vector scorer.
    Falls back transparently to `LocalHybridRetriever` when Elasticsearch is unreachable.
    """

    backend_name = "elasticsearch_bm25+local_vector"

    def __init__(self, *, es_client: Any, index_name: str) -> None:
        self._es = es_client
        self._index = index_name
        self._local = LocalHybridRetriever()

    @property
    def size(self) -> int:
        return self._local.size

    def index(self, chunks: list[DocumentChunk]) -> int:
        return self._local.index(chunks)

    async def sync_to_elasticsearch(self) -> int:
        """Bulk (re)index approved chunks with provenance metadata into Elasticsearch."""
        from elasticsearch.helpers import async_bulk

        actions = [
            {
                "_op_type": "index",
                "_index": self._index,
                "_id": rc.chunk_id,
                "_source": rc.to_dict(),
            }
            for rc in self._local._chunks
        ]
        success, _errors = await async_bulk(self._es, actions, raise_on_error=False)
        return int(success)

    async def search_async(self, query: str, *, top_k: int = 4) -> list[RetrievedChunk]:
        local_hits = self._local.search(query, top_k=max(top_k * 3, 10))
        try:
            resp = await self._es.search(
                index=self._index,
                query={
                    "multi_match": {
                        "query": query,
                        "fields": ["section_heading^2", "text", "source_path"],
                    }
                },
                size=max(top_k * 3, 10),
            )
            es_ids = {hit["_id"]: float(hit["_score"]) for hit in resp["hits"]["hits"]}
        except Exception as exc:
            logger.warning("Elasticsearch RAG query failed (%s); using local hybrid only.", exc)
            return local_hits[:top_k]

        boosted = sorted(
            local_hits,
            key=lambda r: (
                -(r.score + 0.15 * (es_ids.get(r.chunk.chunk_id, 0.0) > 0)),
                r.chunk.source_path,
                r.chunk.start_line,
            ),
        )
        return [
            RetrievedChunk(
                chunk=r.chunk,
                score=r.score,
                lexical_score=r.lexical_score,
                vector_score=r.vector_score,
                rank=i,
            )
            for i, r in enumerate(boosted[:top_k], start=1)
        ]

    def search(self, query: str, *, top_k: int = 4) -> list[RetrievedChunk]:
        return self._local.search(query, top_k=top_k)
