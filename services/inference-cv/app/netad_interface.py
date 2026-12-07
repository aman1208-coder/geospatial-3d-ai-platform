"""Deferred interface stub for NeTAD vector embedding & retrieval.

IMPORTANT (Working Rule 4 & Phase 3 Scope):
The term 'NeTAD' has NOT been defined in the project brief yet.
Do NOT implement storage tables, vector index mappings, embedding models, or runtime
endpoints here until the project owner defines:
  1. Exact meaning and domain scope of NeTAD
  2. Target modalities/crops/features to embed and embedding dimensionality
  3. Distance metric, metadata filters, retention rules, and retrieval workflow

See `docs/phase3-netad-decision-note.md` for the full architectural decision note.
"""

from typing import Any, Protocol


class NeTADVectorStoreProtocol(Protocol):
    """Reserved contract awaiting domain specification of NeTAD."""

    async def upsert_descriptor(
        self,
        *,
        record_id: str,
        vector: list[float],
        model_version: str,
        metadata: dict[str, Any],
    ) -> None: ...

    async def query_nearest(
        self,
        *,
        query_vector: list[float],
        top_k: int,
        filters: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]: ...
