# Architecture Decision Note: Deferring `NeTAD` Vector Database Implementation

## Status
**Deferred (Interface Boundary Reserved — No Schema Invented)**

## Context
Working Rule 4 and the Phase 3 specification state:
> *"The term 'NeTAD' has not been defined in the project brief. Do not design its exact schema or behavior until I provide its meaning and use case."*
> *"Integrate vector database functionality ONLY after I define 'NeTAD', the data to embed, and the intended retrieval workflow. Until then, create only a documented interface/decision note, not an invented NeTAD implementation."*

## Decision
1. **No Unapproved Schema or Storage Dependency:** We have **not** created speculative vector tables (`pgvector` columns or Elasticsearch `dense_vector` indices), embedding pipelines, or REST routes for `NeTAD`.
2. **Reserved Protocol Boundary:** `services/inference-cv/app/netad_interface.py` defines `NeTADVectorStoreProtocol` strictly as a typed Python `Protocol` placeholder documenting where descriptor ingestion and nearest-neighbor retrieval will plug in once specified.

## Information Required Before Implementing `NeTAD`
When ready to activate `NeTAD`, please specify:
1. **Domain Definition:** Full expansion and business objective of `NeTAD`.
2. **Embedding Source & Encoder:** Which inputs are embedded (e.g., detected object crops, full aerial tiles, multimodal text+image, or trajectory features), which encoder produces the vectors, and exact dimensionality `D`.
3. **Backing Vector Engine Choice:** `pgvector` inside the existing PostGIS cluster vs. Elasticsearch `dense_vector` (`kNN`) inside the existing Elasticsearch `8.17` cluster vs. a dedicated vector store.
4. **Similarity Metric & Access Control:** Cosine / L2 / dot-product metric, metadata filter fields (spatial `bbox`, `owner_id`, `visibility`, `model_version`), and retention/privacy rules.
