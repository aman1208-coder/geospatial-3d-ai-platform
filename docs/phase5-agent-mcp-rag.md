# Phase 5: AI Agent, MCP Server & Grounded RAG

## Overview

`/services/mcp-agent` adds a conversational assistant that can read platform data and, only with
explicit user approval, change it. It is additive: no Phase 1-4 contract, migration, cache
namespace, RBAC rule or worker pipeline was changed. The gateway gained one proxy router
(`/api/v1/agent/*`) and three optional settings.

```
Browser (AI tab) -> api-gateway /api/v1/agent/* -> mcp-agent /v1/* -> api-gateway /api/v1/* (caller JWT)
```

## Permission-preserving execution

- The caller's `Authorization: Bearer <jwt>` is forwarded unchanged at every hop. The agent holds
  no service token, so the gateway endpoints that own the data enforce `viewer` / `editor` /
  `admin` exactly as they do for the web app. A viewer who approves `create_geo_feature` gets the
  gateway's 403.
- The agent authenticates every request by calling `GET /api/v1/auth/me` with that token.
- Redis (namespace `mcp-agent:`) holds confirmation actions and per-user rate-limit counters.

## Endpoints (mcp-agent)

| Endpoint | Purpose |
| --- | --- |
| `POST /v1/chat` | Natural-language request; returns answer, citations, tool trace, optional confirmation proposal |
| `GET /v1/tools` | Allow-listed tools with JSON Schemas and `kind` (`read`/`write`) |
| `POST /v1/confirm/{action_id}` | Approve/reject a proposed write (JSON, or multipart with `file` for 3DGS jobs) |
| `POST /v1/rag/ingest` | Admin-only re-ingest of approved docs (`?force=true`) |
| `GET /health`, `GET /metrics` | Liveness and Prometheus text metrics |
| `/mcp` | MCP streamable-HTTP server exposing the same allowlist (bearer header required) |

## Tool allowlist

Read-only (execute immediately, through the gateway with the caller's JWT):
`search_locations`, `compute_smart_route` (smart objectives only), `get_3dgs_job_status`,
`list_vision_models`, `query_platform_docs` (RAG).

Write / side-effect (never executed inline, always a proposal):

- `create_geo_feature` - args: `name`, `category`, `description?`, `visibility`, `longitude`, `latitude`.
- `submit_3dgs_job` - args: `name`, `visibility`, `feature_id?`. A `.zip` cannot be produced by an
  LLM, so the archive is attached by the user when approving (multipart confirm).

All arguments are validated by strict Pydantic v2 models (`extra="forbid"`, coordinate ranges and
finiteness, UUIDs, length limits). Unknown tool names are rejected.

## Confirmation flow

1. The model requests a write tool; arguments are validated.
2. The agent stores `{tool, arguments, user_id, sha256(token)}` in Redis with a TTL
   (`CONFIRMATION_TTL_SECONDS`, default 300) and returns `action_id` + a 256-bit random token.
3. The UI shows an Approve / Reject card. `POST /v1/confirm/{action_id}` consumes the record with an
   atomic `GETDEL`: single-use, bound to the proposing user. A wrong token or wrong user also burns
   the action (no guessing). A `submit_3dgs_job` approval without an archive is rejected (422)
   *without* burning the token.
4. Only then is the tool run against the gateway with the approver's JWT.

## Grounded RAG

- Sources: `README.md`, `docs/*.md`, `docs/model-cards/*.md` only (fixed globs, no user paths,
  symlinks and nested folders excluded).
- Deterministic heading-aware chunking (`max 900` chars, `120` overlap). Provenance per chunk:
  `file_path`, `section_heading`, `chunk_id`, plus the document SHA-256. Re-ingest is incremental:
  unchanged documents (same SHA-256) are reused, changed ones re-chunked, deleted ones removed.
- Embeddings: offline hashed unigram+bigram features (384-d, L2-normalised); no downloads, so CI is
  hermetic. Persistent store: `index.json` + `vectors.npy` in `RAG_INDEX_DIR`, written atomically.
  This is lexical-semantic retrieval; swap `rag/embeddings.py` for a neural model later without
  touching the pipeline.
- Every grounded answer carries citations; if nothing scores above `RAG_MIN_SCORE` the agent says
  it found no relevant documentation.

## Threat model

| Threat | Mitigation |
| --- | --- |
| Prompt injection in retrieved docs/tool output | Content wrapped in nonce-delimited `UNTRUSTED` blocks the content cannot forge; instruction / tool-call patterns neutralised; tool calls come only from structured model output, never parsed from text |
| Hijacked model calls a write tool or an unknown tool | Writes are proposal-only (human confirmation); allowlist + schema validation |
| Privilege escalation | No service token; caller JWT forwarded; gateway enforces RBAC |
| Confirmation replay / theft | Single-use `GETDEL`, TTL, user-bound, token stored hashed, constant-time compare |
| Exfiltration of prompt/env/keys/JWT | Request-side pattern block, output-side scrubbing of JWTs, bearer tokens, `sk-` keys and the configured `LLM_API_KEY`; audit logs redacted |
| Abuse / DoS | Per-user rate limits (chat, confirm, MCP), upstream timeouts, circuit breakers (gateway, LLM), upload cap |
| Mock LLM in prod | Settings validation refuses `ALLOW_MOCK_LLM` / in-memory state in staging/production and requires `LLM_BASE_URL` |

Limits: pattern-based neutralisation is defence-in-depth, not a proof; the hard guarantees are
human confirmation and gateway RBAC. Retrieval is only as trustworthy as the approved docs.

## Configuration

See `.env.example` (`LLM_BASE_URL`, `LLM_API_KEY`, `LLM_MODEL`, `ALLOW_MOCK_LLM`, `GATEWAY_BASE_URL`,
`RAG_*`, `RATE_LIMIT_PER_MINUTE`, `CONFIRMATION_TTL_SECONDS`, gateway `MCP_AGENT_URL`). For Ollama use
`LLM_BASE_URL=http://localhost:11434/v1`. The model must support OpenAI-style tool calling.

## Frontend

- **AI tab** (`AgentPanel.tsx`, `store/agent-store.ts`, `hooks/use-agent.ts`): chat, clickable
  citations that expand the cited passage with provenance, and an Approve / Reject card.
- **3DGS viewer** (`SplatViewer.tsx`, `lib/splat-viewer-utils.ts`): `@mkkellogg/gaussian-splats-3d`
  + `three`, loaded with `next/dynamic({ ssr: false })` and a dynamic `import()`. Opt-in "Open
  interactive 3D viewer" (artifacts can be large), prefers `.splat` then `.ply`, orbit/pan/zoom,
  Reset camera, WebGL detection, error fallback with Retry; download links are unchanged.
  Shared-memory sorting is disabled so no COOP/COEP headers are required. The camera framing is a
  fixed default (not auto-fit to scene bounds), and the CDN/S3 bucket must allow CORS GET from the
  frontend origin.

## Verification

`ruff check .` and `pytest` in all five Python services; `npm run lint`, `typecheck`, `test`,
`build` in `apps/frontend`; `docker compose --env-file .env.example -f infra/docker/docker-compose.yml config --quiet`.
