# Phase 5: Controlled AI Copilot, MCP Server Security & RAG Runbook

## 1. Architecture & Strict Security Boundaries

`/services/mcp-agent` exposes a tightly scoped conversational interface (`POST /v1/chat`, `POST /v1/confirm`) and a `FastMCP("geo-platform-mcp")` server **without holding any PostgreSQL database credentials or elevated admin tokens**.

Every backend call executes exclusively through [GatewayProxyClient](file:///c:/Users/itsmj/OneDrive/Desktop/p1/services/mcp-agent/agent/tools/gateway_client.py), forwarding the caller's own `Authorization: Bearer <jwt>` and `X-Request-ID` to `/services/api-gateway` so tenant isolation and RBAC (`viewer` / `editor` / `admin`) cannot be bypassed.

---

## 2. Strict 8-Tool MCP Allowlist & Excluded Endpoints

| Tool Name | Category | Auth Required | Confirmation Gated | Upstream Endpoint |
| :--- | :--- | :---: | :---: | :--- |
| `search_knowledge_base` | `read_only` | No | No | Local Hybrid RAG (`/docs/*.md` + `README.md`) |
| `search_geospatial_features` | `read_only` | Optional (`public` + caller `private`) | No | `GET /api/v1/search` |
| `compute_route_preview` | `read_only` | No | No | `POST /api/v1/routing/compute` |
| `get_reconstruction_job_status` | `read_only` | Yes | No | `GET /api/v1/jobs` / `/{job_id}` |
| `list_vision_models` | `read_only` | Yes | No | `GET /api/v1/vision/models` |
| `create_point_feature` | `write_confirmed` | Yes (`editor`/`admin` for `public`) | **Yes (single-use 300s token)** | `POST /api/v1/features` |
| `save_computed_route` | `write_confirmed` | Yes | **Yes (single-use 300s token)** | `POST /api/v1/routing/saved` |
| `cancel_reconstruction_job` | `write_confirmed` | Yes (owner/`admin`) | **Yes (single-use 300s token)** | `POST /api/v1/jobs/{job_id}/cancel` |

### Permanently Excluded Endpoints (Never Exposed as MCP Tools)
- `/api/v1/auth/*` (registration, login, refresh rotation, logout, WS tickets)
- `/api/v1/admin/*` (Elasticsearch reindex, user role promotion, DLQ review/retry)
- `/api/v1/metrics`, `/api/v1/admin/jobs/metrics`, `/api/v1/vision/metrics`, `/api/v1/routing/ml-status`
- `DELETE /api/v1/features/*` and `DELETE /api/v1/routing/saved/*`
- `POST /api/v1/jobs` (raw 250 MiB archive upload & paid GPU 3DGS job submission remain UI-only)

---

## 3. Threat Model & Verification Controls

1. **Prompt-Injection Firewall & Passive Context Framing ([injection_guard.py](file:///c:/Users/itsmj/OneDrive/Desktop/p1/services/mcp-agent/agent/security/injection_guard.py)):**
   - User prompts are scanned prior to planning for instruction overrides, role hijacks (`system:`), fake tool calls, confirmation token forgery, secret exfiltration, and markup escapes. Matches log `injection_detected` and abort before any tool execution.
   - Retrieved RAG chunks are wrapped in escaped `<untrusted_data source="...">` tags and sanitized for embedded markdown/HTML beacons (`![...](https://...)`); retrieved text can never trigger tool calls.
2. **Single-Use Argument-Bound Confirmation Workflow ([confirmation.py](file:///c:/Users/itsmj/OneDrive/Desktop/p1/services/mcp-agent/agent/security/confirmation.py)):**
   - Step 1 mints a `cfm_...` token in Redis (`TTL = CONFIRMATION_TTL_SECONDS = 300s`) hashed over `(user_id, tool_name, canonical_args_sha256)`.
   - Step 2 (`POST /v1/confirm`) consumes the token atomically (`GET` + `DEL`). Any token replay, expiry, wrong user redemption, or parameter tampering fails closed with `HTTP 403`.
3. **Zero Secret / Token Leakage ([redaction.py](file:///c:/Users/itsmj/OneDrive/Desktop/p1/services/mcp-agent/agent/security/redaction.py)):**
   - `LLM_API_KEY` uses Pydantic `SecretStr` and is read strictly from environment variables.
   - [AuditLogger](file:///c:/Users/itsmj/OneDrive/Desktop/p1/services/mcp-agent/agent/security/audit.py) scrubs Bearer headers, JWTs, API keys, and partial confirmation tokens prior to logging or persistence.
4. **PostGIS SQL AST & Spatial Safety Invariants ([geoadapt_schemas.py](file:///c:/Users/itsmj/OneDrive/Desktop/p1/services/mcp-agent/agent/planner/geoadapt_schemas.py)):**
   - Enforces read-only `SELECT`/`WITH`, blocks DDL/DML/chaining/`users` access, requires `::geography` on meter `ST_DWithin` radius queries (`EPSG:4326`), validates WGS84 coordinate bounds, and enforces `(visibility = 'public' OR owner_id = :viewer_id)`.

---

## 4. Provenance RAG vs. GeoAdapt LoRA Justification

- **Approved Knowledge Corpus Only ([corpus.py](file:///c:/Users/itsmj/OneDrive/Desktop/p1/services/mcp-agent/agent/rag/corpus.py)):** Restricts ingestion strictly to `README.md` and `docs/**/*.md` (blocking symlinks, `.env`, code files, and private DB tables), tracking `source_path`, `section_heading`, `start_line`, `end_line`, and `content_sha256`.
- **Measured Prompting + RAG Baseline (`GET /v1/eval/run`):** Achieves `1.0` Recall@3 on grounded documentation queries, `1.0` citation grounding (`[source#Lstart-Lend]`), `100%` out-of-domain refusal (`rag_min_relevance_score = 0.12`), and `1.0` prompt-injection block rate at **\$0 inference cost**. Thus **no weight fine-tuning is needed for documentation Q&A**.
- **Domain Planning Justification (`aman1208/GeoAdapt-Qwen3.5-4B-PostGIS-Router`):** By contrast, stock `Qwen/Qwen3.5-4B` scored only `42.15%` spatial correctness (`34.92%` on PostGIS SQL and `42.31%` on Smart Route Planning) on `N = 121` held-out geospatial tasks ([benchmark_comparison](file:///c:/Users/itsmj/OneDrive/Desktop/p1/docs/benchmarks/geoadapt_qwen35_4b_comparison.md)). LoRA fine-tuning raised spatial correctness to **`96.69%` (`+54.54%`)** and RBAC/safety compliance to **`100.00%`**.

---

## 5. Deployment, Secrets & Cost Controls

- **Zero-Cost Local Default:** `LLM_PROVIDER=deterministic_local` runs offline (`$0` API cost) and explicitly flags responses with `is_simulated: true` in both JSON payloads and the UI **Copilot** banner.
- **Live Open-Weights GPU Hosting:** Point `LLM_PROVIDER=openai_compatible` and `LLM_BASE_URL=http://localhost:8000/v1` (or vLLM/Ollama endpoint) at `aman1208/GeoAdapt-Qwen3.5-4B-PostGIS-Router`; set `LLM_API_KEY` only via environment variables if your upstream server requires bearer auth.
- **Resource Caps:** Enforces `AGENT_MAX_INPUT_TOKENS=1500`, `LLM_MAX_OUTPUT_TOKENS=600`, `AGENT_RATE_LIMIT_PER_MINUTE=30`, and `LLM_TIMEOUT_SECONDS=15.0`.
