# Intelligent Geospatial Mapping, 3D Reconstruction, CV & Predictive Routing Platform

Monorepo separating CPU-bound web/geospatial APIs and the Next.js MapLibre frontend from isolated asynchronous 3DGS, Computer Vision, ML Routing, and MCP Agent workloads.

## Current Implementation Status

- **Phase 1 (Implemented):** Mapping, Search & Routing foundation — PostGIS (`Point`/`LineString`/`Polygon` + GIST spatial indexes + Alembic migrations), JWT authentication + RBAC (`viewer`, `editor`, `admin`), Elasticsearch text + `geo_point`/`geo_shape` search with atomic alias re-indexing from PostGIS, Redis TTL caching with strict per-user cache isolation, OSRM routing adapter (with explicit `DevMockRoutingAdapter` fallback for local dev), circuit breakers (`503` graceful degradation), Next.js 14 + MapLibre GL + Zustand + React Query workspace, Docker Compose, and GitHub Actions CI.
- **Phase 2 (Implemented):** 3D Gaussian Splatting asynchronous processing infrastructure — streaming ZIP/MIME/Zip-Slip/Zip-Bomb upload validation, per-user upload rate & concurrency limits, `Idempotency-Key` deduplication, MinIO/S3 object storage adapter with private 5-min S3v4 presigned URLs & public CDN cache rules, `arq` Redis background worker (`workers-3dgs`), Apache-2.0 Nerfstudio `splatfacto` + `gsplat` GPU container (`infra/docker/Dockerfile.gpu`) + labeled `CpuMockReconstructionEngine` (`.ply` + `.splat`), single-use ticket authenticated WebSockets with HTTP polling fallback, Dead-Letter Queue (`DLQ`) review/retry, and Prometheus/JSON GPU & queue metrics.
- **Phase 3 (Implemented):** Decoupled Computer Vision inference infrastructure (`/services/inference-cv`) — YOLO11n detection, SegFormer-B0 semantic segmentation, and Depth Anything V2 Small monocular depth (`local_files_only=True` ONNX/PyTorch + labeled synthetic CPU dev fallback), health-aware least-inflight worker load balancer (`VisionWorkerPool`) in `api-gateway`, version-aware Redis/LRU inference caching, repeatable dataset validation/fine-tuning/ONNX-export/evaluation CLI (`training/`), `p50`/`p95`/`p99` + GPU monitoring, model cards (`docs/model-cards/`), and the deferred `NeTAD` decision note (`docs/phase3-netad-decision-note.md`).
- **Phase 4 (Implemented):** Predictive Intelligence & Smart Routing (`/services/ml-routing` + `api-gateway`) — leakage-free embargoed chronological Train/Validation/Test splits, PyTorch LSTM (`speed_kph` `+15m`) + XGBoost (`eta_multiplier` `+15m` fusing causal LSTM forecasts, road metadata, and aggregated Phase 3 vision summaries), versioned model registry with SHA-256 verification, optional MLflow logging, and 5-check beat-persistence-baseline CI/CD promotion gates, bounded `TrafficJobQueue` + periodic `5-min` batch prediction refresh, `PSI` feature drift + delayed ground-truth quality monitoring, and explicit `lowest_predicted_eta` / `balanced_eta_risk` smart routing objectives with deterministic fallback to Phase 1 baseline routing.
- **Phase 5 (Implemented):** AI Agent, MCP Server & Grounded RAG (`/services/mcp-agent` + additive `/api/v1/agent/*` gateway proxy + frontend **AI** tab) — allow-listed read tools and confirmation-gated write tools (`create_geo_feature`, `submit_3dgs_job`) that run with the caller's own JWT so gateway RBAC is preserved, offline deterministic RAG over approved docs with source citations, prompt-injection/exfiltration defenses, rate limits, circuit breakers and redacted audit logs. Also adds an interactive WebGL 3D Gaussian Splat viewer in the 3DGS tab. See `docs/phase5-agent-mcp-rag.md`.

See [docs/phase1-architecture.md](docs/phase1-architecture.md), [docs/phase2-cdn-and-runbook.md](docs/phase2-cdn-and-runbook.md), [docs/model-cards/](docs/model-cards/), [docs/phase3-netad-decision-note.md](docs/phase3-netad-decision-note.md), [docs/phase4-data-dictionary.md](docs/phase4-data-dictionary.md), and [docs/phase4-evaluation-and-ops.md](docs/phase4-evaluation-and-ops.md) for architecture notes, model cards, evaluation reports, and operational runbooks.

---

## Quick Start (Local Development)

### 1. Environment Configuration
Copy `.env.example` to `.env` and replace placeholder secrets for local use:
```bash
cp .env.example .env
```

### 2. Start Phase 1 Backing Services & Stack (Docker Desktop Required)
```bash
# Start PostGIS, Elasticsearch, Redis, API Gateway, and Frontend:
make up-phase1

# Or start only stateful stores (PostGIS, Elasticsearch, Redis, MinIO) to run apps natively:
make up-infra
```

### 3. Apply Phase 1 PostGIS Migrations (Local Dev Database Only)
```bash
# Preview generated SQL offline without connecting to a database:
cd services/api-gateway
./.venv/Scripts/python -m alembic upgrade head --sql

# Apply migration against running local PostGIS container:
./.venv/Scripts/python -m alembic upgrade head
```

### 4. Run API Gateway & Frontend Locally (Hybrid Mode)
```bash
# Terminal 1 - API Gateway (http://localhost:8000, OpenAPI docs at /docs)
cd services/api-gateway
./.venv/Scripts/uvicorn app.main:app --reload --port 8000

# Terminal 2 - Next.js 14 Frontend (http://localhost:3000)
cd apps/frontend
npm run dev
```

---

## Optional: Self-Hosted OSRM Road-Network Setup

By default in local `development` (`ROUTING_ALLOW_DEV_MOCK=true`), if no OSRM container is running on `OSRM_BASE_URL` (`http://localhost:5001`), the gateway falls back to `DevMockRoutingAdapter` and clearly marks responses with `is_mock: true` and an amber UI banner.

To run real street-network routing locally with OSRM:
1. Download a regional OpenStreetMap `.osm.pbf` extract (for example from Geofabrik) into `infra/docker/volumes/osrm/region-latest.osm.pbf`.
2. Pre-process the road graph for OSRM MLD:
   ```bash
   docker run -t -v "${PWD}/infra/docker/volumes/osrm:/data" ghcr.io/project-osrm/osrm-backend:v5.27.1 osrm-extract -p /opt/car.lua /data/region-latest.osm.pbf
   docker run -t -v "${PWD}/infra/docker/volumes/osrm:/data" ghcr.io/project-osrm/osrm-backend:v5.27.1 osrm-partition /data/region-latest.osrm
   docker run -t -v "${PWD}/infra/docker/volumes/osrm:/data" ghcr.io/project-osrm/osrm-backend:v5.27.1 osrm-customize /data/region-latest.osrm
   ```
3. Start the OSRM service profile:
   ```bash
   docker compose --env-file .env -f infra/docker/docker-compose.yml --profile routing up -d osrm
   ```

---

## Testing & Linting

```bash
# Run Ruff + pytest across all Python services, plus Vitest + tsc in apps/frontend:
make test

# Run Ruff + ESLint across the monorepo:
make lint

# Run Phase 1 API Gateway tests directly:
cd services/api-gateway && ./.venv/Scripts/pytest -v

# Run Frontend Vitest unit tests, typecheck, and production build:
cd apps/frontend && npm test && npm run typecheck && npm run build
```

---

## Troubleshooting

- **`503 Service Unavailable` on `/api/v1/features` or `/api/v1/search`:**
  - Check `GET http://localhost:8000/api/v1/health/ready` to inspect per-dependency health (`postgis`, `elasticsearch`, `redis`) and circuit-breaker states (`closed` / `open` / `half_open`). Ensure Docker Desktop is running and `make up-infra` containers report `healthy`.
- **Search results missing features created while Elasticsearch was offline:**
  - PostGIS is authoritative. Sign in as an `admin` user and trigger `POST /api/v1/admin/search/reindex` (or click **Rebuild ES from PostGIS** in the Search tab) to atomically rebuild and swap the `geo_platform_features` alias.
- **`403 Forbidden` when creating a `public` feature:**
  - Newly registered accounts default to the `viewer` role (which can create `private` features and saved routes). Promote an account to `editor` or `admin` via `PATCH /api/v1/admin/users/{user_id}/role` (or seed an initial admin in local PostGIS).
- **Host Python version (`3.14` vs `3.11`):**
  - Always invoke each Python service's `.venv` (`services/<name>/.venv`, built on Python `3.11`) rather than global host Python so binary wheels (`torch`, `onnxruntime`, `asyncpg`) match pinned versions.
