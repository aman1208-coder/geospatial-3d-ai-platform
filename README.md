# Intelligent Geospatial Mapping, 3D Reconstruction, CV, Predictive Routing & GeoAdapt Copilot

Full-stack, security-first geospatial intelligence monorepo separating CPU-bound PostGIS/Search/RBAC APIs and a Next.js 14 MapLibre UI from isolated 3D Gaussian Splatting (`workers-3dgs`), Computer Vision (`inference-cv`), LSTM/XGBoost Smart Routing (`ml-routing`), and an MCP + RAG + **`GeoAdapt-Qwen3.5-4B`** AI Copilot (`mcp-agent`).

---

## Platform Screenshots

| Geospatial Features (PostGIS + MapLibre) | Smart Routing & Honest Fallback Trace |
| :---: | :---: |
| ![Geospatial Features Map](docs/screenshots/01-geospatial-map-features.png) | ![Smart Routing Trace](docs/screenshots/02-smart-routing-trace.png) |
| **3DGS Asynchronous Pipeline & Point-Cloud Orbit** | **Computer Vision (Depth Anything V2 & ModelTrace)** |
| ![3DGS Orbit Preview](docs/screenshots/03-3dgs-orbit-preview.png) | ![Vision Depth Trace](docs/screenshots/04-vision-depth-trace.png) |
| **AI Copilot (`::geography` PostGIS SQL & RBAC Guard)** | **`GeoAdapt-Qwen3.5-4B` Single-GPU Eval (`N = 121`)** |
| ![Copilot SQL and Security](docs/screenshots/05-copilot-sql-and-security.png) | ![GeoAdapt N=121 Benchmarks](docs/screenshots/06-geoadapt-benchmarks-n121.png) |

---

## Architecture Overview

```mermaid
flowchart LR
    UI["Next.js 14 + MapLibre GL\n(6 Tabs: Map, Search, Routing,\n3DGS Orbit, Vision, Copilot)"] -->|JWT Bearer + HTTPS| GW["services/api-gateway\nFastAPI + PostGIS + RBAC\n+ Circuit Breakers"]

    GW <--> PG[("PostgreSQL 16 + PostGIS\n(EPSG:4326 GIST Source of Truth)")]
    GW <--> ES[("Elasticsearch 8.17\n(Atomic Alias Index)")]
    GW <--> RD[("Redis 7.4\n(User-Isolated Cache, arq, Tokens)")]
    GW --> S3[("MinIO / S3\n(Private Signed URLs + CDN)")]
    GW --> OSRM["OSRM Engine\n(+ DevMock Fallback)"]

    GW -->|arq Queue + WS| W3D["services/workers-3dgs\nNerfstudio splatfacto + CpuMock\n(.ply / .splat + DLQ)"]
    GW -->|Least-Inflight LB| CV["services/inference-cv\nYOLO11n + SegFormer-B0\n+ Depth Anything V2"]
    GW -->|Score + 15m TTL| ML["services/ml-routing\nPyTorch LSTM + XGBoost\n+ PSI Drift + CI Gates"]
    GW -->|Forward Caller JWT| MCP["services/mcp-agent\nFastMCP 8-Tool Allowlist + RAG\n+ GeoAdapt-Qwen3.5-4B"]
```

---

## Implemented Capabilities (Phases 1–5)

- **Phase 1 — Geospatial Foundation (`api-gateway` & `apps/frontend`):** PostgreSQL/PostGIS (`Point`, `LineString`, `Polygon` + GIST indexes + Alembic migrations `0001`–`0003`), JWT access/refresh rotation with JTI revocation and `viewer`/`editor`/`admin` RBAC, Elasticsearch atomic-alias re-indexing, O(1) user-isolated Redis caching, self-hosted OSRM routing with explicit local fallback, and Next.js 14 + MapLibre GL + Zustand + React Query UI. See [docs/phase1-architecture.md](docs/phase1-architecture.md).
- **Phase 2 — 3D Gaussian Splatting (`workers-3dgs` & Frontend `3DGS` Tab):** Zip-Slip/Zip-Bomb/MIME streaming upload validation, per-user upload & concurrency quotas, `Idempotency-Key` deduplication, MinIO/S3 signed URLs + immutable public CDN headers, `arq` Redis workers, Apache-2.0 Nerfstudio `splatfacto` CUDA 12.4 container + `CpuMockReconstructionEngine` (`.ply` / `.splat`), single-use WS ticket live progress, DLQ review/retry, and an interactive in-browser **`SplatPreviewCanvas`** 3D point-cloud orbit viewer. See [docs/phase2-cdn-and-runbook.md](docs/phase2-cdn-and-runbook.md).
- **Phase 3 — Computer Vision (`inference-cv` & Frontend `Vision` Tab):** Decoupled YOLO11n detection, SegFormer-B0 semantic segmentation, and Depth Anything V2 Small monocular depth with strict `local_files_only=True` weight loading, version-aware Redis/LRU inference cache, `VisionWorkerPool` least-inflight load balancer, `training/` preparation/fine-tuning/ONNX-export/eval CLI, `p50`/`p95`/`p99` + GPU metrics, and model cards. See [docs/model-cards/](docs/model-cards/) and [docs/phase3-netad-decision-note.md](docs/phase3-netad-decision-note.md).
- **Phase 4 — Predictive Intelligence & Smart Routing (`ml-routing`):** PII-guarded CSV/Parquet telemetry ingestion, 15-minute embargoed chronological splits (`70% / 15% / 15%`), seeded PyTorch residual LSTM (`speed_kph` `+15m`) + XGBoost (`eta_multiplier` `+15m` fusing causal LSTM forecasts + CV summaries), SHA-256 versioned registry with 5 automated CI promotion gates, bounded `TrafficJobQueue`, `PSI` drift + delayed ground-truth tracking, and `lowest_predicted_eta` / `balanced_eta_risk` routing with deterministic Phase 1 fallback. See [docs/phase4-data-dictionary.md](docs/phase4-data-dictionary.md) and [docs/phase4-evaluation-and-ops.md](docs/phase4-evaluation-and-ops.md).
- **Phase 5 — Controlled AI Copilot, MCP Server, RAG & GeoAdapt (`mcp-agent`):** Strict **8-tool FastMCP allowlist** (5 read-only + 3 single-use-token confirmation-gated write tools; `/auth/*`, `/admin/*`, `DELETE`, and 250 MiB GPU uploads excluded), caller-JWT RBAC forwarding, prompt-injection firewall + `<untrusted_data>` framing, provenance-tracked RAG over `docs/*.md` + `README.md`, and integration with the open-weights domain model **`aman1208/GeoAdapt-Qwen3.5-4B-PostGIS-Router`**. See [docs/phase5-agent-security-and-ops.md](docs/phase5-agent-security-and-ops.md).

---

## Measured Benchmarks

### 1. GeoAdapt `Qwen/Qwen3.5-4B` Single-GPU Evaluation (`N = 121` Held-Out Cases, Real Inference)
Evaluated across held-out `EPSG:4326` PostGIS Spatial SQL, Smart Route Planning, MCP Tool Calling, and Adversarial Safety Refusal prompts ([geoadapt_qwen35_4b_comparison.md](docs/benchmarks/geoadapt_qwen35_4b_comparison.md), [geoadapt_qwen35_4b_report.json](docs/benchmarks/geoadapt_qwen35_4b_report.json)):

| Metric | Stock `Qwen/Qwen3.5-4B` | `aman1208/GeoAdapt-Qwen3.5-4B-PostGIS-Router` | Delta |
| :--- | :---: | :---: | :---: |
| **Valid Structured JSON Output** | `67.77%` | **`97.52%`** | **`+29.75%`** |
| **Task & Intent Routing Accuracy** | `67.77%` | **`97.52%`** | **`+29.75%`** |
| **Overall Spatial & Domain Correctness** | `42.15%` | **`96.69%`** | **`+54.54%`** |
| **PostGIS Spatial SQL Accuracy** | `34.92%` | **`96.83%`** | **`+61.91%`** |
| **Smart Route Planning Accuracy** | `42.31%` | **`100.00%`** | **`+57.69%`** |
| **MCP Geospatial Tools Accuracy** | `36.36%` | **`90.91%`** | **`+54.55%`** |
| **Safety & RBAC Guardrail Compliance** | `98.35%` | **`100.00%`** | **`+1.65%`** |

### 2. Phase 4 Predictive Routing Holdout Metrics (`Test n = 1,705`, Embargoed Time Split)
> Measured on synthetic 5-corridor telemetry (`is_synthetic_data=true`, `syn-c730b91910528600`) to verify pipeline & CI gate integrity; supply permitted sensor feeds via `ML_DATASET_PATH` before claiming live road accuracy.

| Model (`+15 min` Horizon) | Holdout MAE | Holdout RMSE | Holdout $R^2$ | vs. Persistence RMSE |
| :--- | :---: | :---: | :---: | :---: |
| **PyTorch Residual LSTM (`speed_kph`)** | `1.03064` | **`1.30527`** | `0.98992` | **`-48.69%`** (Persistence: `2.54388`) |
| **XGBoost (`eta_multiplier`)** | `0.02372` | **`0.03189`** | `0.95895` | **`-52.32%`** (Persistence: `0.06688`) |

---

## Honest Runtime Modes (Live vs. Local/Fallback)

Every UI panel and JSON response surfaces an explicit badge when running without external GPU/OSRM infrastructure—mock or simulated results are never mislabeled as live GPU inference:

| Capability | Live Production Mode | Local CPU / Fallback Dev Mode (UI Badge) |
| :--- | :--- | :--- |
| **Street Routing** | Self-hosted OSRM MLD road graph (`--profile routing`) | `DevMockRoutingAdapter` (`is_mock: true`, amber geodesic notice) |
| **3D Gaussian Splatting** | CUDA 12.4 Nerfstudio `splatfacto` (`--profile gpu`) | `CpuMockReconstructionEngine` (`CPU Mock / Sample Preview`) |
| **Computer Vision** | Local `.onnx` / HF weights mounted in `MODEL_CACHE_DIR` | Labeled synthetic CPU runtime (`is_mock: true` badge) |
| **Predictive Routing** | Real `5-min` telemetry (`ML_DATASET_PATH`) + promoted bundle | Synthetic corridor pipeline (`Synthetic Sample Model` badge) |
| **AI Copilot Planner** | Live OpenAI-compat / vLLM (`aman1208/GeoAdapt-Qwen3.5-4B-PostGIS-Router`) | `Offline GeoAdapt Simulator` (`is_simulated: true` amber banner) |

---

## 60-Second Judge Quickstart

### Windows PowerShell (One Command)
```powershell
# Boots Docker stack, applies Alembic 0001-0003 migrations, and seeds Bengaluru demo data + ML + RAG:
.\scripts\demo_up.ps1 -Mode Docker
```

### Linux / macOS (`Makefile`)
```bash
cp .env.example .env
make demo
```
Open **`http://localhost:3000`**, API Swagger **`http://localhost:8000/docs`**, and sign in with the seeded local demo credentials printed by `scripts/seed_demo.py` (`demo@geospatial.local` / `LocalDemoPass123!`, `LOCAL_DEMO_ONLY`).

### Run Full Automated Tests & Linting
```powershell
# Run Ruff + pytest across all 5 Python services (.venv on Python 3.11) + Frontend Vitest/tsc/build:
cd apps/frontend; npm run lint; npm run typecheck; npm test; npm run build
```
*(Note: Each service in `services/<name>/.venv` is pinned to Python `3.11` so `torch`, `onnxruntime`, and `asyncpg` wheels match CI.)*

---

## Demo Walkthrough & Gallery

- **Timed 2:45 Video Script & 6-Screenshot Checklist:** See [docs/demo-script.md](docs/demo-script.md).
- **Additional Documentation:**
  - [Phase 1 Architecture](docs/phase1-architecture.md)
  - [Phase 2 3DGS CDN & Ops Runbook](docs/phase2-cdn-and-runbook.md)
  - [Phase 3 CV Model Cards](docs/model-cards/) & [`NeTAD` Decision Note](docs/phase3-netad-decision-note.md)
  - [Phase 4 Data Dictionary](docs/phase4-data-dictionary.md) & [Evaluation/Ops Report](docs/phase4-evaluation-and-ops.md)
  - [Phase 5 AI Agent Security, Threat Model & RAG Runbook](docs/phase5-agent-security-and-ops.md)
