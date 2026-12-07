# Phase 2: 3D Gaussian Splatting — CDN Delivery, GPU Container & Operational Runbook

## 1. Queue Technology Selection (`arq` + Redis)

Phase 2 uses **`arq` (`0.26.3`)** over Redis (`ARQ_REDIS_URL`, `db 3`) inside `/services/workers-3dgs`:
- **Single-GPU Concurrency Safety:** `WorkerSettings.max_jobs = 1` ensures one reconstruction subprocess owns the worker's CUDA context at a time, avoiding VRAM fragmentation and OOM contention.
- **Native `asyncio` Subprocess Supervision:** The worker awaits S3/MinIO transfers, PostgreSQL state transitions, Redis Pub/Sub progress broadcasts, and `nvidia-smi` telemetry concurrently while monitoring `ns-process-data` / `ns-train splatfacto` / `ns-export` subprocess output and cancellation signals (`SIGTERM` → 5s grace → `SIGKILL`).
- **Deterministic Deduplication:** Jobs enqueue under `_job_id = "3dgs:{job_id}"` alongside PostgreSQL's partial unique index `uq_reconstruction_jobs_owner_idempotency (owner_id, idempotency_key)`.

---

## 2. Asset Delivery, CDN Configuration & Private Signed-URL Rules

### Bucket & Prefix Partitioning
1. **`raw-imagery` (`S3_BUCKET_RAW_IMAGERY`):**
   - Stores uploaded source ZIPs at `uploads/{owner_id}/{job_id}/source.zip`.
   - **Strictly private:** Never exposed via CDN or public bucket policy; uploaded with `CacheControl="private, no-store"`.
2. **`3dgs-assets` (`S3_BUCKET_3DGS_ASSETS`):**
   - **Private jobs (`visibility = 'private'`, default for all users):**
     - Stored under `private/{owner_id}/{job_id}/scene_{sha256_prefix}.{ply|splat|json}`.
     - Delivered exclusively to the job owner (or `admin`) via `GET /api/v1/jobs/{job_id}/assets` using **5-minute S3v4 presigned URLs** (`S3_SIGNED_URL_TTL_SECONDS=300`) with `ResponseCacheControl="private, no-store"` and API header `Cache-Control: private, no-store`.
   - **Public scenes (`visibility = 'public'`, restricted to `editor` and `admin` roles):**
     - Stored under content-addressed keys `public/{job_id}/scene_{sha256_prefix}.{ply|splat|json}` with `CacheControl="public, max-age=31536000, immutable"`.
     - When `CDN_PUBLIC_BASE_URL` is set (e.g., CloudFront / Cloudflare / Nginx caching proxy fronting ONLY the `public/*` prefix of `3dgs-assets`), the gateway emits immutable CDN URLs (`{CDN_PUBLIC_BASE_URL}/public/{job_id}/scene_{hash}.splat?v={hash}`).

### Recommended Reverse-Proxy / CDN Rules for Public `.splat` & `.ply` Assets
- **Origin Path Restriction:** Restrict CDN origin access strictly to `/public/*` via Origin Access Control (OAC) — **never** expose `/private/*` or `raw-imagery`.
- **Headers to Forward / Emit:**
  - `Cache-Control: public, max-age=31536000, immutable`
  - `Accept-Ranges: bytes` (critical for progressive WebGL streaming of 10–150 MB `.splat` buffers)
  - `Access-Control-Allow-Origin: <your-frontend-origin>` and `Access-Control-Expose-Headers: Content-Length, Content-Range, ETag`
- **Compression:** Enable Brotli/Gzip at the CDN edge for `.json` camera metadata; `.splat` binary quantized buffers are already compact (`32 bytes/splat`) and benefit primarily from HTTP/2 or HTTP/3 range streaming.

---

## 3. GPU Container Build & Execution (`infra/docker/Dockerfile.gpu`)

`Dockerfile.gpu` packages **CUDA 12.4.1**, **COLMAP**, **PyTorch `2.5.1+cu124`**, **`gsplat==1.4.0`**, and **Nerfstudio `1.1.5` (`splatfacto`)** — all under permissive **Apache-2.0 / BSD** open-source licenses with zero paid third-party API dependencies.

```bash
# 1. Build the isolated GPU worker image from the monorepo root:
docker build -f infra/docker/Dockerfile.gpu -t geo-workers-3dgs:gpu .

# 2. Run on an NVIDIA host (requires NVIDIA Container Toolkit):
docker compose --env-file .env -f infra/docker/docker-compose.yml --profile gpu up -d workers-3dgs-gpu
```

On workstations without an NVIDIA GPU (`nvidia-smi` absent), run the default CPU container (`workers-3dgs`) with `RECONSTRUCTION_ALLOW_CPU_MOCK=true` in `development`: outputs are stamped with `is_mock=true` and `pipeline_engine="cpu-mock-splatfacto"` and display an explicit warning banner in the UI.

---

## 4. Operational Runbook

### Inspecting Queue Health, Latencies & GPU Utilization
- **JSON Diagnostics (`admin`):** `GET /api/v1/admin/jobs/metrics`
- **Prometheus Scrape (`admin`):** `GET /api/v1/metrics`
  - Key alerts to configure:
    - `geo_3dgs_queue_depth > 10` for `> 15m` → scale out additional `workers-3dgs-gpu` replicas (1 replica per physical GPU).
    - `geo_3dgs_dlq_unreviewed_total > 0` → inspect Dead-Letter Queue.
    - `geo_3dgs_gpu_memory_used_mb / geo_3dgs_gpu_memory_total_mb > 0.92` → reduce `SPLATFACTO_MAX_ITERATIONS` or input image resolution.

### Reviewing & Retrying Dead-Lettered Jobs (DLQ)
Jobs that fail with non-retryable input errors (e.g., insufficient image overlap in COLMAP) or exhaust `JOB_DEFAULT_MAX_RETRIES` (e.g., repeated CUDA OOM or timeout) are recorded in `reconstruction_dead_letters` and Redis list `geo:3dgs:dlq`:
1. List unreviewed failures:
   `GET /api/v1/admin/jobs/dlq?unreviewed_only=true`
2. Inspect `error_code` (`job_timeout`, `gpu_runtime_error`, `splatfacto_cli_failed`, `corrupt_zip`) and `payload_snapshot`.
3. After resolving transient capacity/GPU issues, re-queue safely:
   `POST /api/v1/admin/jobs/{job_id}/retry` with `{"resolution_notes": "..."}`.

---

## 5. Hardware Sizing & Cost Control Notes

| Workload Tier | Recommended GPU | VRAM | Typical Duration (`100–200` images, `15k` iters) | Storage Footprint / Job |
| :--- | :--- | :--- | :--- | :--- |
| **Local Dev / CI** | CPU only (`CpuMockReconstructionEngine`) | 0 GB | `< 1s` (`is_mock=true`) | `< 200 KB` |
| **Standard Aerial / Street Capture** | NVIDIA L4 / A10G / RTX 4090 | 16–24 GB | `6–15 min` | `50–250 MB` source ZIP, `25–120 MB` `.ply`, `8–35 MB` `.splat` |
| **Large Campus / High-Res Survey** | NVIDIA L40S / A100 | 40–48 GB | `15–35 min` | `250 MB+` source, `150 MB+` `.ply` |

- **Cost Safeguards Implemented in Code:**
  1. Per-user hourly rate limit (`UPLOAD_RATE_LIMIT_PER_HOUR=10`) and active job concurrency cap (`MAX_CONCURRENT_JOBS_PER_USER=2`) block runaway GPU queue flooding.
  2. `Idempotency-Key` deduplication prevents accidental double-billing from client network retries.
  3. Hard per-job wall-clock timeout (`JOB_DEFAULT_TIMEOUT_SECONDS=3600`) kills wedged COLMAP/CUDA processes automatically.
  4. Ephemeral scratch directories (`/tmp/geo-3dgs-scratch/splatfacto_*`) are purged immediately on completion, failure, or cancellation.
