# Phase 1 Architecture & Data-Flow Notes

## 1. Architectural Overview

Phase 1 establishes the CPU-bound geospatial web foundation in `/services/api-gateway` and `/apps/frontend` while keeping Phase 2–5 GPU/ML workloads (`workers-3dgs`, `inference-cv`, `ml-routing`, `mcp-agent`) strictly isolated in separate services and processes.

### Core Responsibilities
- **`/apps/frontend` (Next.js 14 + MapLibre GL JS + Zustand + React Query):**
  - Renders WGS84 (`EPSG:4326`) `Point`, `LineString`, and `Polygon` layers and computed route polylines over configurable vector/raster tiles (`NEXT_PUBLIC_MAP_STYLE_URL`).
  - **Zustand** (`src/store/map-store.ts`, `src/store/auth-store.ts`) owns synchronous client UI state: map viewport/bounding box, active drawing/waypoint click mode, category/visibility filters, and per-tab auth session state.
  - **React Query** (`src/hooks/use-geospatial-queries.ts`) owns server cache synchronization, keyed by `userId` (`user.id ?? "anonymous"`) so user-private responses are never shared across sessions.
- **`/services/api-gateway` (FastAPI + SQLAlchemy 2.0/GeoAlchemy2 + Elasticsearch + Redis + OSRM):**
  - Enforces strict Pydantic v2 coordinate bounds (`[-180, 180]` lon, `[-90, 90]` lat) and Shapely topological validity at the HTTP boundary.
  - Implements JWT authentication (separate signing secrets for `access` and `refresh` tokens, single-use refresh token rotation, and JTI blocklist revocation on logout) and RBAC (`viewer`, `editor`, `admin`).

---

## 2. Source of Truth & PostGIS ↔ Elasticsearch Sync Strategy

1. **Authoritative Store:** PostgreSQL 16 + PostGIS 3.4 (`geo_features` and `saved_routes` tables, `SRID=4326`) is the **single source of truth**.
2. **Spatial Indexing:**
   - `idx_geo_features_geom` (`USING gist (geom)`) accelerates `ST_Intersects`, `ST_MakeEnvelope` bounding-box filters, and geography-cast `ST_DWithin` radius queries.
   - `idx_saved_routes_route_geom` (`USING gist (route_geom)`) indexes persisted route polylines.
3. **Near-Real-Time Write Sync:**
   - Feature mutations (`POST`, `PATCH`, `DELETE /api/v1/features`) commit to PostGIS first.
   - After commit, `FeatureService` indexes or deletes the document under the Elasticsearch alias `geo_platform_features` and stamps `es_indexed_at` in PostGIS.
   - If Elasticsearch is unreachable or its circuit breaker is open, the PostGIS transaction **still succeeds** (`es_indexed_at` remains `NULL`), preventing search cluster maintenance from blocking transactional writes.
4. **Zero-Downtime Full Re-indexing (`POST /api/v1/admin/search/reindex`):**
   - Restricted to the `admin` role.
   - Creates a fresh timestamped index (`geo_platform_features_YYYYMMDDHHMMSS_<hex>`) with `geo_point` (`centroid`) and `geo_shape` (`geometry`) mappings.
   - Streams authoritative batches from PostGIS, bulk-indexes them, refreshes the new index, performs an **atomic `update_aliases` swap** onto `geo_platform_features`, and deletes superseded indices.

---

## 3. Redis Caching, Per-User Isolation & Invalidation

- **Strict Key Partitioning (Zero Cross-User Private Leakage):**
  - Unauthenticated queries can only read `visibility = 'public'` data and use `geo:cache:pub:{namespace}:v{ver}:{sha256}` (`Cache-Control: public, max-age=...`).
  - Authenticated queries include the caller's `visibility = 'private'` records alongside public records and use `geo:cache:usr:{user_id}:{namespace}:uv{user_ver}:pv{pub_ver}:{sha256}` (`Cache-Control: private, no-store`).
  - Saved routes use `geo:cache:usr:{user_id}:saved_routes:...`.
- **O(1) Version-Counter Invalidation:**
  - Mutating a private feature increments `geo:ver:usr:{owner_id}:features` and `geo:ver:usr:{owner_id}:search`.
  - Mutating a public feature additionally increments `geo:ver:pub:features` and `geo:ver:pub:search`, invalidating stale public and user-composite views in O(1) time without blocking `KEYS *` scans.
- **Graceful Cache Bypass:**
  - If Redis is unreachable, `CacheManager` trips its circuit breaker and returns cache misses (`None`), serving live data directly from PostGIS/Elasticsearch rather than failing user requests.

---

## 4. Routing Contract & Resilience (`503` Circuit Breakers)

- **Primary Engine (`OSRMRoutingAdapter`):** Queries self-hosted OSRM (`/route/v1/{driving|foot|bike}/{coords}?alternatives=true&steps=true&geometries=geojson`), selecting minimum `duration` for `objective="fastest"` and minimum `distance` for `objective="shortest"`.
- **Explicit Local Dev Fallback (`DevMockRoutingAdapter`):**
  - Enabled **only** when `ENVIRONMENT` is `development`/`test` and `ROUTING_ALLOW_DEV_MOCK=true` (rejected in `staging`/`production` by settings validation).
  - Returns `is_mock: true`, `provider: "dev-mock-geodesic"`, and a prominent warning string rendered in the frontend UI whenever local OSRM road-network data is not running.
  - When `ROUTING_ALLOW_DEV_MOCK=false` and OSRM is unreachable, `/api/v1/routing/compute` returns `503 Service Unavailable` with `Retry-After`.
- **Circuit Breakers:** PostGIS, Elasticsearch, Redis, and OSRM each maintain an async `CircuitBreaker` (`closed` → `open` after `CIRCUIT_BREAKER_FAILURE_THRESHOLD` consecutive failures → `half_open` probe after `CIRCUIT_BREAKER_RECOVERY_SECONDS`), exposed via `GET /api/v1/health/ready`.
