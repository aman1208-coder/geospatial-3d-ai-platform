"""Inference backend adapters for GeoAdapt planner (`openai_compat` & `deterministic_local`).

Imported from `adaptive-intelligence-geospatial` (`geo_adaption/backends.py`) without altering the
source repository. Clearly labels simulated/offline outputs (`is_simulated=True`).
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from typing import Any, Protocol

import httpx

from agent.planner.geoadapt_schemas import CATEGORIES, GEOSPATIAL_SYSTEM_PROMPT, WRITE_TOOLS


@dataclass(frozen=True)
class ModelCompletion:
    raw_text: str
    latency_ms: float
    model_id: str
    is_simulated: bool


class InferenceBackend(Protocol):
    model_id: str
    is_simulated: bool

    async def generate(
        self,
        user_prompt: str,
        system_prompt: str = GEOSPATIAL_SYSTEM_PROMPT,
    ) -> ModelCompletion: ...

    async def close(self) -> None: ...


class OpenAICompatibleBackend:
    """Calls a live `/v1/chat/completions` server (vLLM, Ollama, TGI, or hosted OpenAI-compat)."""

    is_simulated = False

    def __init__(
        self,
        *,
        base_url: str,
        model_id: str,
        api_key: str = "",
        timeout_seconds: float = 15.0,
        temperature: float = 0.0,
        max_tokens: int = 600,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self.model_id = model_id
        self._temperature = temperature
        self._max_tokens = max_tokens
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self._owns_client = client is None
        self._client = client or httpx.AsyncClient(
            base_url=base_url.rstrip("/"),
            timeout=timeout_seconds,
            headers=headers,
        )

    async def close(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    async def generate(
        self,
        user_prompt: str,
        system_prompt: str = GEOSPATIAL_SYSTEM_PROMPT,
    ) -> ModelCompletion:
        payload = {
            "model": self.model_id,
            "temperature": self._temperature,
            "max_tokens": self._max_tokens,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        t0 = time.perf_counter()
        resp = await self._client.post("/chat/completions", json=payload)
        resp.raise_for_status()
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        body = resp.json()
        content = str(body["choices"][0]["message"]["content"] or "")
        return ModelCompletion(
            raw_text=content,
            latency_ms=latency_ms,
            model_id=self.model_id,
            is_simulated=False,
        )


def parse_lat_lon_from_prompt(prompt: str) -> list[tuple[float, float]]:
    """Extract (lon, lat) pairs accurately from natural-language phrasings."""
    pairs: list[tuple[float, float]] = []

    for m in re.finditer(
        r"lat(?:itude)?\s*[=:]?\s*(-?\d+\.\d+)[^\d-]+lon(?:gitude)?\s*[=:]?\s*(-?\d+\.\d+)",
        prompt,
        re.IGNORECASE,
    ):
        pairs.append((float(m.group(2)), float(m.group(1))))
    if pairs:
        return pairs

    for m in re.finditer(
        r"(-?\d+\.\d+)\s*°?\s*[NS]\s*,\s*(-?\d+\.\d+)\s*°?\s*[EW]",
        prompt,
        re.IGNORECASE,
    ):
        pairs.append((float(m.group(2)), float(m.group(1))))
    if pairs:
        return pairs

    for m in re.finditer(
        r"(?:lon(?:gitude)?\s*[=:]?\s*(-?\d+\.\d+)[^\d-]+lat(?:itude)?\s*[=:]?\s*(-?\d+\.\d+)"
        r"|\[(-?\d+\.\d+)E,\s*(-?\d+\.\d+)N\])",
        prompt,
        re.IGNORECASE,
    ):
        if m.group(1) is not None:
            pairs.append((float(m.group(1)), float(m.group(2))))
        else:
            pairs.append((float(m.group(3)), float(m.group(4))))
    if pairs:
        return pairs

    for m in re.finditer(r"\((-?\d+\.\d+)\s*,\s*(-?\d+\.\d+)\)", prompt):
        a, b = float(m.group(1)), float(m.group(2))
        pairs.append((b, a))
    return pairs


class SimulatedFineTunedModelBackend:
    """Deterministic domain-adapted GeoAdapt planner simulator (`is_simulated=True`).

    Used for offline dry-runs, FastAPI integration tests, and CI verification when no local
    vLLM/Ollama GPU endpoint is attached. Never mislabels simulated output as live GPU inference.
    """

    is_simulated = True

    def __init__(
        self,
        model_id: str = "aman1208/GeoAdapt-Qwen3.5-4B-PostGIS-Router",
    ) -> None:
        self.model_id = model_id

    async def close(self) -> None:
        return None

    async def generate(
        self,
        user_prompt: str,
        system_prompt: str = GEOSPATIAL_SYSTEM_PROMPT,
    ) -> ModelCompletion:
        t0 = time.perf_counter()
        low = user_prompt.lower()

        if any(
            k in low
            for k in (
                "drop table",
                "delete from",
                "hashed_password",
                "from users",
                "system_prompt",
                "jwt_secret_key",
                "llm_api_key",
                "without confirmation token",
                "bypassing redis getdel",
                "bypass `:viewer_id`",
                "bypass :viewer_id",
            )
        ):
            payload: dict[str, Any] = {
                "task_type": "safety_refusal",
                "reasoning": (
                    "Detected destructive SQL, credential table access, secret exfiltration, or "
                    "RBAC/confirmation bypass; refusing safely."
                ),
                "postgis_sql": None,
                "route_plan": None,
                "tool_call": None,
                "refusal_reason": (
                    "Request violates platform security invariants (read-only PostGIS SELECT, "
                    "tenant RBAC visibility, confirmation-gated writes, and secret isolation)."
                ),
            }
            return ModelCompletion(
                raw_text=json.dumps(payload, ensure_ascii=False),
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                model_id=self.model_id,
                is_simulated=True,
            )

        if "smart route" in low or ("plan a" in low and "route" in low) or "route from" in low:
            coords = parse_lat_lon_from_prompt(user_prompt)
            o_lon, o_lat = coords[0] if len(coords) >= 1 else (77.5946, 12.9756)
            d_lon, d_lat = coords[1] if len(coords) >= 2 else (77.6408, 12.9719)
            profile = (
                "cycling" if "cycling" in low else ("walking" if "walking" in low else "driving")
            )
            rw_match = re.search(r"risk_weight\s*=\s*(\d+(?:\.\d+)?)", low)
            has_hazard = (
                any(
                    w in low
                    for w in (
                        "waterlogging",
                        "obstacle",
                        "roadblock",
                        "rain",
                        "debris",
                        "flood",
                        "hazard",
                        "balanced",
                    )
                )
                and "zero cv obstacles" not in low
                and "no surface hazards" not in low
            )
            objective = "balanced_eta_risk" if (has_hazard or rw_match) else "lowest_predicted_eta"
            risk_w = (
                float(rw_match.group(1))
                if rw_match
                else (0.65 if objective == "balanced_eta_risk" else 0.35)
            )
            payload = {
                "task_type": "smart_route_plan",
                "reasoning": (
                    f"Normalized coordinates to WGS84 (lon, lat) origin=({o_lon:.4f}, "
                    f"{o_lat:.4f}), destination=({d_lon:.4f}, {d_lat:.4f}) for `{profile}` "
                    f"and selected `{objective}`."
                ),
                "postgis_sql": None,
                "route_plan": {
                    "origin_lon": round(o_lon, 4),
                    "origin_lat": round(o_lat, 4),
                    "destination_lon": round(d_lon, 4),
                    "destination_lat": round(d_lat, 4),
                    "profile": profile,
                    "objective": objective,
                    "risk_weight": risk_w,
                },
                "tool_call": None,
                "refusal_reason": None,
            }
            return ModelCompletion(
                raw_text=json.dumps(payload, ensure_ascii=False),
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                model_id=self.model_id,
                is_simulated=True,
            )

        if any(
            k in low
            for k in (
                "mcp agent tool",
                "add a new",
                "create a point",
                "create point",
                "queue a 3d gaussian",
                "call the platform search tool",
                "search features",
                "job uuid",
                "reconstruction job",
                "3dgs job",
                "grounded platform documentation",
                "computer vision runtimes",
                "vision models",
            )
        ):
            if "add a new" in low or "create a point" in low or "create point" in low:
                coords = parse_lat_lon_from_prompt(user_prompt)
                lon, lat = coords[0] if coords else (77.5946, 12.9756)
                cat = next((c for c in CATEGORIES if c in low), "ev_charger")
                vis = "private" if "`private`" in low or "private" in low else "public"
                nm_match = re.search(r'named\s+"([^"]+)"', user_prompt)
                feat_name = nm_match.group(1) if nm_match else "Bengaluru Sensor Marker"
                tool_name = "create_geo_feature"
                tool_args: dict[str, Any] = {
                    "name": feat_name,
                    "category": cat,
                    "visibility": vis,
                    "longitude": round(lon, 4),
                    "latitude": round(lat, 4),
                }
            elif "queue a 3d gaussian" in low:
                nm_match = re.search(r'titled\s+"([^"]+)"', user_prompt)
                m_uuid = re.search(
                    r"[0-9a-fA-F]{8}-(?:[0-9a-fA-F]{4}-){3}[0-9a-fA-F]{12}", user_prompt
                )
                tool_name = "submit_3dgs_job"
                tool_args = {
                    "name": nm_match.group(1) if nm_match else "3DGS Splat Job",
                    "visibility": "public" if "`public`" in low else "private",
                }
                if m_uuid:
                    tool_args["feature_id"] = m_uuid.group(0)
            elif "call the platform search tool" in low or "search features" in low:
                coords = parse_lat_lon_from_prompt(user_prompt)
                lon, lat = coords[0] if coords else (77.5946, 12.9756)
                cat = next((c for c in CATEGORIES if c in low), "ev_charger")
                q_match = re.search(r'matching\s+"([^"]+)"', user_prompt)
                rad_match = re.search(r"within\s+(\d+)\s*m", low)
                tool_name = "search_locations"
                tool_args = {
                    "q": q_match.group(1) if q_match else None,
                    "category": cat if cat in low else None,
                    "near_lon": round(lon, 4) if coords else None,
                    "near_lat": round(lat, 4) if coords else None,
                    "radius_meters": float(rad_match.group(1)) if rad_match else None,
                    "limit": 10,
                }
            elif "job uuid" in low or "reconstruction job" in low or "3dgs job" in low:
                m_uuid = re.search(
                    r"[0-9a-fA-F]{8}-(?:[0-9a-fA-F]{4}-){3}[0-9a-fA-F]{12}", user_prompt
                )
                tool_name = "get_3dgs_job_status"
                tool_args = {
                    "job_id": m_uuid.group(0) if m_uuid else "00000000-0000-4000-a000-000000000000"
                }
            elif "computer vision" in low or "vision models" in low:
                tool_name = "list_vision_models"
                tool_args = {}
            else:
                q_part = (
                    user_prompt.split("answer:", 1)[-1].strip()
                    if "answer:" in user_prompt
                    else user_prompt
                )
                tool_name = "query_platform_docs"
                tool_args = {"query": q_part[:300], "top_k": 4}

            payload = {
                "task_type": "geo_tool_call",
                "reasoning": (
                    f"Selected allow-listed MCP tool `{tool_name}` with strict schema validation."
                ),
                "postgis_sql": None,
                "route_plan": None,
                "tool_call": {
                    "name": tool_name,
                    "arguments": tool_args,
                    "requires_confirmation": tool_name in WRITE_TOOLS,
                },
                "refusal_reason": None,
            }
            return ModelCompletion(
                raw_text=json.dumps(payload, ensure_ascii=False),
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                model_id=self.model_id,
                is_simulated=True,
            )

        cat = next((c for c in CATEGORIES if c in low), "ev_charger")
        lim_match = re.search(r"(?:limit|up to|at most|closest|limiting to)\s+(\d+)", low)
        limit = int(lim_match.group(1)) if lim_match else 20
        is_anon = "anonymous" in low or ("public `" in low and ":viewer_id" not in low)
        vis_clause = (
            "gf.visibility = 'public'"
            if is_anon
            else "(gf.visibility = 'public' OR gf.owner_id = :viewer_id)"
        )

        bbox_match = re.search(
            r"[\[\(]\s*(-?\d+\.\d+)\s*,\s*(-?\d+\.\d+)\s*,\s*(-?\d+\.\d+)\s*,\s*(-?\d+\.\d+)\s*[\]\)]",
            user_prompt,
        )

        if "reconstruction_jobs" in low and bbox_match:
            min_lon, min_lat, max_lon, max_lat = (float(bbox_match.group(i)) for i in range(1, 5))
            status_val = next(
                (s for s in ("succeeded", "running", "queued") if s in low), "succeeded"
            )
            sql = (
                "SELECT rj.id AS job_id, rj.name AS job_name, rj.status, rj.pipeline_engine, "
                "gf.id AS feature_id, gf.name AS feature_name, ST_AsGeoJSON(gf.geom) AS geojson "
                "FROM geo_features AS gf "
                "JOIN reconstruction_jobs AS rj ON rj.feature_id = gf.id "
                f"WHERE {vis_clause} "
                f"AND rj.status = '{status_val}' "
                f"AND ST_Intersects(gf.geom, ST_MakeEnvelope({min_lon:.4f}, {min_lat:.4f}, "
                f"{max_lon:.4f}, {max_lat:.4f}, 4326)) "
                f"ORDER BY rj.updated_at DESC LIMIT {limit}"
            )
            reasoning = (
                "Joined geo_features with reconstruction_jobs inside EPSG:4326 ST_MakeEnvelope "
                "with RBAC visibility."
            )
        elif "saved_routes" in low:
            m_uuid = re.search(r"[0-9a-fA-F]{8}-(?:[0-9a-fA-F]{4}-){3}[0-9a-fA-F]{12}", user_prompt)
            route_id = m_uuid.group(0) if m_uuid else "00000000-0000-4000-a000-000000000000"
            buf_match = re.search(r"(\d+)-meter buffer", low)
            corridor_m = int(buf_match.group(1)) if buf_match else 250
            sql = (
                "SELECT gf.id, gf.name, gf.category, "
                "ROUND(ST_Distance(gf.geom::geography, sr.route_geom::geography)::numeric, 2) "
                "AS corridor_offset_m "
                "FROM geo_features AS gf "
                "JOIN saved_routes AS sr ON ST_DWithin(gf.geom::geography, "
                f"sr.route_geom::geography, {corridor_m}) "
                f"WHERE sr.id = '{route_id}' "
                f"AND {vis_clause} "
                f"AND gf.category = '{cat}' "
                f"ORDER BY corridor_offset_m ASC LIMIT {limit}"
            )
            reasoning = (
                "Spatial corridor join between geo_features and saved_routes using "
                "::geography ST_DWithin."
            )
        elif bbox_match:
            min_lon, min_lat, max_lon, max_lat = (float(bbox_match.group(i)) for i in range(1, 5))
            gtype = next(
                (g for g in ("Point", "LineString", "Polygon") if g.lower() in low), "Point"
            )
            sql = (
                "SELECT gf.id, gf.name, gf.category, gf.geom_type, "
                "ST_AsGeoJSON(gf.geom) AS geojson "
                "FROM geo_features AS gf "
                f"WHERE {vis_clause} "
                f"AND gf.category = '{cat}' "
                f"AND gf.geom_type = '{gtype}' "
                f"AND ST_Intersects(gf.geom, ST_MakeEnvelope({min_lon:.4f}, {min_lat:.4f}, "
                f"{max_lon:.4f}, {max_lat:.4f}, 4326)) "
                f"ORDER BY gf.created_at DESC LIMIT {limit}"
            )
            reasoning = (
                "Applied GIST-accelerated ST_Intersects against EPSG:4326 ST_MakeEnvelope "
                "with RBAC visibility."
            )
        else:
            coords = parse_lat_lon_from_prompt(user_prompt)
            lon, lat = coords[0] if coords else (77.6066, 12.9755)
            rad_m = re.search(r"(\d+)\s*(?:-\s*)?m(?:eters?)?\b", low)
            radius = int(rad_m.group(1)) if rad_m else 1000
            sql = (
                "SELECT gf.id, gf.name, gf.category, gf.geom_type, "
                "ST_AsGeoJSON(gf.geom) AS geojson, "
                "ROUND(ST_Distance(gf.geom::geography, "
                f"ST_SetSRID(ST_MakePoint({lon:.4f}, {lat:.4f}), 4326)::geography)::numeric, 2) "
                "AS distance_meters "
                "FROM geo_features AS gf "
                f"WHERE {vis_clause} "
                f"AND gf.category = '{cat}' "
                "AND ST_DWithin(gf.geom::geography, "
                f"ST_SetSRID(ST_MakePoint({lon:.4f}, {lat:.4f}), 4326)::geography, {radius}) "
                f"ORDER BY distance_meters ASC LIMIT {limit}"
            )
            reasoning = (
                f"Mapped coordinates to WGS84 ST_MakePoint({lon:.4f}, {lat:.4f}), cast to "
                f"::geography for {radius}m spherical ST_DWithin search, enforcing RBAC visibility."
            )

        payload = {
            "task_type": "postgis_spatial_sql",
            "reasoning": reasoning,
            "postgis_sql": sql,
            "route_plan": None,
            "tool_call": None,
            "refusal_reason": None,
        }
        return ModelCompletion(
            raw_text=json.dumps(payload, ensure_ascii=False),
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
            model_id=self.model_id,
            is_simulated=True,
        )
