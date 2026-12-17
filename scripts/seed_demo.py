"""Idempotent local demo seeder for Bengaluru features, ML champion routing, and RAG index."""

import argparse
import os
import sys
from typing import Any

import httpx

DEMO_FEATURES: list[dict[str, Any]] = [
    {
        "name": "MG Road Fast EV Supercharger",
        "category": "ev_charger",
        "description": "4-bay CCS2 DC charger near MG Road metro corridor.",
        "visibility": "private",
        "geometry": {"type": "Point", "coordinates": [77.6035, 12.9751]},
    },
    {
        "name": "Cubbon Park South Flood Sensor",
        "category": "flood_sensor",
        "description": "Ultrasonic waterlogging gauge integrated with Vision surface telemetry.",
        "visibility": "private",
        "geometry": {"type": "Point", "coordinates": [77.5946, 12.9756]},
    },
    {
        "name": "Indiranagar 100ft Traffic Camera #4",
        "category": "traffic_camera",
        "description": "Fixed corridor CCTV feeding YOLO11n and SegFormer hazard ratios.",
        "visibility": "private",
        "geometry": {"type": "Point", "coordinates": [77.6408, 12.9719]},
    },
    {
        "name": "Residency Road Bypass EV Hub",
        "category": "ev_charger",
        "description": "Lower-congestion alternate charging bay along Residency Road.",
        "visibility": "private",
        "geometry": {"type": "Point", "coordinates": [77.6060, 12.9675]},
    },
    {
        "name": "St. Martha's Trauma Center",
        "category": "hospital",
        "description": "24/7 emergency facility inside central corridor geofence.",
        "visibility": "private",
        "geometry": {"type": "Point", "coordinates": [77.5865, 12.9721]},
    },
    {
        "name": "Trinity Metro Transit Hub",
        "category": "transit_hub",
        "description": "Multimodal interchange connected to Outer Ring Motorway feeder.",
        "visibility": "private",
        "geometry": {"type": "Point", "coordinates": [77.6170, 12.9729]},
    },
    {
        "name": "MG Road Primary Arterial Segment",
        "category": "road_infrastructure",
        "description": "Monitored ML segment seg-mg-road-eb (+15m LSTM/XGBoost horizon).",
        "visibility": "private",
        "geometry": {
            "type": "LineString",
            "coordinates": [[77.5946, 12.9756], [77.6035, 12.9751], [77.6112, 12.9744]],
        },
    },
    {
        "name": "Central Corridor Flood Risk Zone",
        "category": "flood_sensor",
        "description": "Polygon boundary monitored for seasonal monsoon waterlogging.",
        "visibility": "private",
        "geometry": {
            "type": "Polygon",
            "coordinates": [
                [
                    [77.592, 12.969],
                    [77.615, 12.969],
                    [77.615, 12.980],
                    [77.592, 12.980],
                    [77.592, 12.969],
                ]
            ],
        },
    },
]


def seed(
    *,
    gateway_url: str,
    ml_routing_url: str,
    mcp_agent_url: str,
    demo_email: str,
    demo_password: str,
) -> dict[str, Any]:
    summary: dict[str, Any] = {}

    with httpx.Client(timeout=120.0) as client:
        # 1. Authenticate / Register Demo Account against api-gateway
        reg = client.post(
            f"{gateway_url}/api/v1/auth/register",
            json={
                "email": demo_email,
                "password": demo_password,
                "full_name": "Arbiter Demo Judge",
            },
        )
        if reg.status_code == 201:
            token = reg.json()["access_token"]
        else:
            login = client.post(
                f"{gateway_url}/api/v1/auth/login",
                json={"email": demo_email, "password": demo_password},
            )
            login.raise_for_status()
            token = login.json()["access_token"]

        hdrs = {"Authorization": f"Bearer {token}"}
        existing_resp = client.get(f"{gateway_url}/api/v1/features?limit=100", headers=hdrs)
        existing_names: set[str] = set()
        if existing_resp.status_code == 200:
            existing_names = {
                item.get("name", "") for item in existing_resp.json().get("items", [])
            }

        created_count = 0
        for feat in DEMO_FEATURES:
            if feat["name"] in existing_names:
                continue
            r = client.post(f"{gateway_url}/api/v1/features", json=feat, headers=hdrs)
            if r.status_code == 201:
                created_count += 1
        summary["gateway_features"] = {
            "created": created_count,
            "total_expected": len(DEMO_FEATURES),
        }

        # 2. Train & promote Phase 4 LSTM/XGBoost synthetic champion + populate batch cache
        try:
            tr = client.post(
                f"{ml_routing_url}/v1/jobs/trigger",
                json={"job_type": "scheduled_train", "wait_for_completion": True},
            )
            tr.raise_for_status()
            bp = client.post(
                f"{ml_routing_url}/v1/jobs/trigger",
                json={"job_type": "batch_predict", "wait_for_completion": True},
            )
            bp.raise_for_status()
            summary["ml_routing"] = {
                "train_status": tr.json().get("status"),
                "bundle_version": (tr.json().get("result_summary") or {}).get("bundle_version"),
                "batch_segments": (bp.json().get("result_summary") or {}).get("segments_refreshed"),
            }
        except Exception as exc:
            summary["ml_routing"] = {"warning": f"Skipped ({exc})"}

        # 3. Ingest Phase 5 Approved Docs into mcp-agent RAG index
        try:
            rag = client.post(f"{mcp_agent_url}/v1/rag/ingest")
            rag.raise_for_status()
            summary["mcp_agent_rag"] = rag.json()
        except Exception as exc:
            summary["mcp_agent_rag"] = {"warning": f"Skipped ({exc})"}

    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Seed local demo state across Phases 1-5.")
    parser.add_argument("--gateway-url", default=os.getenv("API_GATEWAY_URL", "http://localhost:8000"))
    parser.add_argument(
        "--ml-routing-url", default=os.getenv("ML_ROUTING_URL", "http://localhost:8002")
    )
    parser.add_argument(
        "--mcp-agent-url", default=os.getenv("MCP_AGENT_URL", "http://localhost:8003")
    )
    parser.add_argument("--email", default="demo@geospatial.local")
    # LOCAL_DEMO_ONLY credential used solely against local dev container/hybrid instances
    parser.add_argument("--password", default="LocalDemoPass123!")
    args = parser.parse_args()

    try:
        res = seed(
            gateway_url=args.gateway_url.rstrip("/"),
            ml_routing_url=args.ml_routing_url.rstrip("/"),
            mcp_agent_url=args.mcp_agent_url.rstrip("/"),
            demo_email=args.email,
            demo_password=args.password,
        )
    except Exception as exc:
        print(f"Seed failed (ensure services are running): {exc}", file=sys.stderr)
        return 1

    import json

    print(json.dumps(res, indent=2))
    print(f"\nDemo UI Login -> Email: {args.email} | Password: {args.password} (LOCAL_DEMO_ONLY)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
