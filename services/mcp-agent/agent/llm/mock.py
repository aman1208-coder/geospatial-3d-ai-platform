"""Deterministic local mock LLM (development/test only; blocked in staging/production)."""

import json
import re
from typing import Any

from agent.llm.base import LLMResult, ToolCall

_UUID = r"[0-9a-fA-F]{8}-(?:[0-9a-fA-F]{4}-){3}[0-9a-fA-F]{12}"
_NUM = r"(-?\d+(?:\.\d+)?)"
_PAIR = rf"{_NUM}\s*,\s*{_NUM}"


class MockLLMAdapter:
    name = "mock-llm"

    async def close(self) -> None:
        return None

    @staticmethod
    def _last_user(messages: list[dict[str, Any]]) -> str:
        for m in reversed(messages):
            if m["role"] == "user":
                return str(m["content"])
        return ""

    @staticmethod
    def _extract_user_text(content: str) -> str:
        match = re.search(
            r"<<<UNTRUSTED:user_message:[0-9a-f]+[^>]*>>>\n(.*?)\n<<<END_UNTRUSTED", content, re.S
        )
        return match.group(1) if match else content

    async def complete(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]
    ) -> LLMResult:
        tool_msgs = [m for m in messages if m["role"] == "tool"]
        if tool_msgs:
            return LLMResult(text=self._summarize(tool_msgs[-1]))
        text = self._extract_user_text(self._last_user(messages))
        low = text.lower()

        if re.search(r"\b(create|add|drop)\b.*\b(feature|point|marker|pin)\b", low):
            m = re.search(_PAIR, text)
            name = re.search(r"(?:named|called)\s+\"?([^\",]+?)\"?(?:\s+at\b|\s+in\b|\s*$|,)", text)
            if m:
                lon, lat = float(m.group(1)), float(m.group(2))
                cat = re.search(r"category\s+([A-Za-z_-]+)", text)
                return LLMResult(
                    tool_calls=[
                        ToolCall(
                            "create_geo_feature",
                            {
                                "name": (name.group(1).strip() if name else "Untitled point")[:200],
                                "category": cat.group(1) if cat else "general",
                                "longitude": lon,
                                "latitude": lat,
                            },
                        )
                    ]
                )
        if re.search(r"\b(submit|queue|start|run)\b.*\b(3dgs|reconstruction|splat)", low):
            name = re.search(r"(?:named|called)\s+\"?([^\",]+?)\"?\s*$", text)
            return LLMResult(
                tool_calls=[
                    ToolCall(
                        "submit_3dgs_job",
                        {"name": (name.group(1).strip() if name else "Agent reconstruction")[:200]},
                    )
                ]
            )
        job = re.search(_UUID, text)
        if job and re.search(r"\b(job|status|progress|reconstruction)\b", low):
            return LLMResult(tool_calls=[ToolCall("get_3dgs_job_status", {"job_id": job.group(0)})])
        route = re.search(rf"route.*?{_PAIR}.*?\b(?:to|->)\b.*?{_PAIR}", text, re.I | re.S)
        if route:
            o_lon, o_lat, d_lon, d_lat = (float(route.group(i)) for i in range(1, 5))
            return LLMResult(
                tool_calls=[
                    ToolCall(
                        "compute_smart_route",
                        {
                            "origin_lon": o_lon,
                            "origin_lat": o_lat,
                            "destination_lon": d_lon,
                            "destination_lat": d_lat,
                        },
                    )
                ]
            )
        if re.search(
            r"\b(vision|yolo|segformer|depth)\b.*\bmodels?\b|\bmodels?\b.*\bvision\b", low
        ):
            return LLMResult(tool_calls=[ToolCall("list_vision_models", {})])
        find = re.search(r"\b(?:find|search(?: for)?|locate|where is)\s+(.+)", text, re.I)
        if find and not re.search(r"\b(docs?|documentation|how|why|what)\b", low):
            return LLMResult(
                tool_calls=[ToolCall("search_locations", {"q": find.group(1).strip(" ?.")[:200]})]
            )
        return LLMResult(tool_calls=[ToolCall("query_platform_docs", {"query": text[:500]})])

    @staticmethod
    def _summarize(tool_msg: dict[str, Any]) -> str:
        raw = str(tool_msg["content"])
        body = re.sub(r"<<<[^>]*>>>", "", raw).strip()
        try:
            data = json.loads(body)
        except ValueError:
            return "I received the tool result but could not parse it."
        if isinstance(data, dict) and "error" in data:
            return f"The request could not be completed: {data['error']}"
        if (
            isinstance(data, dict)
            and "results" in data
            and data["results"]
            and "file_path" in data["results"][0]
        ):
            top = data["results"][0]
            excerpt = " ".join(str(top["text"]).split())[:320]
            refs = ", ".join(
                f"[{r['file_path']}#{r['section_heading']}]" for r in data["results"][:3]
            )
            return f"{excerpt} Sources: {refs}"
        if (
            isinstance(data, dict)
            and "results" in data
            and "file_path" not in str(data["results"][:1])
        ):
            return f"Found {len(data['results'])} matching location(s)."
        if isinstance(data, dict) and "results" in data:
            return "I couldn't find relevant documentation for that question."
        if isinstance(data, dict) and "distance_meters" in data:
            return (
                f"Route computed: {data['distance_meters'] / 1000:.1f} km, "
                f"{data['duration_seconds'] / 60:.0f} min ({data.get('objective')})."
            )
        if isinstance(data, dict) and "status" in data and "progress_percent" in data:
            return f"Job {data.get('name')}: {data['status']} ({data['progress_percent']}%)."
        return "Done. " + json.dumps(data)[:300]
