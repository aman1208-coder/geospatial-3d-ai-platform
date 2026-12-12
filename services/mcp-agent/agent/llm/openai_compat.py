"""OpenAI-compatible / Ollama (/v1/chat/completions) adapter."""

import json
from typing import Any

import httpx

from agent.llm.base import LLMResult, ToolCall
from agent.resilience import CircuitBreaker, UpstreamUnavailableError


class OpenAICompatAdapter:
    name = "openai-compatible"

    def __init__(
        self,
        base_url: str,
        api_key: str | None,
        model: str,
        timeout: float,
        breaker: CircuitBreaker,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self._client = client or httpx.AsyncClient(
            base_url=base_url.rstrip("/"), timeout=timeout, headers=headers
        )
        self._model = model
        self._breaker = breaker

    async def close(self) -> None:
        await self._client.aclose()

    async def complete(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]
    ) -> LLMResult:
        payload: dict[str, Any] = {
            "model": self._model,
            "messages": messages,
            "temperature": 0,
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": t["name"],
                        "description": t["description"],
                        "parameters": t["input_schema"],
                    },
                }
                for t in tools
            ],
        }

        async def _do() -> httpx.Response:
            try:
                return await self._client.post("/chat/completions", json=payload)
            except httpx.HTTPError as exc:
                raise UpstreamUnavailableError("LLM endpoint is unreachable.") from exc

        response = await self._breaker.call(_do)
        if response.status_code >= 400:
            self._breaker._record_failure()
            raise UpstreamUnavailableError(f"LLM endpoint error (HTTP {response.status_code}).")
        try:
            message = response.json()["choices"][0]["message"]
        except (KeyError, IndexError, ValueError) as exc:
            raise UpstreamUnavailableError("LLM returned a malformed response.") from exc
        calls: list[ToolCall] = []
        for raw in message.get("tool_calls") or []:
            fn = raw.get("function", {})
            try:
                args = json.loads(fn.get("arguments") or "{}")
            except ValueError:
                args = {"__invalid_json__": True}
            calls.append(ToolCall(name=str(fn.get("name", "")), arguments=args))
        return LLMResult(text=message.get("content"), tool_calls=calls)
