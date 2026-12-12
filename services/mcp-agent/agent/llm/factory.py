"""Pick the LLM adapter; the mock is only legal in development/test."""

from agent.config import MCPAgentSettings
from agent.llm.base import LLMAdapter
from agent.llm.mock import MockLLMAdapter
from agent.llm.openai_compat import OpenAICompatAdapter
from agent.resilience import CircuitBreaker


def build_llm(settings: MCPAgentSettings) -> LLMAdapter:
    if settings.llm_base_url:
        breaker = CircuitBreaker(
            "llm", settings.circuit_failure_threshold, settings.circuit_reset_seconds
        )
        return OpenAICompatAdapter(
            settings.llm_base_url,
            settings.llm_api_key,
            settings.llm_model,
            settings.llm_timeout_seconds,
            breaker,
        )
    if settings.allow_mock_llm and settings.environment in ("development", "test"):
        return MockLLMAdapter()
    raise RuntimeError("No LLM configured: set LLM_BASE_URL or ALLOW_MOCK_LLM=true (dev/test).")
