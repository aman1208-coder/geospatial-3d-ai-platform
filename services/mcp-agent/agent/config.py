"""Configuration for the Phase 5 MCP agent (LLM adapter, RAG, gateway, safety limits)."""

from typing import Literal

from pydantic import model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class MCPAgentSettings(BaseSettings):
    model_config = SettingsConfigDict(env_file=("../../.env", ".env"), extra="ignore")

    environment: Literal["development", "staging", "production", "test"] = "development"
    log_level: str = "INFO"
    mcp_agent_port: int = 8003
    elasticsearch_host: str = "http://localhost:9200"
    redis_url: str = "redis://localhost:6379/0"

    # Gateway (the only backend the agent talks to; caller JWT is forwarded verbatim)
    gateway_base_url: str = "http://localhost:8000"
    gateway_timeout_seconds: float = 10.0

    # LLM adapter (OpenAI-compatible / Ollama) with deterministic mock for dev/test only
    llm_base_url: str | None = None
    llm_api_key: str | None = None
    llm_model: str = "llama3.1"
    llm_timeout_seconds: float = 30.0
    allow_mock_llm: bool = False

    # In-memory state is only legal in development/test (Redis is mandatory elsewhere)
    use_in_memory_state: bool = False

    # RAG
    rag_docs_root: str = "../.."
    rag_index_dir: str = ".rag_index"
    rag_chunk_max_chars: int = 900
    rag_chunk_overlap_chars: int = 120
    rag_top_k: int = 4
    rag_min_score: float = 0.05
    rag_auto_ingest: bool = True

    # Safety limits
    confirmation_ttl_seconds: int = 300
    rate_limit_per_minute: int = 30
    max_tool_steps: int = 4
    max_message_chars: int = 4000
    circuit_failure_threshold: int = 5
    circuit_reset_seconds: float = 30.0

    @model_validator(mode="after")
    def _guard_production_safety(self) -> "MCPAgentSettings":
        strict = self.environment in ("staging", "production")
        if strict and self.allow_mock_llm:
            raise ValueError("ALLOW_MOCK_LLM cannot be enabled in staging/production.")
        if strict and self.use_in_memory_state:
            raise ValueError("USE_IN_MEMORY_STATE cannot be enabled in staging/production.")
        if strict and not self.llm_base_url:
            raise ValueError("LLM_BASE_URL is required in staging/production.")
        return self


def get_settings() -> MCPAgentSettings:
    return MCPAgentSettings()
