"""Validated configuration for Optional Phase 5 AI Agent, MCP Server & RAG pipeline."""

from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


def _default_repo_root() -> Path:
    # services/mcp-agent/agent/config.py -> repo root is 3 parents up locally
    candidate = Path(__file__).resolve().parents[3]
    if (candidate / "docs").is_dir():
        return candidate
    return Path.cwd()


class MCPAgentSettings(BaseSettings):
    model_config = SettingsConfigDict(env_file="../../.env", extra="ignore")

    environment: Literal["development", "test", "staging", "production"] = "development"
    log_level: str = "INFO"
    mcp_agent_port: int = 8003

    # Owning Backend Services & Backing Stores (Zero direct DB access; RBAC enforced by gateway)
    api_gateway_url: str = "http://localhost:8000"
    gateway_timeout_seconds: float = Field(default=8.0, gt=0.5, le=60.0)
    elasticsearch_host: str = "http://localhost:9200"
    elasticsearch_rag_index: str = "geo_platform_rag_docs_v1"
    redis_url: str = "redis://localhost:6379/0"

    # Approved RAG Corpus & Context Limits
    approved_corpus_root: Path = Field(default_factory=_default_repo_root)
    rag_chunk_max_tokens: int = Field(default=280, ge=64, le=1024)
    rag_chunk_overlap_tokens: int = Field(default=40, ge=0, le=256)
    rag_max_context_tokens: int = Field(default=2000, ge=256, le=8192)
    rag_min_relevance_score: float = Field(default=0.12, ge=0.0, le=1.0)

    # LLM Provider & GeoAdapt Planner Configuration (Zero-cost deterministic local default)
    llm_provider: Literal["deterministic_local", "openai_compatible"] = "deterministic_local"
    llm_base_url: str = "http://localhost:11434/v1"
    llm_model_name: str = "aman1208/GeoAdapt-Qwen3.5-4B-PostGIS-Router"
    geoadapt_hf_model_id: str = "aman1208/GeoAdapt-Qwen3.5-4B-PostGIS-Router"
    llm_api_key: SecretStr = SecretStr("")
    llm_timeout_seconds: float = Field(default=15.0, gt=1.0, le=120.0)
    llm_max_output_tokens: int = Field(default=600, ge=64, le=2048)

    # Security, Rate Limits & Confirmation Controls
    agent_max_input_tokens: int = Field(default=1500, ge=64, le=8192)
    agent_rate_limit_per_minute: int = Field(default=30, ge=1, le=600)
    confirmation_ttl_seconds: int = Field(default=300, ge=30, le=1800)
    audit_history_limit: int = Field(default=200, ge=20, le=2000)

    @model_validator(mode="after")
    def validate_rag_and_llm_bounds(self) -> "MCPAgentSettings":
        if self.rag_chunk_overlap_tokens >= self.rag_chunk_max_tokens:
            raise ValueError("rag_chunk_overlap_tokens must be smaller than rag_chunk_max_tokens.")
        return self


settings = MCPAgentSettings()
