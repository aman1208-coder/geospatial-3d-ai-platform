"""Configuration scaffold for MCP server and RAG pipeline."""

from pydantic_settings import BaseSettings, SettingsConfigDict


class MCPAgentSettings(BaseSettings):
    model_config = SettingsConfigDict(env_file="../../.env", extra="ignore")

    mcp_agent_port: int = 8003
    elasticsearch_host: str = "http://localhost:9200"
    redis_url: str = "redis://localhost:6379/0"


settings = MCPAgentSettings()
