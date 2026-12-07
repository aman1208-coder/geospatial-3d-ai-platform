"""Baseline MCP server and health endpoint scaffold (no domain tools or RAG logic yet)."""

from fastapi import FastAPI
from mcp.server.fastmcp import FastMCP

from agent import __version__

mcp_server = FastMCP("geo-platform-mcp")


@mcp_server.tool()
def ping() -> str:
    """Baseline scaffold readiness check."""
    return "pong"


app = FastAPI(
    title="Geospatial Platform - MCP Agent Scaffold",
    version=__version__,
    description="Phase 5 MCP server and RAG pipeline scaffold.",
)


@app.get("/health", tags=["system"])
async def healthcheck() -> dict[str, str]:
    return {"status": "ok", "service": "mcp-agent", "version": __version__}
