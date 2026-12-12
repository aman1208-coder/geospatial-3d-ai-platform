"""HTTP API models for the agent service."""

from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    message: str = Field(min_length=1, max_length=4000)


class CitationModel(BaseModel):
    file_path: str
    section_heading: str
    chunk_id: str
    score: float
    doc_sha256: str
    snippet: str


class ToolTrace(BaseModel):
    name: str
    ok: bool
    kind: str


class ConfirmationModel(BaseModel):
    action_id: str
    tool: str
    arguments: dict[str, Any]
    confirmation_token: str
    expires_at: float
    requires_file: bool = False


class ChatResponse(BaseModel):
    answer: str
    citations: list[CitationModel] = Field(default_factory=list)
    tool_calls: list[ToolTrace] = Field(default_factory=list)
    confirmation: ConfirmationModel | None = None
    blocked: bool = False
    llm: str


class ConfirmBody(BaseModel):
    model_config = ConfigDict(extra="forbid")
    confirmation_token: str = Field(min_length=16, max_length=256)
    approve: bool = True


class ConfirmResponse(BaseModel):
    action_id: str
    tool: str
    status: str
    result: dict[str, Any] | None = None
