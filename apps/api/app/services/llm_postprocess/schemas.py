from pydantic import BaseModel, Field

from app.schemas.meeting import ActionItem, MeetingSummary


class LLMConfig(BaseModel):
    """Configuration for local OpenAI-compatible vLLM / Ollama endpoint."""

    base_url: str = "http://localhost:11434/v1"
    model: str = "qwen2.5:7b-instruct"
    api_key: str = "ollama"
    timeout_seconds: float = Field(default=120.0, gt=0.0)
    temperature: float = Field(default=0.0, ge=0.0, le=1.0)
    glossary_path: str | None = None


class RawTranscriptSegmentInput(BaseModel):
    """Input transcript segment before dialect spelling correction."""

    id: str
    speaker: str
    start: float = Field(ge=0.0)
    end: float = Field(ge=0.0)
    text: str


class RefinedSegment(BaseModel):
    """Transcript segment with corrected spelling and preserved speaker/timestamps."""

    id: str
    speaker: str
    start: float = Field(ge=0.0)
    end: float = Field(ge=0.0)
    text: str


class RefinedTranscriptResult(BaseModel):
    """Structured JSON output for Task 1 (dialect spelling refinement)."""

    segments: list[RefinedSegment]


__all__ = [
    "ActionItem",
    "LLMConfig",
    "MeetingSummary",
    "RawTranscriptSegmentInput",
    "RefinedSegment",
    "RefinedTranscriptResult",
]
