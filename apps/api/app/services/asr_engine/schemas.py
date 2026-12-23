from typing import Literal

from pydantic import BaseModel, Field

ComputeType = Literal["int8_float16", "float16"]


class ASRConfig(BaseModel):
    """Configuration for local faster-whisper transcription."""

    model_size_or_path: str = "vinai/PhoWhisper-medium"
    device: str = "cuda"
    compute_type: ComputeType = "int8_float16"
    language: str = "vi"
    beam_size: int = Field(default=5, ge=1)
    glossary_path: str | None = None


class ASRWord(BaseModel):
    """Word-level timestamp and probability score for UI confidence highlighting."""

    word: str
    start: float = Field(ge=0.0)
    end: float = Field(ge=0.0)
    confidence: float = Field(ge=0.0, le=1.0)


class ASRSegment(BaseModel):
    """Transcribed segment aligned with speaker and timeline."""

    id: str
    speaker: str
    start: float = Field(ge=0.0)
    end: float = Field(ge=0.0)
    text: str
    words: list[ASRWord]


class ASRTranscriptResult(BaseModel):
    """Complete local ASR output."""

    model: str
    compute_type: ComputeType
    initial_prompt: str
    segments: list[ASRSegment]
