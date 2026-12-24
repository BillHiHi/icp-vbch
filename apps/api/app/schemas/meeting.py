from pydantic import BaseModel, Field


class WordItem(BaseModel):
    word: str
    start: float = Field(ge=0.0)
    end: float = Field(ge=0.0)
    confidence: float = Field(ge=0.0, le=1.0)


class TranscriptSegment(BaseModel):
    id: str
    speaker: str
    speaker_name: str | None = None
    region: str = "quang_ngai"
    region_confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    start: float = Field(ge=0.0)
    end: float = Field(ge=0.0)
    text: str
    words: list[WordItem]


class ActionItem(BaseModel):
    task: str
    owner: str
    deadline: str


class MeetingSummary(BaseModel):
    main_points: list[str]
    decisions: list[str]
    action_items: list[ActionItem]


class MeetingUploadResponse(BaseModel):
    meeting_id: str
    audio_url: str
    duration: float = Field(ge=0.0)
    segments: list[TranscriptSegment]
    summary: MeetingSummary


class SegmentUpdateRequest(BaseModel):
    original_text: str
    corrected_text: str
    speaker_id: str
    audio_chunk_path: str = ""
    approve_and_index: bool = False
    approved_minutes_text: str | None = None


class SegmentUpdateResponse(BaseModel):
    meeting_id: str
    segment_id: str
    feedback_id: int
    corrected_text: str
    rag_indexed: bool


class SpeakerEnrollResponse(BaseModel):
    speaker_id: str
    full_name: str
    department: str
    default_region: str
    embedding_dim: int
