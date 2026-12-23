from pydantic import BaseModel, Field


class AudioPipelineConfig(BaseModel):
    """Configuration flags and parameters for the 3-step AudioPreprocessor."""

    enable_denoise: bool = True
    enable_vad: bool = True
    enable_diarization: bool = True

    # Step 1: Denoise
    prefer_gpu_deepfilternet: bool = True

    # Step 2: VAD (silero-vad)
    vad_threshold: float = Field(default=0.5, ge=0.0, le=1.0)
    vad_min_speech_duration_ms: int = Field(default=250, ge=0)
    vad_min_silence_duration_ms: int = Field(default=100, ge=0)

    # Step 3: Speaker Diarization (pyannote.audio)
    diarization_model: str = "pyannote/speaker-diarization-3.1"
    hf_token_env_var: str = "HF_TOKEN"
    min_segment_duration: float = Field(default=0.3, ge=0.0)


class SpeechTimestamp(BaseModel):
    """Speech interval detected by VAD in seconds."""

    start: float = Field(ge=0.0)
    end: float = Field(ge=0.0)


class DiarizedSegment(BaseModel):
    """Normalized output segment written to the pipeline JSON file."""

    speaker_id: str
    start: float = Field(ge=0.0)
    end: float = Field(ge=0.0)
    audio_chunk_path: str


class AudioPipelineResult(BaseModel):
    """Full execution result returned by AudioPreprocessor.process()."""

    input_audio_path: str
    denoised_audio_path: str | None = None
    vad_timestamps: list[SpeechTimestamp] = Field(default_factory=list)
    segments: list[DiarizedSegment] = Field(default_factory=list)
    output_json_path: str
