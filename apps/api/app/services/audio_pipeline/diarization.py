import os
from pathlib import Path

from dotenv import load_dotenv

from app.services.audio_pipeline.schemas import SpeechTimestamp


class RawSpeakerSegment:
    """Internal representation of a diarized speaker turn before chunking."""

    def __init__(self, speaker_id: str, start: float, end: float) -> None:
        self.speaker_id = speaker_id
        self.start = start
        self.end = end


class PyannoteDiarizer:
    """Step 3: Local speaker diarization using pyannote.audio with token from .env."""

    def __init__(
        self,
        model_name: str = "pyannote/speaker-diarization-3.1",
        hf_token_env_var: str = "HF_TOKEN",
        min_segment_duration: float = 0.3,
    ) -> None:
        self.model_name = model_name
        self.hf_token_env_var = hf_token_env_var
        self.min_segment_duration = min_segment_duration

    def _load_hf_token(self) -> str:
        load_dotenv()
        token = os.getenv(self.hf_token_env_var, "").strip()
        if not token:
            raise RuntimeError(
                f"Missing HuggingFace token in environment variable '{self.hf_token_env_var}' (.env)."
            )
        return token

    def diarize(
        self,
        wav_path: Path,
        vad_timestamps: list[SpeechTimestamp] | None = None,
    ) -> list[RawSpeakerSegment]:
        """Run local pyannote.audio diarization and optionally intersect with VAD intervals."""
        try:
            import torch
            from pyannote.audio import Pipeline
        except ImportError as exc:
            raise RuntimeError(
                "pyannote.audio ('pyannote.audio') and torch are required for speaker diarization."
            ) from exc

        token = self._load_hf_token()
        pipeline = Pipeline.from_pretrained(self.model_name, use_auth_token=token)
        if torch.cuda.is_available():
            pipeline.to(torch.device("cuda"))

        diarization = pipeline(str(wav_path))
        raw_segments: list[RawSpeakerSegment] = []

        for turn, _, speaker in diarization.itertracks(yield_label=True):
            start = round(float(turn.start), 3)
            end = round(float(turn.end), 3)
            if end - start < self.min_segment_duration:
                continue
            raw_segments.append(
                RawSpeakerSegment(speaker_id=str(speaker), start=start, end=end)
            )

        if vad_timestamps:
            return self._intersect_with_vad(raw_segments, vad_timestamps)
        return raw_segments

    def _intersect_with_vad(
        self,
        segments: list[RawSpeakerSegment],
        vad_timestamps: list[SpeechTimestamp],
    ) -> list[RawSpeakerSegment]:
        """Keep only the portions of speaker turns that overlap with VAD speech regions."""
        filtered: list[RawSpeakerSegment] = []
        for seg in segments:
            for speech in vad_timestamps:
                overlap_start = max(seg.start, speech.start)
                overlap_end = min(seg.end, speech.end)
                if overlap_end - overlap_start >= self.min_segment_duration:
                    filtered.append(
                        RawSpeakerSegment(
                            speaker_id=seg.speaker_id,
                            start=round(overlap_start, 3),
                            end=round(overlap_end, 3),
                        )
                    )
        return filtered
