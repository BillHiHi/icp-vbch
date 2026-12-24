import json
import os
from pathlib import Path
from typing import TYPE_CHECKING, cast

from dotenv import load_dotenv

from app.services.asr_engine.schemas import (
    ASRConfig,
    ASRSegment,
    ASRTranscriptResult,
    ASRWord,
    ComputeType,
)
from app.services.audio_pipeline.schemas import DiarizedSegment

if TYPE_CHECKING:
    from faster_whisper import WhisperModel

DEFAULT_GLOSSARY_PATH: Path = Path(__file__).resolve().parent / "glossary.json"
VALID_COMPUTE_TYPES: frozenset[str] = frozenset({"int8_float16", "float16"})


def load_asr_config_from_env() -> ASRConfig:
    """Load ASR configuration from .env / environment variables."""
    load_dotenv()

    raw_compute = os.getenv("ASR_COMPUTE_TYPE", "int8_float16").strip()
    if raw_compute not in VALID_COMPUTE_TYPES:
        raise ValueError(
            f"Invalid ASR_COMPUTE_TYPE '{raw_compute}'. "
            "Supported values: 'int8_float16' or 'float16'."
        )

    model_path = os.getenv("ASR_MODEL_PATH", "vinai/PhoWhisper-medium").strip()
    device = os.getenv("ASR_DEVICE", "cuda").strip()
    language = os.getenv("ASR_LANGUAGE", "vi").strip()
    beam_size = int(os.getenv("ASR_BEAM_SIZE", "5"))
    glossary_env = os.getenv("ASR_GLOSSARY_PATH", "").strip()

    return ASRConfig(
        model_size_or_path=model_path or "vinai/PhoWhisper-medium",
        device=device or "cuda",
        compute_type=cast(ComputeType, raw_compute),
        language=language or "vi",
        beam_size=beam_size,
        glossary_path=glossary_env or str(DEFAULT_GLOSSARY_PATH),
    )


def load_glossary_prompt(glossary_path: str | Path | None = None) -> str:
    """Build initial_prompt string from glossary.json terms."""
    path = Path(glossary_path) if glossary_path else DEFAULT_GLOSSARY_PATH
    if not path.is_file():
        return ""

    payload = json.loads(path.read_text(encoding="utf-8"))
    terms = payload.get("terms", [])
    if not isinstance(terms, list) or not terms:
        return ""

    clean_terms = [str(term).strip() for term in terms if str(term).strip()]
    prefix = str(payload.get("prompt_prefix", "Thuật ngữ:")).strip()
    return f"{prefix} {', '.join(clean_terms)}."


class FasterWhisperTranscriber:
    """Local ASR engine powered by faster-whisper with BSR glossary prompting."""

    def __init__(self, config: ASRConfig | None = None) -> None:
        self.config = config or load_asr_config_from_env()
        self.initial_prompt = load_glossary_prompt(self.config.glossary_path)
        self._model: "WhisperModel | None" = None
        self._lora_model: "WhisperModel | None" = None

    def _get_model(self, use_quang_ngai_lora: bool = False) -> "WhisperModel":
        try:
            from faster_whisper import WhisperModel
        except ImportError as exc:
            raise RuntimeError(
                "faster-whisper is not installed. Install 'faster-whisper' in the backend environment."
            ) from exc

        if use_quang_ngai_lora:
            lora_path = os.getenv("ASR_QUANG_NGAI_LORA_MODEL_PATH", "").strip()
            if lora_path:
                if self._lora_model is None:
                    self._lora_model = WhisperModel(
                        lora_path,
                        device=self.config.device,
                        compute_type=self.config.compute_type,
                    )
                return self._lora_model

        if self._model is None:
            self._model = WhisperModel(
                self.config.model_size_or_path,
                device=self.config.device,
                compute_type=self.config.compute_type,
            )
        return self._model

    def _transcribe_chunk(
        self,
        wav_path: Path,
        speaker_id: str,
        time_offset: float,
        segment_index_start: int,
        use_quang_ngai_lora: bool = False,
    ) -> list[ASRSegment]:
        if not wav_path.is_file():
            raise FileNotFoundError(f"Audio file not found: {wav_path}")

        model = self._get_model(use_quang_ngai_lora=use_quang_ngai_lora)
        raw_segments, _info = model.transcribe(
            str(wav_path),
            language=self.config.language,
            beam_size=self.config.beam_size,
            word_timestamps=True,
            initial_prompt=self.initial_prompt or None,
        )

        results: list[ASRSegment] = []
        seg_idx = segment_index_start

        for seg in raw_segments:
            words: list[ASRWord] = []
            for word in seg.words or []:
                prob = float(getattr(word, "probability", 1.0))
                clamped_prob = round(max(0.0, min(1.0, prob)), 4)
                words.append(
                    ASRWord(
                        word=word.word.strip(),
                        start=round(time_offset + float(word.start), 3),
                        end=round(time_offset + float(word.end), 3),
                        confidence=clamped_prob,
                    )
                )

            text = seg.text.strip()
            if not text:
                continue

            results.append(
                ASRSegment(
                    id=f"seg-{seg_idx}",
                    speaker=speaker_id,
                    start=round(time_offset + float(seg.start), 3),
                    end=round(time_offset + float(seg.end), 3),
                    text=text,
                    words=words,
                )
            )
            seg_idx += 1

        return results

    def transcribe_file(
        self,
        wav_path: str | Path,
        speaker_id: str = "SPEAKER_00",
        use_quang_ngai_lora: bool = False,
    ) -> ASRTranscriptResult:
        """Transcribe a single 16kHz WAV file with word timestamps and probabilities."""
        segments = self._transcribe_chunk(
            wav_path=Path(wav_path),
            speaker_id=speaker_id,
            time_offset=0.0,
            segment_index_start=1,
            use_quang_ngai_lora=use_quang_ngai_lora,
        )
        return ASRTranscriptResult(
            model=self.config.model_size_or_path,
            compute_type=self.config.compute_type,
            initial_prompt=self.initial_prompt,
            segments=segments,
        )

    def transcribe_diarized_segments(
        self,
        diarized_segments: list[DiarizedSegment],
    ) -> ASRTranscriptResult:
        """Transcribe chunks produced by AudioPreprocessor and align timeline offsets."""
        all_segments: list[ASRSegment] = []
        next_index = 1

        for item in diarized_segments:
            chunk_segments = self._transcribe_chunk(
                wav_path=Path(item.audio_chunk_path),
                speaker_id=item.speaker_id,
                time_offset=item.start,
                segment_index_start=next_index,
            )
            all_segments.extend(chunk_segments)
            next_index += len(chunk_segments)

        return ASRTranscriptResult(
            model=self.config.model_size_or_path,
            compute_type=self.config.compute_type,
            initial_prompt=self.initial_prompt,
            segments=all_segments,
        )
