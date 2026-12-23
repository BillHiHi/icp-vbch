import json
from pathlib import Path
import wave

from app.services.audio_pipeline.denoise import AudioDenoiser
from app.services.audio_pipeline.diarization import PyannoteDiarizer, RawSpeakerSegment
from app.services.audio_pipeline.schemas import (
    AudioPipelineConfig,
    AudioPipelineResult,
    DiarizedSegment,
    SpeechTimestamp,
)
from app.services.audio_pipeline.vad import SileroVADProcessor

EXPECTED_SAMPLE_RATE = 16000


class AudioPreprocessor:
    """Modular 3-step local audio preprocessing pipeline for 16kHz WAV files."""

    def __init__(self, config: AudioPipelineConfig | None = None) -> None:
        self.config = config or AudioPipelineConfig()
        self._denoiser = AudioDenoiser(
            prefer_gpu_deepfilternet=self.config.prefer_gpu_deepfilternet
        )
        self._vad = SileroVADProcessor(
            threshold=self.config.vad_threshold,
            min_speech_duration_ms=self.config.vad_min_speech_duration_ms,
            min_silence_duration_ms=self.config.vad_min_silence_duration_ms,
        )
        self._diarizer = PyannoteDiarizer(
            model_name=self.config.diarization_model,
            hf_token_env_var=self.config.hf_token_env_var,
            min_segment_duration=self.config.min_segment_duration,
        )

    def _validate_wav_16k(self, wav_path: Path) -> float:
        if not wav_path.is_file():
            raise FileNotFoundError(f"Input WAV file not found: {wav_path}")
        if wav_path.suffix.lower() != ".wav":
            raise ValueError(f"Expected a .wav file, got: {wav_path.suffix}")

        with wave.open(str(wav_path), "rb") as wf:
            sample_rate = wf.getframerate()
            channels = wf.getnchannels()
            frame_count = wf.getnframes()

        if sample_rate != EXPECTED_SAMPLE_RATE:
            raise ValueError(
                f"Expected 16kHz (16000 Hz) WAV, got {sample_rate} Hz."
            )
        if channels != 1:
            raise ValueError(f"Expected mono (1 channel) WAV, got {channels} channels.")

        return round(frame_count / float(sample_rate), 3)

    def _slice_wav_chunk(
        self,
        source_wav: Path,
        chunk_path: Path,
        start_sec: float,
        end_sec: float,
    ) -> None:
        chunk_path.parent.mkdir(parents=True, exist_ok=True)
        with wave.open(str(source_wav), "rb") as src:
            params = src.getparams()
            sample_rate = params.framerate
            start_frame = max(0, int(start_sec * sample_rate))
            end_frame = min(params.nframes, int(end_sec * sample_rate))
            frame_count = max(0, end_frame - start_frame)

            src.setpos(start_frame)
            frames = src.readframes(frame_count)

        with wave.open(str(chunk_path), "wb") as dst:
            dst.setparams(params)
            dst.writeframes(frames)

    def process(
        self,
        wav_path: str | Path,
        output_dir: str | Path,
    ) -> AudioPipelineResult:
        """Run enabled pipeline steps, slice speaker chunks, and export normalized JSON."""
        input_path = Path(wav_path).resolve()
        out_dir = Path(output_dir).resolve()
        out_dir.mkdir(parents=True, exist_ok=True)

        duration = self._validate_wav_16k(input_path)
        working_wav = input_path
        denoised_path: Path | None = None

        # Step 1: Denoise (DeepFilterNet on GPU, RNNoise fallback on CPU)
        if self.config.enable_denoise:
            denoised_target = out_dir / f"{input_path.stem}_denoised.wav"
            working_wav = self._denoiser.denoise(input_path, denoised_target)
            denoised_path = working_wav

        # Step 2: VAD (silero-vad)
        vad_timestamps: list[SpeechTimestamp] = []
        if self.config.enable_vad:
            vad_timestamps = self._vad.detect_speech(working_wav)

        # Step 3: Speaker Diarization (pyannote.audio)
        raw_segments: list[RawSpeakerSegment]
        if self.config.enable_diarization:
            raw_segments = self._diarizer.diarize(
                working_wav,
                vad_timestamps=vad_timestamps if self.config.enable_vad else None,
            )
        elif vad_timestamps:
            raw_segments = [
                RawSpeakerSegment(speaker_id="SPEAKER_00", start=ts.start, end=ts.end)
                for ts in vad_timestamps
            ]
        else:
            raw_segments = [
                RawSpeakerSegment(speaker_id="SPEAKER_00", start=0.0, end=duration)
            ]

        chunks_dir = out_dir / "chunks"
        diarized_segments: list[DiarizedSegment] = []

        for idx, seg in enumerate(raw_segments, start=1):
            safe_speaker = "".join(
                c if c.isalnum() or c in ("_", "-") else "_" for c in seg.speaker_id
            )
            chunk_path = chunks_dir / f"chunk_{idx:04d}_{safe_speaker}.wav"
            self._slice_wav_chunk(working_wav, chunk_path, seg.start, seg.end)
            diarized_segments.append(
                DiarizedSegment(
                    speaker_id=seg.speaker_id,
                    start=seg.start,
                    end=seg.end,
                    audio_chunk_path=str(chunk_path),
                )
            )

        output_json_path = out_dir / "segments.json"
        serialized = [segment.model_dump() for segment in diarized_segments]
        output_json_path.write_text(
            json.dumps(serialized, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        return AudioPipelineResult(
            input_audio_path=str(input_path),
            denoised_audio_path=str(denoised_path) if denoised_path else None,
            vad_timestamps=vad_timestamps,
            segments=diarized_segments,
            output_json_path=str(output_json_path),
        )
