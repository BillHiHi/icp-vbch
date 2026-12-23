from pathlib import Path

from app.services.audio_pipeline.schemas import SpeechTimestamp


class SileroVADProcessor:
    """Step 2: Local Voice Activity Detection using silero-vad."""

    def __init__(
        self,
        threshold: float = 0.5,
        min_speech_duration_ms: int = 250,
        min_silence_duration_ms: int = 100,
    ) -> None:
        self.threshold = threshold
        self.min_speech_duration_ms = min_speech_duration_ms
        self.min_silence_duration_ms = min_silence_duration_ms

    def detect_speech(self, wav_path: Path) -> list[SpeechTimestamp]:
        """Return speech intervals in seconds for a 16kHz WAV file."""
        try:
            from silero_vad import get_speech_timestamps, load_silero_vad, read_audio
        except ImportError as exc:
            raise RuntimeError(
                "silero-vad ('silero-vad') is not installed."
            ) from exc

        model = load_silero_vad()
        wav = read_audio(str(wav_path), sampling_rate=16000)
        raw_timestamps = get_speech_timestamps(
            wav,
            model,
            sampling_rate=16000,
            threshold=self.threshold,
            min_speech_duration_ms=self.min_speech_duration_ms,
            min_silence_duration_ms=self.min_silence_duration_ms,
            return_seconds=True,
        )

        return [
            SpeechTimestamp(
                start=round(float(item["start"]), 3),
                end=round(float(item["end"]), 3),
            )
            for item in raw_timestamps
            if float(item["end"]) > float(item["start"])
        ]
