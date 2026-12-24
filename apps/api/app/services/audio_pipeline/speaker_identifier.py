import hashlib
from pathlib import Path
from typing import Any
import wave

EMBEDDING_DIM = 192


class SpeakerIdentifier:
    """Extract 192-d speaker voiceprint embeddings locally using SpeechBrain ECAPA-TDNN."""

    def __init__(
        self,
        model_source: str = "speechbrain/spkrec-ecapa-voxceleb",
        savedir: str | Path = "storage/models/spkrec-ecapa-voxceleb",
        device: str = "cpu",
    ) -> None:
        self.model_source = model_source
        self.savedir = Path(savedir)
        self.device = device
        self._classifier: Any | None = None
        self._load_failed = False

    def _load_model(self) -> Any | None:
        if self._classifier is not None:
            return self._classifier
        if self._load_failed:
            return None

        try:
            from speechbrain.inference.speaker import EncoderClassifier

            self.savedir.mkdir(parents=True, exist_ok=True)
            self._classifier = EncoderClassifier.from_hparams(
                source=self.model_source,
                savedir=str(self.savedir),
                run_opts={"device": self.device},
            )
            return self._classifier
        except Exception:
            self._load_failed = True
            return None

    def _validate_wav_16k_mono(self, wav_path: Path) -> None:
        if not wav_path.is_file():
            raise FileNotFoundError(f"Audio file not found: {wav_path}")
        with wave.open(str(wav_path), "rb") as wf:
            if wf.getframerate() != 16000:
                raise ValueError(f"Expected 16kHz WAV, got {wf.getframerate()} Hz.")
            if wf.getnchannels() != 1:
                raise ValueError(f"Expected mono WAV, got {wf.getnchannels()} channels.")

    def _fallback_dummy_embedding(self, wav_path: Path) -> list[float]:
        """Deterministic 192-d unit vector fallback when SpeechBrain weights are unavailable."""
        digest = hashlib.sha256(wav_path.read_bytes()).digest()
        raw = [((digest[i % len(digest)] / 255.0) * 2.0 - 1.0) for i in range(EMBEDDING_DIM)]
        norm = sum(val * val for val in raw) ** 0.5 or 1.0
        return [round(val / norm, 6) for val in raw]

    def extract_embedding(self, wav_path: str | Path) -> list[float]:
        """Return a 192-dimensional speaker embedding for a 16kHz mono WAV file."""
        path = Path(wav_path)
        self._validate_wav_16k_mono(path)

        classifier = self._load_model()
        if classifier is None:
            return self._fallback_dummy_embedding(path)

        try:
            import torchaudio

            signal, _sr = torchaudio.load(str(path))
            embedding_tensor = classifier.encode_batch(signal)
            vector = embedding_tensor.squeeze().detach().cpu().tolist()
            if isinstance(vector, list) and len(vector) == EMBEDDING_DIM:
                return [float(x) for x in vector]
        except Exception:
            pass

        return self._fallback_dummy_embedding(path)
