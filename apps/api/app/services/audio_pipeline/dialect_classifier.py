from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

DialectLabel = Literal["north", "south", "central_other", "quang_ngai"]

DIALECT_LABELS: tuple[DialectLabel, ...] = (
    "north",
    "south",
    "central_other",
    "quang_ngai",
)


class DialectPrediction(BaseModel):
    """Predicted Vietnamese regional dialect for an audio chunk."""

    dialect: DialectLabel
    confidence: float = Field(ge=0.0, le=1.0)
    is_fallback: bool = False


class DialectClassifier:
    """Local audio dialect classifier (north, south, central_other, quang_ngai)."""

    def __init__(
        self,
        checkpoint_path: str | Path | None = None,
        default_dialect: DialectLabel = "quang_ngai",
        default_confidence: float = 0.5,
    ) -> None:
        self.checkpoint_path = Path(checkpoint_path) if checkpoint_path else None
        self.default_dialect: DialectLabel = default_dialect
        self.default_confidence = default_confidence
        self._model: Any | None = None
        self._processor: Any | None = None
        self._load_failed = False

    def _load_checkpoint(self) -> bool:
        if self._model is not None and self._processor is not None:
            return True
        if self._load_failed or self.checkpoint_path is None or not self.checkpoint_path.exists():
            return False

        try:
            from transformers import AutoFeatureExtractor, AutoModelForAudioClassification

            self._processor = AutoFeatureExtractor.from_pretrained(str(self.checkpoint_path))
            self._model = AutoModelForAudioClassification.from_pretrained(
                str(self.checkpoint_path)
            )
            self._model.eval()
            return True
        except Exception:
            self._load_failed = True
            return False

    def classify(self, wav_chunk_path: str | Path) -> DialectPrediction:
        """Classify a 16kHz audio chunk into one of the 4 dialect labels."""
        path = Path(wav_chunk_path)
        if not path.is_file():
            raise FileNotFoundError(f"Audio chunk not found: {path}")

        if not self._load_checkpoint():
            return DialectPrediction(
                dialect=self.default_dialect,
                confidence=self.default_confidence,
                is_fallback=True,
            )

        try:
            import torch
            import torchaudio

            waveform, sample_rate = torchaudio.load(str(path))
            if waveform.shape[0] > 1:
                waveform = waveform.mean(dim=0, keepdim=True)
            inputs = self._processor(
                waveform.squeeze(0).numpy(),
                sampling_rate=sample_rate,
                return_tensors="pt",
            )
            with torch.no_grad():
                logits = self._model(**inputs).logits
                probs = torch.softmax(logits, dim=-1).squeeze(0)
                best_idx = int(torch.argmax(probs).item())
                best_conf = round(float(probs[best_idx].item()), 4)

            label_name = self._model.config.id2label.get(best_idx, self.default_dialect)
            normalized_label: DialectLabel = (
                label_name if label_name in DIALECT_LABELS else self.default_dialect
            )
            return DialectPrediction(
                dialect=normalized_label,
                confidence=max(0.0, min(1.0, best_conf)),
                is_fallback=False,
            )
        except Exception:
            return DialectPrediction(
                dialect=self.default_dialect,
                confidence=self.default_confidence,
                is_fallback=True,
            )
