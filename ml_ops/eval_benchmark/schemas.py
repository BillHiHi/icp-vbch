from typing import Literal

from pydantic import BaseModel, Field

AccentGroup = Literal["north", "south", "quang_ngai_clean", "quang_ngai_noisy"]


class BenchmarkRow(BaseModel):
    """Single row read from the benchmark CSV dataset."""

    group: AccentGroup
    ground_truth: str
    audio_path: str
    rttm_path: str | None = None


class SampleEvalResult(BaseModel):
    """Evaluation metrics for one audio sample (Before vs After LLM refiner)."""

    group: AccentGroup
    audio_path: str
    audio_duration_sec: float = Field(ge=0.0)
    processing_sec_asr: float = Field(ge=0.0)
    processing_sec_total: float = Field(ge=0.0)
    rtf_asr: float = Field(ge=0.0)
    rtf_total: float = Field(ge=0.0)
    wer_before_llm: float = Field(ge=0.0)
    wer_after_llm: float = Field(ge=0.0)
    der: float | None = None
    glossary_hits_before: int = Field(ge=0)
    glossary_hits_after: int = Field(ge=0)
    glossary_total_in_gt: int = Field(ge=0)


class GroupMetrics(BaseModel):
    """Aggregated metrics per accent group."""

    group: AccentGroup
    sample_count: int = Field(ge=0)
    avg_wer_before_llm: float = Field(ge=0.0)
    avg_wer_after_llm: float = Field(ge=0.0)
    avg_der: float | None = None
    avg_rtf_asr: float = Field(ge=0.0)
    avg_rtf_total: float = Field(ge=0.0)


class KeywordMetrics(BaseModel):
    """Technical glossary keyword accuracy before and after LLM post-processing."""

    total_keywords_in_ground_truth: int = Field(ge=0)
    matched_before_llm: int = Field(ge=0)
    matched_after_llm: int = Field(ge=0)
    accuracy_before_llm: float = Field(ge=0.0, le=1.0)
    accuracy_after_llm: float = Field(ge=0.0, le=1.0)


class BenchmarkReport(BaseModel):
    """Full benchmark evaluation report exported to JSON and Markdown."""

    total_samples: int = Field(ge=0)
    overall_wer_before_llm: float = Field(ge=0.0)
    overall_wer_after_llm: float = Field(ge=0.0)
    overall_der: float | None = None
    overall_rtf_asr: float = Field(ge=0.0)
    overall_rtf_total: float = Field(ge=0.0)
    keyword_accuracy: KeywordMetrics
    groups: list[GroupMetrics]
    samples: list[SampleEvalResult]
