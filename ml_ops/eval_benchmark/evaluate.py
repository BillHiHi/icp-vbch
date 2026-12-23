"""Evaluate local ASR + AudioPreprocessor + LLM Refiner on a CSV test dataset."""

import argparse
import csv
import json
from pathlib import Path
import re
import sys
import tempfile
import time
import wave

REPO_ROOT = Path(__file__).resolve().parents[2]
API_ROOT = REPO_ROOT / "apps" / "api"
if str(API_ROOT) not in sys.path:
    sys.path.insert(0, str(API_ROOT))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.services.asr_engine import FasterWhisperTranscriber
from app.services.asr_engine.transcriber import DEFAULT_GLOSSARY_PATH
from app.services.audio_pipeline import AudioPipelineConfig, AudioPreprocessor
from app.services.llm_postprocess import MeetingRefiner, RawTranscriptSegmentInput
from ml_ops.eval_benchmark.schemas import (
    AccentGroup,
    BenchmarkReport,
    BenchmarkRow,
    GroupMetrics,
    KeywordMetrics,
    SampleEvalResult,
)


def _normalize_text(text: str) -> str:
    lowered = text.lower().strip()
    cleaned = re.sub(r"[^\w\s]", " ", lowered, flags=re.UNICODE)
    return re.sub(r"\s+", " ", cleaned).strip()


def _get_wav_duration_sec(wav_path: Path) -> float:
    with wave.open(str(wav_path), "rb") as wf:
        rate = wf.getframerate()
        frames = wf.getnframes()
        return frames / float(rate) if rate > 0 else 0.0


def _load_csv_rows(csv_path: Path) -> list[BenchmarkRow]:
    rows: list[BenchmarkRow] = []
    with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        for raw in reader:
            rttm = (raw.get("rttm_path") or "").strip() or None
            rows.append(
                BenchmarkRow(
                    group=raw["group"].strip(),  # type: ignore[arg-type]
                    ground_truth=raw["ground_truth"].strip(),
                    audio_path=raw["audio_path"].strip(),
                    rttm_path=rttm,
                )
            )
    return rows


def _load_glossary_terms(glossary_path: Path) -> list[str]:
    if not glossary_path.is_file():
        return []
    payload = json.loads(glossary_path.read_text(encoding="utf-8"))
    terms = payload.get("terms", [])
    return [str(t).strip() for t in terms if str(t).strip()]


def _count_keyword_hits(
    ground_truth: str,
    hyp_before: str,
    hyp_after: str,
    terms: list[str],
) -> tuple[int, int, int]:
    gt_norm = f" {_normalize_text(ground_truth)} "
    before_norm = f" {_normalize_text(hyp_before)} "
    after_norm = f" {_normalize_text(hyp_after)} "

    total_in_gt = 0
    hits_before = 0
    hits_after = 0

    for term in terms:
        term_norm = _normalize_text(term)
        if not term_norm:
            continue
        needle = f" {term_norm} "
        if needle in gt_norm:
            total_in_gt += 1
            if needle in before_norm:
                hits_before += 1
            if needle in after_norm:
                hits_after += 1

    return total_in_gt, hits_before, hits_after


def _compute_der(
    rttm_path: Path | None,
    predicted_segments: list[tuple[str, float, float]],
) -> float | None:
    if rttm_path is None or not rttm_path.is_file():
        return None

    try:
        from pyannote.core import Annotation, Segment
        from pyannote.database.util import load_rttm
        from pyannote.metrics.diarization import DiarizationErrorRate
    except ImportError as exc:
        raise RuntimeError(
            "pyannote.metrics and pyannote.core are required to compute DER."
        ) from exc

    rttm_dict = load_rttm(str(rttm_path))
    if not rttm_dict:
        return None
    reference: Annotation = next(iter(rttm_dict.values()))

    hypothesis = Annotation()
    for speaker, start, end in predicted_segments:
        if end > start:
            hypothesis[Segment(start, end)] = speaker

    metric = DiarizationErrorRate()
    return round(float(metric(reference, hypothesis)), 4)


def _compute_wer(ground_truth: str, hypothesis: str) -> float:
    try:
        from jiwer import wer
    except ImportError as exc:
        raise RuntimeError("jiwer is required to compute WER.") from exc

    ref = _normalize_text(ground_truth)
    hyp = _normalize_text(hypothesis)
    if not ref:
        return 0.0
    return round(float(wer(ref, hyp)), 4)


def _build_markdown_report(report: BenchmarkReport) -> str:
    lines: list[str] = [
        "# Báo Cáo Đánh Giá ASR & LLM Post-Processing",
        "",
        f"- **Tổng số mẫu:** {report.total_samples}",
        f"- **WER tổng thể (Trước LLM):** {report.overall_wer_before_llm:.2%}",
        f"- **WER tổng thể (Sau LLM):** {report.overall_wer_after_llm:.2%}",
        f"- **DER tổng thể:** {f'{report.overall_der:.2%}' if report.overall_der is not None else 'N/A (không có RTTM)'}",
        f"- **RTF (ASR):** {report.overall_rtf_asr:.3f}",
        f"- **RTF (Tổng pipeline + LLM):** {report.overall_rtf_total:.3f}",
        "",
        "## 1. WER / DER / RTF Theo Nhóm Giọng",
        "",
        "| Nhóm giọng | Số mẫu | WER Trước LLM | WER Sau LLM | DER | RTF (ASR) | RTF (Tổng) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]

    for g in report.groups:
        der_str = f"{g.avg_der:.2%}" if g.avg_der is not None else "N/A"
        lines.append(
            f"| `{g.group}` | {g.sample_count} | {g.avg_wer_before_llm:.2%} | "
            f"{g.avg_wer_after_llm:.2%} | {der_str} | {g.avg_rtf_asr:.3f} | {g.avg_rtf_total:.3f} |"
        )

    kw = report.keyword_accuracy
    lines.extend(
        [
            "",
            "## 2. Độ Chính Xác Từ Khóa Kỹ Thuật (`glossary.json`)",
            "",
            f"- **Tổng số từ khóa xuất hiện trong Ground Truth:** {kw.total_keywords_in_ground_truth}",
            f"- **Nhận dạng đúng Trước LLM:** {kw.matched_before_llm} ({kw.accuracy_before_llm:.2%})",
            f"- **Nhận dạng đúng Sau LLM:** {kw.matched_after_llm} ({kw.accuracy_after_llm:.2%})",
            "",
        ]
    )
    return "\n".join(lines)


def evaluate_dataset(
    csv_path: Path,
    glossary_path: Path,
    output_dir: Path,
    use_preprocessor: bool = False,
) -> BenchmarkReport:
    rows = _load_csv_rows(csv_path)
    terms = _load_glossary_terms(glossary_path)
    transcriber = FasterWhisperTranscriber()
    refiner = MeetingRefiner()
    preprocessor = (
        AudioPreprocessor(AudioPipelineConfig()) if use_preprocessor else None
    )

    sample_results: list[SampleEvalResult] = []
    total_audio_sec = 0.0
    total_asr_sec = 0.0
    total_all_sec = 0.0
    total_kw_gt = 0
    total_kw_before = 0
    total_kw_after = 0

    for row in rows:
        audio_path = Path(row.audio_path)
        duration_sec = _get_wav_duration_sec(audio_path)

        t0 = time.perf_counter()
        if preprocessor is not None:
            with tempfile.TemporaryDirectory() as tmp_dir:
                prep_res = preprocessor.process(audio_path, tmp_dir)
                t_asr_start = time.perf_counter()
                asr_res = transcriber.transcribe_diarized_segments(prep_res.segments)
                t_asr_end = time.perf_counter()
        else:
            t_asr_start = t0
            asr_res = transcriber.transcribe_file(audio_path)
            t_asr_end = time.perf_counter()

        raw_segments = [
            RawTranscriptSegmentInput(
                id=s.id,
                speaker=s.speaker,
                start=s.start,
                end=s.end,
                text=s.text,
            )
            for s in asr_res.segments
        ]
        refined_res = refiner.refine_transcript(raw_segments)
        t_end = time.perf_counter()

        asr_sec = max(0.0, t_asr_end - t_asr_start)
        total_sec = max(0.0, t_end - t0)
        rtf_asr = round(asr_sec / duration_sec, 4) if duration_sec > 0 else 0.0
        rtf_total = round(total_sec / duration_sec, 4) if duration_sec > 0 else 0.0

        hyp_before = " ".join(seg.text for seg in asr_res.segments)
        hyp_after = " ".join(seg.text for seg in refined_res.segments)

        wer_before = _compute_wer(row.ground_truth, hyp_before)
        wer_after = _compute_wer(row.ground_truth, hyp_after)
        der_val = _compute_der(
            Path(row.rttm_path) if row.rttm_path else None,
            [(s.speaker, s.start, s.end) for s in asr_res.segments],
        )

        kw_gt, kw_b, kw_a = _count_keyword_hits(
            row.ground_truth, hyp_before, hyp_after, terms
        )

        total_audio_sec += duration_sec
        total_asr_sec += asr_sec
        total_all_sec += total_sec
        total_kw_gt += kw_gt
        total_kw_before += kw_b
        total_kw_after += kw_a

        sample_results.append(
            SampleEvalResult(
                group=row.group,
                audio_path=str(audio_path),
                audio_duration_sec=round(duration_sec, 3),
                processing_sec_asr=round(asr_sec, 3),
                processing_sec_total=round(total_sec, 3),
                rtf_asr=rtf_asr,
                rtf_total=rtf_total,
                wer_before_llm=wer_before,
                wer_after_llm=wer_after,
                der=der_val,
                glossary_hits_before=kw_b,
                glossary_hits_after=kw_a,
                glossary_total_in_gt=kw_gt,
            )
        )

    groups_order: list[AccentGroup] = [
        "north",
        "south",
        "quang_ngai_clean",
        "quang_ngai_noisy",
    ]
    group_metrics: list[GroupMetrics] = []
    for grp in groups_order:
        items = [s for s in sample_results if s.group == grp]
        if not items:
            continue
        ders = [s.der for s in items if s.der is not None]
        group_metrics.append(
            GroupMetrics(
                group=grp,
                sample_count=len(items),
                avg_wer_before_llm=round(
                    sum(s.wer_before_llm for s in items) / len(items), 4
                ),
                avg_wer_after_llm=round(
                    sum(s.wer_after_llm for s in items) / len(items), 4
                ),
                avg_der=round(sum(ders) / len(ders), 4) if ders else None,
                avg_rtf_asr=round(sum(s.rtf_asr for s in items) / len(items), 4),
                avg_rtf_total=round(sum(s.rtf_total for s in items) / len(items), 4),
            )
        )

    all_ders = [s.der for s in sample_results if s.der is not None]
    n = len(sample_results)
    report = BenchmarkReport(
        total_samples=n,
        overall_wer_before_llm=round(
            sum(s.wer_before_llm for s in sample_results) / n, 4
        )
        if n
        else 0.0,
        overall_wer_after_llm=round(
            sum(s.wer_after_llm for s in sample_results) / n, 4
        )
        if n
        else 0.0,
        overall_der=round(sum(all_ders) / len(all_ders), 4) if all_ders else None,
        overall_rtf_asr=round(total_asr_sec / total_audio_sec, 4)
        if total_audio_sec > 0
        else 0.0,
        overall_rtf_total=round(total_all_sec / total_audio_sec, 4)
        if total_audio_sec > 0
        else 0.0,
        keyword_accuracy=KeywordMetrics(
            total_keywords_in_ground_truth=total_kw_gt,
            matched_before_llm=total_kw_before,
            matched_after_llm=total_kw_after,
            accuracy_before_llm=round(total_kw_before / total_kw_gt, 4)
            if total_kw_gt > 0
            else 1.0,
            accuracy_after_llm=round(total_kw_after / total_kw_gt, 4)
            if total_kw_gt > 0
            else 1.0,
        ),
        groups=group_metrics,
        samples=sample_results,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "report.json").write_text(
        report.model_dump_json(indent=2),
        encoding="utf-8",
    )
    (output_dir / "report.md").write_text(
        _build_markdown_report(report),
        encoding="utf-8",
    )
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark WER, DER, RTF, and glossary keyword accuracy."
    )
    parser.add_argument(
        "--csv",
        type=Path,
        required=True,
        help="Path to test dataset CSV (group, ground_truth, audio_path, [rttm_path]).",
    )
    parser.add_argument(
        "--glossary",
        type=Path,
        default=DEFAULT_GLOSSARY_PATH,
        help="Path to glossary.json.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("ml_ops/eval_benchmark/reports"),
        help="Directory to write report.json and report.md.",
    )
    parser.add_argument(
        "--use-preprocessor",
        action="store_true",
        help="Run AudioPreprocessor (denoise + VAD + diarization) before ASR.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    evaluate_dataset(
        csv_path=args.csv,
        glossary_path=args.glossary,
        output_dir=args.output_dir,
        use_preprocessor=args.use_preprocessor,
    )
