import os
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, PlainTextResponse

from app.db.postgres import match_speaker_by_embedding, upsert_speaker_profile
from app.schemas.meeting import (
    MeetingUploadResponse,
    SegmentUpdateRequest,
    SegmentUpdateResponse,
    SpeakerEnrollResponse,
    TranscriptSegment,
    WordItem,
)
from app.services.asr_engine import FasterWhisperTranscriber
from app.services.audio import (
    ensure_audio_storage_dir,
    get_meeting_audio_path,
    save_and_convert_to_wav_16k_mono,
)
from app.services.audio_pipeline import AudioPipelineConfig, AudioPreprocessor
from app.services.audio_pipeline.dialect_classifier import DialectClassifier
from app.services.audio_pipeline.speaker_identifier import SpeakerIdentifier
from app.services.feedback_rag import (
    export_feedback_as_jsonl,
    record_segment_feedback_and_maybe_index,
)
from app.services.llm_postprocess import (
    MeetingRefiner,
    RawTranscriptSegmentInput,
)
from app.services.mock_meeting import build_mock_meeting_response

load_dotenv()

app = FastAPI(
    title="ICP Meeting Minutes API",
    version="0.1.0",
    description="Backend API for uploading meeting audio, converting to 16kHz mono WAV, and returning transcript/summary DTOs.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "http://127.0.0.1:3000",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _use_mock_pipeline() -> bool:
    raw = os.getenv("USE_MOCK_PIPELINE", "true").strip().lower()
    return raw in {"1", "true", "yes"}


def _run_full_meeting_pipeline(
    meeting_id: str,
    wav_path: Path,
    audio_url: str,
    duration: float,
) -> MeetingUploadResponse:
    """Run local pipeline: AudioPreprocessor -> SpeakerIdentifier -> DialectClassifier -> ASR -> LLM."""
    pipeline_out_dir = wav_path.parent / "pipeline" / meeting_id
    preprocessor = AudioPreprocessor(AudioPipelineConfig())
    prep_result = preprocessor.process(wav_path=wav_path, output_dir=pipeline_out_dir)

    speaker_identifier = SpeakerIdentifier()
    dialect_classifier = DialectClassifier()
    transcriber = FasterWhisperTranscriber()
    refiner = MeetingRefiner()

    raw_segments_for_llm: list[RawTranscriptSegmentInput] = []
    segment_metadata: dict[str, tuple[str | None, str, float, list[WordItem]]] = {}
    seg_counter = 1

    for diarized_seg in prep_result.segments:
        chunk_path = Path(diarized_seg.audio_chunk_path)
        embedding = speaker_identifier.extract_embedding(chunk_path)

        matched_speaker: dict[str, object] | None = None
        try:
            matched_speaker = match_speaker_by_embedding(embedding)
        except Exception:
            matched_speaker = None

        speaker_name = (
            str(matched_speaker["full_name"])
            if matched_speaker and "full_name" in matched_speaker
            else None
        )

        dialect_pred = dialect_classifier.classify(chunk_path)
        region = dialect_pred.dialect
        region_confidence = dialect_pred.confidence

        asr_result = transcriber.transcribe_file(
            wav_path=chunk_path,
            speaker_id=diarized_seg.speaker_id,
            use_quang_ngai_lora=(region == "quang_ngai"),
        )

        for asr_seg in asr_result.segments:
            seg_id = f"seg-{seg_counter}"
            seg_counter += 1

            aligned_words = [
                WordItem(
                    word=w.word,
                    start=round(diarized_seg.start + w.start, 3),
                    end=round(diarized_seg.start + w.end, 3),
                    confidence=w.confidence,
                )
                for w in asr_seg.words
            ]
            seg_start = round(diarized_seg.start + asr_seg.start, 3)
            seg_end = round(diarized_seg.start + asr_seg.end, 3)

            raw_segments_for_llm.append(
                RawTranscriptSegmentInput(
                    id=seg_id,
                    speaker=diarized_seg.speaker_id,
                    start=seg_start,
                    end=seg_end,
                    text=asr_seg.text,
                )
            )
            segment_metadata[seg_id] = (
                speaker_name,
                region,
                region_confidence,
                aligned_words,
            )

    refined_result = refiner.refine_transcript(raw_segments_for_llm)
    summary = refiner.summarize_meeting(refined_result.segments)

    final_segments: list[TranscriptSegment] = []
    for refined_seg in refined_result.segments:
        speaker_name, region, region_confidence, words = segment_metadata[refined_seg.id]
        final_segments.append(
            TranscriptSegment(
                id=refined_seg.id,
                speaker=refined_seg.speaker,
                speaker_name=speaker_name,
                region=region,
                region_confidence=region_confidence,
                start=refined_seg.start,
                end=refined_seg.end,
                text=refined_seg.text,
                words=words,
            )
        )

    return MeetingUploadResponse(
        meeting_id=meeting_id,
        audio_url=audio_url,
        duration=duration,
        segments=final_segments,
        summary=summary,
    )


@app.on_event("startup")
def on_startup() -> None:
    ensure_audio_storage_dir()


@app.get("/health")
def health_check() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/speakers/enroll", response_model=SpeakerEnrollResponse)
async def enroll_speaker(
    full_name: str = Form(...),
    department: str = Form(...),
    default_region: str = Form(...),
    file: UploadFile = File(...),
) -> SpeakerEnrollResponse:
    _temp_id, wav_path, _duration = await save_and_convert_to_wav_16k_mono(file)
    embedding = SpeakerIdentifier().extract_embedding(wav_path)
    speaker_id = upsert_speaker_profile(
        full_name=full_name.strip(),
        department=department.strip(),
        default_region=default_region.strip(),
        embedding=embedding,
    )
    return SpeakerEnrollResponse(
        speaker_id=speaker_id,
        full_name=full_name.strip(),
        department=department.strip(),
        default_region=default_region.strip(),
        embedding_dim=len(embedding),
    )


@app.post("/meetings/upload", response_model=MeetingUploadResponse)
async def upload_meeting_audio(
    file: UploadFile = File(...),
) -> MeetingUploadResponse:
    meeting_id, output_path, duration = await save_and_convert_to_wav_16k_mono(file)
    audio_url = f"/meetings/{meeting_id}/audio"

    if _use_mock_pipeline():
        return build_mock_meeting_response(
            meeting_id=meeting_id,
            audio_url=audio_url,
            duration=duration,
        )

    return _run_full_meeting_pipeline(
        meeting_id=meeting_id,
        wav_path=output_path,
        audio_url=audio_url,
        duration=duration,
    )


@app.get("/meetings/{meeting_id}/audio")
def get_meeting_audio(meeting_id: str) -> FileResponse:
    audio_path = get_meeting_audio_path(meeting_id)
    return FileResponse(
        path=audio_path,
        media_type="audio/wav",
        filename=f"{meeting_id}.wav",
    )


@app.patch(
    "/meetings/{meeting_id}/segments/{segment_id}",
    response_model=SegmentUpdateResponse,
)
def update_meeting_segment(
    meeting_id: str,
    segment_id: str,
    payload: SegmentUpdateRequest,
) -> SegmentUpdateResponse:
    return record_segment_feedback_and_maybe_index(
        meeting_id=meeting_id,
        segment_id=segment_id,
        payload=payload,
    )


@app.get("/feedback/export-jsonl", response_class=PlainTextResponse)
def export_feedback_jsonl() -> PlainTextResponse:
    return PlainTextResponse(
        content=export_feedback_as_jsonl(),
        media_type="application/x-ndjson",
    )
