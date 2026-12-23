import json

from app.db.postgres import fetch_feedback_samples_for_lora, insert_feedback_sample
from app.schemas.meeting import SegmentUpdateRequest, SegmentUpdateResponse


def record_segment_feedback_and_maybe_index(
    meeting_id: str,
    segment_id: str,
    payload: SegmentUpdateRequest,
) -> SegmentUpdateResponse:
    """Persist corrected transcript pair for LoRA retraining and enqueue RAG indexing."""
    feedback_id = insert_feedback_sample(
        meeting_id=meeting_id,
        segment_id=segment_id,
        audio_chunk_path=payload.audio_chunk_path,
        original_text=payload.original_text,
        corrected_text=payload.corrected_text,
        speaker_id=payload.speaker_id,
    )

    rag_indexed = False
    if payload.approve_and_index and payload.approved_minutes_text:
        from app.worker.celery_app import index_meeting_minutes_task

        index_meeting_minutes_task.delay(
            meeting_id=meeting_id,
            content=payload.approved_minutes_text.strip(),
        )
        rag_indexed = True

    return SegmentUpdateResponse(
        meeting_id=meeting_id,
        segment_id=segment_id,
        feedback_id=feedback_id,
        corrected_text=payload.corrected_text,
        rag_indexed=rag_indexed,
    )


def export_feedback_as_jsonl() -> str:
    """Export collected feedback_samples as JSONL lines for periodic LoRA retraining."""
    rows = fetch_feedback_samples_for_lora()
    return "\n".join(json.dumps(row, ensure_ascii=False) for row in rows)
