from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, PlainTextResponse

from app.schemas.meeting import (
    MeetingUploadResponse,
    SegmentUpdateRequest,
    SegmentUpdateResponse,
)
from app.services.audio import (
    ensure_audio_storage_dir,
    get_meeting_audio_path,
    save_and_convert_to_wav_16k_mono,
)
from app.services.feedback_rag import (
    export_feedback_as_jsonl,
    record_segment_feedback_and_maybe_index,
)
from app.services.mock_meeting import build_mock_meeting_response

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


@app.on_event("startup")
def on_startup() -> None:
    ensure_audio_storage_dir()


@app.get("/health")
def health_check() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/meetings/upload", response_model=MeetingUploadResponse)
async def upload_meeting_audio(
    file: UploadFile = File(...),
) -> MeetingUploadResponse:
    meeting_id, _output_path, duration = await save_and_convert_to_wav_16k_mono(file)
    audio_url = f"/meetings/{meeting_id}/audio"
    return build_mock_meeting_response(
        meeting_id=meeting_id,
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
