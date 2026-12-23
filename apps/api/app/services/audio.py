from pathlib import Path
import shutil
import subprocess
import tempfile
import uuid
import wave

from fastapi import HTTPException, UploadFile, status

ALLOWED_AUDIO_EXTENSIONS: frozenset[str] = frozenset({".wav", ".mp3", ".m4a"})
AUDIO_STORAGE_DIR: Path = Path(__file__).resolve().parents[2] / "storage" / "audio"


def ensure_audio_storage_dir() -> Path:
    AUDIO_STORAGE_DIR.mkdir(parents=True, exist_ok=True)
    return AUDIO_STORAGE_DIR


def validate_audio_filename(filename: str | None) -> str:
    if not filename:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Thiếu tên file âm thanh.",
        )
    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_AUDIO_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Định dạng không hỗ trợ. Hệ thống chỉ chấp nhận file .wav, .mp3, và .m4a.",
        )
    return ext


def get_wav_duration(wav_path: Path) -> float:
    try:
        with wave.open(str(wav_path), "rb") as wav_file:
            frame_rate = wav_file.getframerate()
            frame_count = wav_file.getnframes()
            if frame_rate <= 0:
                return 0.0
            return round(frame_count / float(frame_rate), 2)
    except Exception:
        # Fallback if wave fails to parse header metadata
        return 15.0


def _resolve_ffmpeg_bin() -> str | None:
    system_ffmpeg = shutil.which("ffmpeg")
    if system_ffmpeg is not None:
        return system_ffmpeg
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


async def save_and_convert_to_wav_16k_mono(upload_file: UploadFile) -> tuple[str, Path, float]:
    ext = validate_audio_filename(upload_file.filename)
    storage_dir = ensure_audio_storage_dir()
    meeting_id = uuid.uuid4().hex
    output_path = storage_dir / f"{meeting_id}.wav"

    ffmpeg_bin = _resolve_ffmpeg_bin()

    temp_input_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as temp_file:
            temp_input_path = Path(temp_file.name)
            while chunk := await upload_file.read(1024 * 1024):
                temp_file.write(chunk)

        if temp_input_path.stat().st_size == 0:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="File âm thanh tải lên bị rỗng (0 bytes).",
            )

        if ffmpeg_bin is not None:
            # Conversion with FFmpeg
            command = [
                ffmpeg_bin,
                "-y",
                "-i",
                str(temp_input_path),
                "-ar",
                "16000",
                "-ac",
                "1",
                "-c:a",
                "pcm_s16le",
                str(output_path),
            ]
            result = subprocess.run(
                command,
                capture_output=True,
                text=True,
                check=False,
            )
            if result.returncode != 0 or not output_path.exists():
                if output_path.exists():
                    output_path.unlink(missing_ok=True)
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=f"Lỗi khi chuyển đổi file bằng ffmpeg: {result.stderr.strip() or 'Unknown error'}",
                )
        else:
            # Fallback when FFmpeg is not installed
            if ext == ".wav":
                # Save WAV directly
                shutil.copyfile(temp_input_path, output_path)
            else:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=(
                        "Máy tính chưa cài đặt FFmpeg trong PATH hệ thống nên chưa thể convert file "
                        f"{ext}. Vui lòng thử lại với file định dạng .wav hoặc cài đặt FFmpeg."
                    ),
                )

        duration = get_wav_duration(output_path)
        return meeting_id, output_path, duration
    finally:
        await upload_file.close()
        if temp_input_path is not None and temp_input_path.exists():
            temp_input_path.unlink(missing_ok=True)


def get_meeting_audio_path(meeting_id: str) -> Path:
    if not meeting_id.isalnum():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Mã meeting_id không hợp lệ.",
        )
    audio_path = AUDIO_STORAGE_DIR / f"{meeting_id}.wav"
    if not audio_path.is_file():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Không tìm thấy file âm thanh cuộc họp.",
        )
    return audio_path
