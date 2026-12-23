from app.schemas.meeting import (
    ActionItem,
    MeetingSummary,
    MeetingUploadResponse,
    TranscriptSegment,
    WordItem,
)

_LOW_CONFIDENCE_TOKENS: dict[str, float] = {
    "diarization": 0.61,
    "pipeline": 0.68,
    "Q3": 0.72,
    "16kHz": 0.66,
    "API": 0.73,
    "benchmark": 0.59,
}


def _build_words(text: str, start: float, end: float) -> list[WordItem]:
    tokens = text.split()
    if not tokens:
        return []

    total_duration = max(end - start, 0.2)
    step = total_duration / len(tokens)
    words: list[WordItem] = []

    for index, token in enumerate(tokens):
        word_start = round(start + index * step, 2)
        word_end = round(min(end, start + (index + 1) * step), 2)
        cleaned = token.strip(".,!?:;()\"")
        confidence = _LOW_CONFIDENCE_TOKENS.get(
            cleaned,
            round(0.84 + ((index % 5) * 0.03), 2),
        )
        words.append(
            WordItem(
                word=token,
                start=word_start,
                end=word_end,
                confidence=min(confidence, 0.99),
            )
        )

    return words


def build_mock_meeting_response(
    meeting_id: str,
    audio_url: str,
    duration: float,
) -> MeetingUploadResponse:
    effective_duration = duration if duration > 0 else 24.0

    raw_segments: list[tuple[str, str, float, float, str]] = [
        (
            "seg-1",
            "Chủ tọa - Anh Minh",
            0.0,
            min(5.5, effective_duration),
            "Chào anh chị, hôm nay chúng ta chốt tiến độ hệ thống biên bản cuộc họp Q3.",
        ),
        (
            "seg-2",
            "Kỹ thuật - Anh Tuấn",
            min(5.5, effective_duration * 0.25),
            min(12.0, effective_duration * 0.55),
            "Phần pipeline chuẩn hóa âm thanh 16kHz mono và diarization đã chạy ổn định trên môi trường thử nghiệm.",
        ),
        (
            "seg-3",
            "Thư ký - Chị Lan",
            min(12.0, effective_duration * 0.55),
            min(18.5, effective_duration * 0.8),
            "Cần đánh dấu các từ có độ tin cậy thấp để rà soát nhanh trước khi xuất biên bản chính thức.",
        ),
        (
            "seg-4",
            "Chủ tọa - Anh Minh",
            min(18.5, effective_duration * 0.8),
            effective_duration,
            "Nhất trí, nhóm backend hoàn thiện API và gửi kết quả benchmark vào thứ Sáu tuần này.",
        ),
    ]

    segments: list[TranscriptSegment] = []
    for seg_id, speaker, start, end, text in raw_segments:
        safe_start = round(max(0.0, min(start, effective_duration)), 2)
        safe_end = round(max(safe_start, min(end, effective_duration)), 2)
        segments.append(
            TranscriptSegment(
                id=seg_id,
                speaker=speaker,
                start=safe_start,
                end=safe_end,
                text=text,
                words=_build_words(text, safe_start, safe_end),
            )
        )

    summary = MeetingSummary(
        main_points=[
            "Đánh giá tiến độ hệ thống tạo biên bản cuộc họp tự động cho quý Q3.",
            "Pipeline chuẩn hóa audio WAV 16kHz mono và tách người nói đã hoạt động trên môi trường thử nghiệm.",
            "Bổ sung cơ chế tô vàng các từ có confidence dưới 0.75 giúp thư ký rà soát nhanh.",
        ],
        decisions=[
            "Chuẩn hóa toàn bộ file âm thanh đầu vào về định dạng WAV 16kHz mono.",
            "Áp dụng ngưỡng confidence < 0.75 để cảnh báo từ cần kiểm tra lại.",
        ],
        action_items=[
            ActionItem(
                task="Hoàn thiện API upload và serve audio tĩnh cho giao diện Next.js",
                owner="Anh Tuấn",
                deadline="Thứ Tư tuần này",
            ),
            ActionItem(
                task="Kiểm thử giao diện rà soát transcript và bảng tóm tắt biên bản",
                owner="Chị Lan",
                deadline="Thứ Năm tuần này",
            ),
            ActionItem(
                task="Gửi báo cáo benchmark độ chính xác nhận dạng giọng nói",
                owner="Anh Minh",
                deadline="Thứ Sáu tuần này",
            ),
        ],
    )

    return MeetingUploadResponse(
        meeting_id=meeting_id,
        audio_url=audio_url,
        duration=effective_duration,
        segments=segments,
        summary=summary,
    )
