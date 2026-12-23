import ipaddress
import json
import os
from pathlib import Path
from typing import Any
from urllib.parse import urlparse
import urllib.request

from dotenv import load_dotenv

from app.schemas.meeting import MeetingSummary
from app.services.asr_engine.transcriber import DEFAULT_GLOSSARY_PATH
from app.services.llm_postprocess.schemas import (
    LLMConfig,
    RawTranscriptSegmentInput,
    RefinedSegment,
    RefinedTranscriptResult,
)

_LOCAL_HOSTNAMES: frozenset[str] = frozenset(
    {"localhost", "127.0.0.1", "0.0.0.0", "::1", "host.docker.internal", "vllm", "ollama"}
)


def _ensure_on_premise_url(base_url: str) -> str:
    """Enforce On-Premise Security: reject cloud LLM endpoints."""
    parsed = urlparse(base_url.strip())
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise ValueError(f"Invalid LLM base_url: {base_url}")

    host = parsed.hostname.lower()
    if host in _LOCAL_HOSTNAMES or host.endswith(".local"):
        return base_url.rstrip("/")

    try:
        ip = ipaddress.ip_address(host)
        if ip.is_private or ip.is_loopback:
            return base_url.rstrip("/")
    except ValueError:
        pass

    raise ValueError(
        f"Blocked non-local LLM endpoint '{base_url}'. "
        "On-Premise Security only allows local or private-network vLLM/Ollama URLs."
    )


def load_llm_config_from_env() -> LLMConfig:
    """Load local LLM endpoint configuration from environment variables."""
    load_dotenv()

    base_url = _ensure_on_premise_url(
        os.getenv("LLM_BASE_URL", "http://localhost:11434/v1")
    )
    model = os.getenv("LLM_MODEL", "qwen2.5:7b-instruct").strip() or "qwen2.5:7b-instruct"
    api_key = os.getenv("LLM_API_KEY", "ollama").strip() or "ollama"
    timeout_seconds = float(os.getenv("LLM_TIMEOUT_SECONDS", "120"))
    glossary_path = os.getenv("ASR_GLOSSARY_PATH", "").strip() or str(DEFAULT_GLOSSARY_PATH)

    return LLMConfig(
        base_url=base_url,
        model=model,
        api_key=api_key,
        timeout_seconds=timeout_seconds,
        glossary_path=glossary_path,
    )


def _load_glossary_terms(glossary_path: str | Path | None) -> list[str]:
    path = Path(glossary_path) if glossary_path else DEFAULT_GLOSSARY_PATH
    if not path.is_file():
        return []
    payload = json.loads(path.read_text(encoding="utf-8"))
    terms = payload.get("terms", [])
    if not isinstance(terms, list):
        return []
    return [str(term).strip() for term in terms if str(term).strip()]


def _extract_json_object(raw_text: str) -> dict[str, Any]:
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        if len(lines) >= 3 and lines[-1].strip().startswith("```"):
            cleaned = "\n".join(lines[1:-1]).strip()
    parsed = json.loads(cleaned)
    if not isinstance(parsed, dict):
        raise ValueError("LLM response JSON root must be an object.")
    return parsed


class MeetingRefiner:
    """Local vLLM/Ollama post-processor for dialect correction and meeting summarization."""

    def __init__(self, config: LLMConfig | None = None) -> None:
        self.config = config or load_llm_config_from_env()
        _ensure_on_premise_url(self.config.base_url)
        self.glossary_terms = _load_glossary_terms(self.config.glossary_path)

    def _chat_completion_json(
        self,
        system_prompt: str,
        user_prompt: str,
    ) -> dict[str, Any]:
        endpoint = f"{self.config.base_url.rstrip('/')}/chat/completions"
        payload: dict[str, Any] = {
            "model": self.config.model,
            "temperature": self.config.temperature,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.config.api_key}",
        }

        raw_response = self._post_json(endpoint, headers, payload)
        choices = raw_response.get("choices", [])
        if not choices:
            raise RuntimeError("Local LLM returned empty choices.")

        content = str(choices[0].get("message", {}).get("content", "")).strip()
        if not content:
            raise RuntimeError("Local LLM returned empty message content.")

        return _extract_json_object(content)

    def _post_json(
        self,
        url: str,
        headers: dict[str, str],
        payload: dict[str, Any],
    ) -> dict[str, Any]:
        try:
            import httpx

            with httpx.Client(timeout=self.config.timeout_seconds) as client:
                response = client.post(url, headers=headers, json=payload)
                response.raise_for_status()
                return response.json()
        except ImportError:
            body = json.dumps(payload).encode("utf-8")
            req = urllib.request.Request(url, data=body, headers=headers, method="POST")
            with urllib.request.urlopen(req, timeout=self.config.timeout_seconds) as resp:
                return json.loads(resp.read().decode("utf-8"))

    def refine_transcript(
        self,
        segments: list[RawTranscriptSegmentInput],
    ) -> RefinedTranscriptResult:
        """Task 1: Correct Quang Ngai dialect ASR errors while keeping speaker & timestamps."""
        if not segments:
            return RefinedTranscriptResult(segments=[])

        glossary_line = ", ".join(self.glossary_terms)
        system_prompt = (
            "Bạn là thư ký kỹ thuật tại Nhà máy Lọc dầu Dung Quất (BSR). "
            "Nhiệm vụ: sửa lỗi chính tả tiếng Việt và lỗi nhận dạng giọng nói do phương ngữ Quảng Ngãi "
            "trong danh sách các đoạn transcript. "
            "QUY TẮC BẮT BUỘC:\n"
            "1. Giữ nguyên tuyệt đối số lượng đoạn, 'id', 'speaker', 'start', 'end'.\n"
            "2. Chỉ sửa trường 'text' cho đúng chính tả và đúng thuật ngữ chuyên ngành.\n"
            "3. Trả về DUY NHẤT JSON hợp lệ có cấu trúc: "
            '{"segments": [{"id": "...", "speaker": "...", "start": 0.0, "end": 0.0, "text": "..."}]}.'
        )
        user_payload = {
            "glossary_terms": glossary_line,
            "segments": [seg.model_dump() for seg in segments],
        }
        raw_json = self._chat_completion_json(
            system_prompt=system_prompt,
            user_prompt=json.dumps(user_payload, ensure_ascii=False),
        )
        parsed = RefinedTranscriptResult.model_validate(raw_json)

        # Guarantee original speaker & timestamps even if the LLM drifted a value.
        by_id = {item.id: item.text.strip() for item in parsed.segments}
        preserved_segments = [
            RefinedSegment(
                id=orig.id,
                speaker=orig.speaker,
                start=orig.start,
                end=orig.end,
                text=by_id.get(orig.id, orig.text),
            )
            for orig in segments
        ]
        return RefinedTranscriptResult(segments=preserved_segments)

    def summarize_meeting(
        self,
        segments: list[RefinedSegment],
    ) -> MeetingSummary:
        """Task 2: Generate structured meeting minutes (main points, decisions, action items)."""
        if not segments:
            return MeetingSummary(main_points=[], decisions=[], action_items=[])

        system_prompt = (
            "Bạn là thư ký cuộc họp chuyên nghiệp tại BSR. "
            "Hãy tổng hợp nội dung cuộc họp từ transcript thành biên bản JSON chuẩn. "
            "Trả về DUY NHẤT JSON hợp lệ theo schema:\n"
            "{\n"
            '  "main_points": ["Ý chính 1", "..."],\n'
            '  "decisions": ["Quyết định/Kết luận 1", "..."],\n'
            '  "action_items": [{"task": "Đầu việc", "owner": "Người phụ trách", "deadline": "Hạn chót"}]\n'
            "}"
        )
        transcript_lines = [
            f"[{seg.start:.2f}s - {seg.end:.2f}s] {seg.speaker}: {seg.text}"
            for seg in segments
        ]
        raw_json = self._chat_completion_json(
            system_prompt=system_prompt,
            user_prompt="\n".join(transcript_lines),
        )
        return MeetingSummary.model_validate(raw_json)
