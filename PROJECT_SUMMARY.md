# Tổng Hợp Tiến Độ Dự Án ICP-VBCH & Hướng Phát Triển Tiếp Theo

Tài liệu này tổng hợp toàn bộ các thành phần đã hoàn thành trong hệ thống **Tạo Biên Bản Cuộc Họp Tự Động On-Premise (BSR)** và lộ trình phát triển tiếp theo.

---

## Phần 1: Những Gì Đã Hoàn Thành

### 1. Frontend (Next.js App Router + Strict TypeScript)
- **DTO & API Client:**
  - `types/meeting.ts`: Định nghĩa interface khớp 100% với DTO backend (`DialectRegion`, `WordItem`, `TranscriptSegment` kèm `speaker_name?`, `region`, `region_confidence`, `ActionItem`, `MeetingSummary`, `MeetingUploadResponse`, `SegmentUpdateRequest`, `SegmentUpdateResponse`, `SpeakerEnrollResponse`), tuyệt đối không dùng `any`.
  - `lib/api/meetings.ts`: Tích hợp `uploadMeetingAudio`, `updateMeetingSegment`, và `enrollSpeaker`.
- **Giao diện người dùng (`components/meeting/`):**
  - `AudioUploader.tsx`: Kéo-thả hoặc chọn file `.wav`, `.mp3`, `.m4a`, kiểm tra định dạng, hiển thị trạng thái loading và thông báo lỗi.
  - `TranscriptColumn.tsx`: Trình phát audio đồng bộ timeline, click câu để tua đúng giây `start`, tô vàng từ có `confidence < 0.75`, hiển thị tên người nói (`speaker_name ?? speaker`) kèm **badge vùng giọng** (tô màu nổi bật cho `quang_ngai` + tooltip `region_confidence`), và nút **Sửa** inline gửi hiệu đính về backend.
  - `SummaryColumn.tsx`: Panel biên bản tóm tắt hiển thị `main_points`, `decisions`, và bảng `action_items` (`task`, `owner`, `deadline`).
  - `SpeakerEnrollForm.tsx`: Form đăng ký giọng nói nhân sự (`full_name`, `department`, `default_region`, file audio mẫu) gọi `POST /speakers/enroll`.
  - `MeetingWorkspace.tsx`, `app/page.tsx`, `app/layout.tsx`: Điều phối luồng Upload → Giao diện 2 cột.

### 2. Backend API & Cơ Sở Dữ Liệu (`apps/api/`)
- **Endpoints (`app/main.py` & `app/schemas/meeting.py`):**
  - `POST /meetings/upload`: Convert `.wav`/`.mp3`/`.m4a` sang **WAV 16kHz mono** bằng `ffmpeg` (`imageio-ffmpeg` fallback). Hỗ trợ cờ `USE_MOCK_PIPELINE` (`true`: trả mock JSON để test UI; `false`: chạy pipeline AI đầy đủ).
  - `GET /meetings/{id}/audio`: Phục vụ file audio tĩnh hỗ trợ tua (`seek`).
  - `POST /speakers/enroll`: Nhận thông tin nhân sự + audio mẫu → convert WAV 16kHz mono → trích voiceprint 192 chiều bằng `SpeakerIdentifier` → lưu PostgreSQL qua `upsert_speaker_profile`.
  - `PATCH /meetings/{id}/segments/{seg_id}`: Lưu cặp sửa lỗi vào bảng `feedback_samples` và kích hoạt Celery task nhúng biên bản đã duyệt vào `pgvector`.
  - `GET /feedback/export-jsonl`: Xuất dữ liệu `feedback_samples` ra JSONL phục vụ train lại LoRA định kỳ.
- **PostgreSQL + pgvector (`app/db/postgres.py` & `infra/postgres/init.sql`):**
  - Bảng `feedback_samples`: Lưu cặp `(audio_chunk_path, original_text, corrected_text, speaker_id)`.
  - Bảng `meeting_minute_embeddings`: Lưu vector 768 chiều kèm HNSW index phục vụ RAG.
  - Bảng `speaker_profiles`: Lưu voiceprint `vector(192)` kèm HNSW index; hỗ trợ `upsert_speaker_profile(...)` và `match_speaker_by_embedding(..., threshold=0.75)` dùng Cosine Distance (`<=>`).
- **Celery Worker (`app/worker/celery_app.py`):**
  - Chạy tác vụ nền gọi Ollama cục bộ `/api/embeddings` (`nomic-embed-text`) lưu vector biên bản vào `pgvector`, không block FastAPI event loop.

### 3. Pipeline AI Cục Bộ (`apps/api/app/services/`)
- **Tiền xử lý âm thanh (`audio_pipeline/`):**
  - `preprocessor.py` (`AudioPreprocessor`): 3 bước modular bật/tắt bằng `AudioPipelineConfig`: (1) khử ồn **DeepFilterNet** (GPU) / **RNNoise** (CPU fallback), (2) **VAD** (`silero-vad`), (3) **Speaker Diarization** (`pyannote.audio`, đọc `HF_TOKEN` từ `.env`), xuất `segments.json` + audio chunks.
  - `speaker_identifier.py` (`SpeakerIdentifier`): Trích xuất embedding 192 chiều bằng `speechbrain/spkrec-ecapa-voxceleb` (có fallback dummy vector deterministic khi thiếu weight).
  - `dialect_classifier.py` (`DialectClassifier`): Phân loại audio chunk thành 4 nhãn `north`, `south`, `central_other`, `quang_ngai` kèm `confidence` (có fallback mặc định khi chưa nạp checkpoint).
- **ASR Engine (`asr_engine/`):**
  - `transcriber.py` (`FasterWhisperTranscriber`) + `glossary.json`: Dùng `faster-whisper` (`compute_type` `int8_float16` / `float16`), nạp thuật ngữ BSR (`FCC`, `RFCC`, `CDU`, `turnaround`, ...) vào `initial_prompt`, trả về `word_timestamps=True` + `probability`, hỗ trợ `use_quang_ngai_lora=True` khi `region == "quang_ngai"`.
- **LLM Post-processing (`llm_postprocess/`):**
  - `refiner.py` (`MeetingRefiner`): Gọi local OpenAI-compatible API của **vLLM / Ollama** (`qwen2.5:7b-instruct`), chặn mọi endpoint cloud (On-Premise Security), thực hiện hiệu đính chính tả phương ngữ Quảng Ngãi (giữ nguyên speaker & timestamp) và tổng hợp biên bản họp.

### 4. ML Ops & Hạ Tầng On-Premise (`ml_ops/` & `infra/`)
- **LoRA Fine-tuning & Convert CTranslate2 (`ml_ops/lora_training/`):** `train_phowhisper_lora.py` (`peft`) và `convert_to_ct2.py` (merge & convert CTranslate2).
- **Benchmark (`ml_ops/eval_benchmark/`):** `evaluate.py` dùng `jiwer` và `pyannote.metrics` đo WER theo 4 nhóm giọng, DER, RTF, và độ chính xác từ khóa `glossary.json` (Before vs After LLM), xuất `report.md` & `report.json`.
- **Docker Compose (`infra/`):** `docker-compose.yml` (CPU mặc định) và `docker-compose.gpu.yml` (NVIDIA GPU passthrough) gồm `postgres` (`pgvector`), `redis`, `ollama`, `api`, `worker`, `web`, và `nginx` reverse proxy.

---

## Phần 2: Hướng Phát Triển Tiếp Theo

### 1. Hoàn thiện trải nghiệm trên Giao diện Web
- Gắn `SpeakerEnrollForm` vào thanh điều hướng / tab riêng trong `MeetingWorkspace.tsx` để thư ký đăng ký giọng nói nhân sự trực tiếp trên UI.
- Thêm nút **Duyệt & Lưu vào RAG** (`approve_and_index: true`) ở cột phải `SummaryColumn.tsx` để kích hoạt Celery nhúng biên bản vào `pgvector`.
- Bổ sung trang/khung **Hỏi đáp lịch sử cuộc họp (RAG Q&A)** và nút **Xuất biên bản Word (`.docx`) / PDF** theo mẫu biểu BSR.

### 2. Nâng cấp xử lý Async cho cuộc họp dài
- Chuyển luồng `USE_MOCK_PIPELINE=false` trong `POST /meetings/upload` sang **Celery Async Job** (trả `job_id` ngay + endpoint `GET /meetings/{id}/status` hoặc polling trên UI) để xử lý file ghi âm 30–60 phút không bị HTTP timeout.

### 3. Chuẩn bị dữ liệu & Huấn luyện AI chuyên sâu cho BSR
- Thu thập tập audio giọng Quảng Ngãi (16kHz mono) + transcript chuẩn, cập nhật đầy đủ thuật ngữ đơn vị vào `glossary.json`.
- Chạy `train_phowhisper_lora.py` → `convert_to_ct2.py` → cấu hình `ASR_QUANG_NGAI_LORA_MODEL_PATH` trong `apps/api/.env`.
- Train checkpoint cho `DialectClassifier` (4 nhãn vùng miền) và chạy `ml_ops/eval_benchmark/evaluate.py` để nghiệm thu WER / DER / RTF trước khi triển khai chính thức.

### 4. Tích hợp RAG Hỏi Đáp Lịch Sử Cuộc Họp
- Thêm endpoint `POST /meetings/ask` truy vấn Cosine Distance trên `meeting_minute_embeddings` (`pgvector`) kết hợp `qwen2.5:7b-instruct` cục bộ để tra cứu quyết định và đầu việc của các cuộc họp trước.
