# Tổng Hợp Tiến Độ Dự Án ICP-VBCH & Các Bước Tiếp Theo

Tài liệu này tổng hợp toàn bộ các thành phần đã hoàn thành trong hệ thống **Tạo Biên Bản Cuộc Họp Tự Động (On-Premise)** và lộ trình các bước tiếp theo để huấn luyện AI và vận hành end-to-end với dữ liệu thật.

---

## Phần 1: Những Gì Đã Hoàn Thành

### 1. Frontend (Next.js App Router + Strict TypeScript)
- **DTO & API Client:**
  - `types/meeting.ts`: Định nghĩa interface khớp 100% với DTO backend (`WordItem`, `TranscriptSegment`, `ActionItem`, `MeetingSummary`, `MeetingUploadResponse`, `SegmentUpdateRequest`, `SegmentUpdateResponse`), tuyệt đối không dùng `any`.
  - `lib/api/meetings.ts`: Giao tiếp `POST /meetings/upload` và `PATCH /meetings/{id}/segments/{seg_id}`.
- **Giao diện người dùng (`components/meeting/`):**
  - `AudioUploader.tsx`: Kéo-thả hoặc chọn file `.wav`, `.mp3`, `.m4a`, kiểm tra định dạng, hiển thị trạng thái loading và thông báo lỗi.
  - `TranscriptColumn.tsx`: Trình phát audio đồng bộ timeline, tách rõ từng `speaker`, tự động tô vàng từ có `confidence < 0.75` để thư ký rà soát, click câu bất kỳ để audio `seek` đúng mốc `start`, và nút **Sửa** inline gửi hiệu đính về backend.
  - `SummaryColumn.tsx`: Panel biên bản tóm tắt hiển thị `main_points`, `decisions`, và bảng `action_items` (`task`, `owner`, `deadline`).
  - `MeetingWorkspace.tsx`, `app/page.tsx`, `app/layout.tsx`: Điều phối luồng Upload → Giao diện 2 cột.

### 2. Backend API (FastAPI + Pydantic v2 — `apps/api/`)
- `app/main.py`:
  - Bật CORS cho `http://localhost:3000`.
  - `POST /meetings/upload`: Nhận `.wav`/`.mp3`/`.m4a`, gọi `ffmpeg` (`imageio-ffmpeg` fallback) chuyển đổi sang **WAV 16kHz mono**, lưu tại `apps/api/storage/audio/` (hiện trả mock JSON DTO để test UI).
  - `GET /meetings/{id}/audio`: Phục vụ file audio tĩnh hỗ trợ tua (`seek`) trên trình phát.
  - `PATCH /meetings/{id}/segments/{seg_id}`: Lưu câu thư ký đã sửa vào bảng `feedback_samples` trong PostgreSQL và đẩy tác vụ Celery nhúng biên bản đã duyệt vào `pgvector`.
  - `GET /feedback/export-jsonl`: Xuất dữ liệu `feedback_samples` ra định dạng JSONL phục vụ train lại LoRA định kỳ.
- `app/db/postgres.py` & `app/worker/celery_app.py`: Kết nối PostgreSQL (`pgvector`), lưu feedback, và chạy Celery task nền gọi Ollama `/api/embeddings` (`nomic-embed-text`) hoàn toàn On-Premise.

### 3. Các Module AI & Xử Lý Ngôn Ngữ Cục Bộ (`apps/api/app/services/`)
- **Tiền xử lý âm thanh (`audio_pipeline/`):**
  - `AudioPreprocessor` dạng modular gồm 3 bước bật/tắt độc lập qua `AudioPipelineConfig`:
    1. Khử ồn bằng **DeepFilterNet** (GPU) hoặc fallback **RNNoise** (CPU).
    2. **VAD** bằng `silero-vad` trả về timestamp có tiếng nói.
    3. **Speaker Diarization** bằng `pyannote.audio` (đọc `HF_TOKEN` từ `.env`), cắt audio chunk theo từng người nói và xuất `segments.json`.
- **ASR Engine (`asr_engine/`):**
  - `FasterWhisperTranscriber` dùng `faster-whisper` với `compute_type` đọc từ `.env` (`int8_float16` hoặc `float16`).
  - Nạp danh sách thuật ngữ BSR (`FCC`, `RFCC`, `CDU`, `turnaround`, ...) từ `glossary.json` vào `initial_prompt`, trả về `word_timestamps=True` kèm `probability` từng từ.
- **LLM Post-processing (`llm_postprocess/`):**
  - `MeetingRefiner` gọi local OpenAI-compatible API của **vLLM / Ollama** (`qwen2.5:7b-instruct`), chặn mọi endpoint cloud (On-Premise Security):
    1. Sửa lỗi chính tả phương ngữ Quảng Ngãi kết hợp `glossary.json`, giữ nguyên `speaker` & `start`/`end`, ép đầu ra JSON chuẩn.
    2. Tổng hợp thành biên bản họp (`main_points`, `decisions`, `action_items`).

### 4. ML Ops: Fine-tuning LoRA & Benchmark (`ml_ops/`)
- `ml_ops/lora_training/train_phowhisper_lora.py`: Fine-tune `vinai/PhoWhisper-medium` bằng `peft` (LoRA) trên dataset giọng Quảng Ngãi dạng manifest JSON.
- `ml_ops/lora_training/convert_to_ct2.py`: Merge LoRA adapter và convert sang định dạng **CTranslate2** (`float16` / `int8_float16`) cho `faster-whisper`.
- `ml_ops/eval_benchmark/evaluate.py`: Đánh giá bằng `jiwer` và `pyannote.metrics` trên CSV test (`north`, `south`, `quang_ngai_clean`, `quang_ngai_noisy`), đo **Before vs After LLM** và xuất báo cáo `report.md` / `report.json` gồm WER, DER, RTF, và độ chính xác từ khóa trong `glossary.json`.

### 5. Hạ Tầng On-Premise (`infra/`)
- `infra/docker-compose.yml` & `infra/docker-compose.gpu.yml`: Cấu hình `postgres` (`pgvector/pgvector:pg16`), `redis`, `ollama`, `api`, `worker`, `web`, và `nginx` reverse proxy (`infra/nginx/default.conf`, `infra/postgres/init.sql`).

---

## Phần 2: Các Bước Tiếp Theo Để Train AI & Chạy Thật

### Bước 1: Hoàn thiện môi trường chạy AI & Hạ tầng
1. Tạo `apps/api/.env` từ `apps/api/.env.example` và điền `HF_TOKEN` (sau khi đồng ý điều khoản `pyannote/speaker-diarization-3.1` và `pyannote/segmentation-3.0` trên Hugging Face).
2. Cài đặt các thư viện AI còn lại trong `apps/api/.venv`:
   ```powershell
   cd d:\icp-vbch\apps\api
   .\.venv\Scripts\Activate.ps1
   pip install torch torchaudio deepfilternet pyrnnoise silero-vad pyannote.audio faster-whisper
   pip install transformers datasets peft ctranslate2 jiwer pyannote.metrics
   ```
3. Bật Postgres (`pgvector`), Redis, Ollama và pull 2 model cục bộ:
   ```powershell
   cd d:\icp-vbch\infra
   docker compose up -d postgres redis ollama
   docker exec -it icp-ollama ollama pull qwen2.5:7b-instruct
   docker exec -it icp-ollama ollama pull nomic-embed-text
   ```

### Bước 2: Chuẩn bị Dataset giọng Quảng Ngãi & thuật ngữ BSR
- Thu thập các đoạn audio `.wav` 16kHz mono (5–20 giây/đoạn) và transcript chuẩn tương ứng.
- Lưu thành file `manifest.json` (`[{"audio_filepath": "...", "text": "..."}]`).
- Bổ sung thêm các thuật ngữ riêng của đơn vị vào `apps/api/app/services/asr_engine/glossary.json`.

### Bước 3: Train LoRA & Convert sang CTranslate2 (trên máy có GPU NVIDIA)
```powershell
python ml_ops/lora_training/train_phowhisper_lora.py `
  --manifest data/quang_ngai/manifest.json `
  --model-name vinai/PhoWhisper-medium `
  --output-dir outputs/phowhisper-quangngai-lora `
  --epochs 5

python ml_ops/lora_training/convert_to_ct2.py `
  --base-model vinai/PhoWhisper-medium `
  --lora-dir outputs/phowhisper-quangngai-lora `
  --ct2-output-dir outputs/phowhisper-quangngai-ct2 `
  --quantization int8_float16
```
- Cập nhật `ASR_MODEL_PATH=outputs/phowhisper-quangngai-ct2` trong `apps/api/.env`.

### Bước 4: Đánh giá chất lượng trước khi đưa vào sử dụng
```powershell
python ml_ops/eval_benchmark/evaluate.py `
  --csv ml_ops/eval_benchmark/sample_dataset.csv `
  --output-dir ml_ops/eval_benchmark/reports `
  --use-preprocessor
```
Kiểm tra `ml_ops/eval_benchmark/reports/report.md` để so sánh WER, DER, RTF và độ chính xác từ khóa kỹ thuật trước & sau LLM refiner.

### Bước 5: Nối Pipeline AI thật thay cho Mock trong Backend
- Cập nhật `POST /meetings/upload` (và Celery worker) trong `apps/api/app/main.py` để thay thế `build_mock_meeting_response(...)` bằng luồng xử lý thật:
  1. `AudioPreprocessor.process(...)` (khử ồn + VAD + Diarization)
  2. `FasterWhisperTranscriber.transcribe_diarized_segments(...)` (ASR + word timestamps/confidence)
  3. `MeetingRefiner.refine_transcript(...)` & `MeetingRefiner.summarize_meeting(...)` (hiệu đính phương ngữ + tóm tắt biên bản)
- Sau khi triển khai, dữ liệu thư ký sửa qua UI (`PATCH /meetings/{id}/segments/{seg_id}`) sẽ được thu thập tự động vào PostgreSQL (`GET /feedback/export-jsonl`) để tái huấn luyện LoRA định kỳ.
