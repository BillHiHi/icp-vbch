Trước khi giao việc, hãy tạo 1 file quy tắc trong thư mục gốc để Antigravity không tự ý viết code rác hoặc hardcode:

Luôn xuất Implementation Plan (danh sách file sẽ tạo/sửa, input/output DTO) trước khi viết code.

Backend (Python): Dùng Pydantic v2, type hints đầy đủ, xử lý tác vụ nặng qua Celery/Redis Queue (không block FastAPI event loop).

Frontend (TypeScript): Nghiêm cấm dùng any, định nghĩa rõ Interface/DTO khớp với schema API.

On-Premise Security: Tuyệt đối không gọi API Cloud (OpenAI, Google, Anthropic) cho audio/transcript; mọi model chạy local.