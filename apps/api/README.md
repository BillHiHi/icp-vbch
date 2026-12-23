# ICP Meeting Minutes API (FastAPI)

## 1. Yêu cầu hệ thống
- Python 3.10+ (Đã có sẵn tại `C:\Users\Admin\AppData\Local\Programs\Python\Python312\python.exe`)
- `ffmpeg` đã được cài đặt và thêm vào biến môi trường `PATH`.

## 2. Cài đặt thư viện
Từ thư mục gốc dự án hoặc thư mục `apps/api`:
```powershell
cd apps/api
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## 3. Khởi chạy API Server
```powershell
# Chạy tại cổng 8000
uvicorn app.main:app --reload --port 8000
```
Swagger UI docs khả dụng tại: `http://localhost:8000/docs`
lệnh chạy backend(Thay đường dẫn của máy)
cd d:\icp-vbch\apps\api
.\.venv\Scripts\Activate.ps1
uvicorn app.main:app --reload --port 8000

## 4. Endpoints
- `POST /meetings/upload`: Nhận file `.wav`, `.mp3`, `.m4a`, convert sang WAV 16kHz mono và trả về mock JSON DTO.
- `GET /meetings/{meeting_id}/audio`: Phục vụ file audio để trình phát trên giao diện Next.js nghe và tua (seek).
- `GET /health`: Kiểm tra trạng thái hoạt động của server.
