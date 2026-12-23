# Hệ Thống Tạo Biên Bản Cuộc Họp Tự Động (ICP-VBCH)

Ứng dụng On-Premise chuyển âm thanh cuộc họp thành văn bản đồng bộ (tách người nói, tô vàng từ có `confidence < 0.75`) và trích xuất biên bản họp (`main_points`, `decisions`, `action_items`).

---

## 1. Chạy Backend (FastAPI - `apps/api`)

Mở PowerShell tại `d:\icp-vbch\apps\api`:

```powershell
cd d:\icp-vbch\apps\api

# 1. Tạo và kích hoạt môi trường ảo (chỉ cần tạo lần đầu)
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Cài đặt thư viện cần thiết
pip install -r requirements.txt

# 3. Tạo file cấu hình .env từ mẫu (chỉ cần làm lần đầu)
Copy-Item .env.example .env

# 4. Khởi chạy FastAPI server (Port 8000)
uvicorn app.main:app --reload --port 8000
```

- Swagger UI API Docs: http://localhost:8000/docs
- Health Check: http://localhost:8000/health

*(Tùy chọn — nếu chạy tác vụ nền RAG/embedding qua Celery + Redis)*:
```powershell
cd d:\icp-vbch\apps\api
.\.venv\Scripts\Activate.ps1
celery -A app.worker.celery_app:celery_app worker --loglevel=info
```

---

## 2. Chạy Frontend (Next.js)

Mở một cửa sổ PowerShell khác tại thư mục gốc `d:\icp-vbch`:

```powershell
cd d:\icp-vbch

# 1. Cài đặt dependencies (chỉ cần làm lần đầu)
npm install

# 2. Khởi chạy Next.js dev server (Port 3000)
npm run dev
```

Mở trình duyệt truy cập: http://localhost:3000

### Kiểm tra code Frontend
```powershell
npx tsc --noEmit
npm run lint
```

---

## 3. Chạy Hạ Tầng On-Premise với Docker Compose (`infra/`)

Mở PowerShell tại `d:\icp-vbch\infra`:

### Chỉ bật PostgreSQL (`pgvector`), Redis và Ollama (kết hợp chạy API/Web local)
```powershell
cd d:\icp-vbch\infra
docker compose up -d postgres redis ollama
```

### Bật toàn bộ hệ thống (API, Worker, Postgres, Redis, Ollama, Web, Nginx)
- **Chế độ mặc định (CPU):**
  ```powershell
  cd d:\icp-vbch\infra
  docker compose up -d --build
  ```
- **Chế độ có GPU NVIDIA (On-Premise Server):**
  ```powershell
  cd d:\icp-vbch\infra
  docker compose -f docker-compose.yml -f docker-compose.gpu.yml up -d --build
  ```

### Tải model cục bộ cho Ollama (chỉ cần làm lần đầu)
```powershell
docker exec -it icp-ollama ollama pull qwen2.5:7b-instruct
docker exec -it icp-ollama ollama pull nomic-embed-text
```

Khi chạy qua Nginx reverse proxy, truy cập ứng dụng tại: http://localhost
