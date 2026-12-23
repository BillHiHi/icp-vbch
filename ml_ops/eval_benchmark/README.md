# Benchmark Đánh Giá ASR & LLM Post-Processing

## 1. Cấu trúc file CSV đầu vào
| Cột | Bắt buộc | Mô tả |
|---|---|---|
| `group` | Có | `north`, `south`, `quang_ngai_clean`, hoặc `quang_ngai_noisy` |
| `ground_truth` | Có | Văn bản chuẩn để đối chiếu WER & từ khóa kỹ thuật |
| `audio_path` | Có | Đường dẫn file `.wav` 16kHz |
| `rttm_path` | Không | Đường dẫn file `.rttm` chuẩn nếu cần đo DER |

## 2. Chạy đánh giá
```powershell
python ml_ops/eval_benchmark/evaluate.py `
  --csv ml_ops/eval_benchmark/sample_dataset.csv `
  --output-dir ml_ops/eval_benchmark/reports `
  --use-preprocessor
```

Báo cáo sẽ được xuất ra tại:
- `ml_ops/eval_benchmark/reports/report.json`
- `ml_ops/eval_benchmark/reports/report.md`
