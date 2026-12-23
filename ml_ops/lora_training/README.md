# Fine-tune PhoWhisper (LoRA) & Convert sang CTranslate2

## 1. Định dạng Manifest JSON
Tạo file `manifest.json` gồm danh sách các mẫu audio 16kHz và transcript chuẩn:
```json
[
  {
    "audio_filepath": "data/quang_ngai/sample_001.wav",
    "text": "Hôm nay tổ vận hành kiểm tra phân xưởng RFCC và CDU."
  }
]
```

## 2. Chạy LoRA Fine-tuning
```powershell
python ml_ops/lora_training/train_phowhisper_lora.py `
  --manifest data/quang_ngai/manifest.json `
  --model-name vinai/PhoWhisper-medium `
  --output-dir outputs/phowhisper-quangngai-lora `
  --epochs 5
```

## 3. Merge LoRA & Convert sang CTranslate2
```powershell
python ml_ops/lora_training/convert_to_ct2.py `
  --base-model vinai/PhoWhisper-medium `
  --lora-dir outputs/phowhisper-quangngai-lora `
  --ct2-output-dir outputs/phowhisper-quangngai-ct2 `
  --quantization int8_float16
```

Sau khi convert xong, trỏ `ASR_MODEL_PATH` trong `apps/api/.env` tới thư mục `outputs/phowhisper-quangngai-ct2` để `FasterWhisperTranscriber` chạy hoàn toàn local.
