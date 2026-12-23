"""Fine-tune PhoWhisper locally with PEFT (LoRA) on a Quang Ngai accent manifest JSON."""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

from datasets import Audio, Dataset
from peft import LoraConfig, get_peft_model
import torch
from transformers import (
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    WhisperForConditionalGeneration,
    WhisperProcessor,
)


@dataclass
class DataCollatorSpeechSeq2SeqWithPadding:
    """Pad input_features and labels for Whisper Seq2Seq training."""

    processor: WhisperProcessor
    decoder_start_token_id: int

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        input_features = [
            {"input_features": feature["input_features"]} for feature in features
        ]
        batch = self.processor.feature_extractor.pad(
            input_features, return_tensors="pt"
        )

        label_features = [{"input_ids": feature["labels"]} for feature in features]
        labels_batch = self.processor.tokenizer.pad(
            label_features, return_tensors="pt"
        )

        labels = labels_batch["input_ids"].masked_fill(
            labels_batch.attention_mask.ne(1), -100
        )
        if (labels[:, 0] == self.decoder_start_token_id).all().cpu().item():
            labels = labels[:, 1:]

        batch["labels"] = labels
        return batch


def load_manifest_dataset(manifest_path: Path) -> Dataset:
    """Load manifest JSON with fields: audio_filepath, text."""
    records = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(records, list) or not records:
        raise ValueError(f"Manifest JSON is empty or invalid: {manifest_path}")

    dataset = Dataset.from_list(
        [
            {
                "audio": str(Path(item["audio_filepath"])),
                "text": str(item["text"]).strip(),
            }
            for item in records
        ]
    )
    return dataset.cast_column("audio", Audio(sampling_rate=16000))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="LoRA fine-tuning for PhoWhisper on Quang Ngai accent dataset."
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        required=True,
        help="Path to manifest JSON ([{audio_filepath, text}]).",
    )
    parser.add_argument(
        "--model-name",
        type=str,
        default="vinai/PhoWhisper-medium",
        help="Base PhoWhisper HuggingFace model ID or local path.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/phowhisper-quangngai-lora"),
        help="Directory to save LoRA adapter and processor.",
    )
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    processor = WhisperProcessor.from_pretrained(
        args.model_name, language="Vietnamese", task="transcribe"
    )
    base_model = WhisperForConditionalGeneration.from_pretrained(args.model_name)
    base_model.config.forced_decoder_ids = None
    base_model.config.suppress_tokens = []

    lora_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=["q_proj", "v_proj", "k_proj", "out_proj"],
        bias="none",
    )
    model = get_peft_model(base_model, lora_config)
    model.print_trainable_parameters()

    raw_dataset = load_manifest_dataset(args.manifest)

    def prepare_example(batch: dict[str, Any]) -> dict[str, Any]:
        audio = batch["audio"]
        batch["input_features"] = processor.feature_extractor(
            audio["array"], sampling_rate=audio["sampling_rate"]
        ).input_features[0]
        batch["labels"] = processor.tokenizer(batch["text"]).input_ids
        return batch

    prepared_dataset = raw_dataset.map(
        prepare_example,
        remove_columns=raw_dataset.column_names,
    )

    data_collator = DataCollatorSpeechSeq2SeqWithPadding(
        processor=processor,
        decoder_start_token_id=base_model.config.decoder_start_token_id,
    )

    use_fp16 = torch.cuda.is_available()
    training_args = Seq2SeqTrainingArguments(
        output_dir=str(args.output_dir),
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=1,
        learning_rate=args.learning_rate,
        num_train_epochs=args.epochs,
        fp16=use_fp16,
        logging_steps=10,
        save_strategy="epoch",
        remove_unused_columns=False,
        label_names=["labels"],
        report_to=[],
    )

    trainer = Seq2SeqTrainer(
        args=training_args,
        model=model,
        train_dataset=prepared_dataset,
        data_collator=data_collator,
        tokenizer=processor.feature_extractor,
    )

    trainer.train()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(args.output_dir))
    processor.save_pretrained(str(args.output_dir))
    print(f"Saved LoRA adapter and processor to: {args.output_dir}")


if __name__ == "__main__":
    main()
