"""Merge a PhoWhisper LoRA adapter into the base model and convert to CTranslate2."""

import argparse
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Literal

from peft import PeftModel
from transformers import WhisperForConditionalGeneration, WhisperProcessor

QuantizationType = Literal["float16", "int8_float16"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Merge LoRA adapter and convert PhoWhisper to CTranslate2 format."
    )
    parser.add_argument(
        "--base-model",
        type=str,
        default="vinai/PhoWhisper-medium",
        help="Base PhoWhisper HuggingFace model ID or local path.",
    )
    parser.add_argument(
        "--lora-dir",
        type=Path,
        required=True,
        help="Directory containing trained PEFT LoRA adapter.",
    )
    parser.add_argument(
        "--merged-dir",
        type=Path,
        default=Path("outputs/phowhisper-quangngai-merged"),
        help="Temporary/intermediate directory for merged HuggingFace model.",
    )
    parser.add_argument(
        "--ct2-output-dir",
        type=Path,
        default=Path("outputs/phowhisper-quangngai-ct2"),
        help="Target CTranslate2 output directory for faster-whisper.",
    )
    parser.add_argument(
        "--quantization",
        type=str,
        choices=["float16", "int8_float16"],
        default="int8_float16",
        help="CTranslate2 quantization type.",
    )
    return parser.parse_args()


def merge_lora_weights(
    base_model_name: str,
    lora_dir: Path,
    merged_dir: Path,
) -> None:
    """Merge PEFT LoRA weights into base Whisper model and save HF checkpoint."""
    base_model = WhisperForConditionalGeneration.from_pretrained(base_model_name)
    peft_model = PeftModel.from_pretrained(base_model, str(lora_dir))
    merged_model = peft_model.merge_and_unload()

    merged_dir.mkdir(parents=True, exist_ok=True)
    merged_model.save_pretrained(str(merged_dir))

    processor = WhisperProcessor.from_pretrained(str(lora_dir))
    processor.save_pretrained(str(merged_dir))


def convert_to_ctranslate2(
    merged_dir: Path,
    ct2_output_dir: Path,
    quantization: QuantizationType,
) -> None:
    """Invoke ct2-transformers-converter to produce a faster-whisper compatible model."""
    converter = shutil.which("ct2-transformers-converter")
    if converter is None:
        raise RuntimeError(
            "ct2-transformers-converter not found in PATH. Install 'ctranslate2'."
        )

    if ct2_output_dir.exists():
        shutil.rmtree(ct2_output_dir)

    command = [
        converter,
        "--model",
        str(merged_dir),
        "--output_dir",
        str(ct2_output_dir),
        "--quantization",
        quantization,
        "--copy_files",
        "tokenizer.json",
        "preprocessor_config.json",
        "vocab.json",
        "merges.txt",
        "normalizer.json",
    ]
    result = subprocess.run(command, check=False)
    if result.returncode != 0:
        sys.exit(result.returncode)


def main() -> None:
    args = parse_args()
    merge_lora_weights(args.base_model, args.lora_dir, args.merged_dir)
    convert_to_ctranslate2(args.merged_dir, args.ct2_output_dir, args.quantization)
    print(f"CTranslate2 model ready for faster-whisper at: {args.ct2_output_dir}")


if __name__ == "__main__":
    main()
