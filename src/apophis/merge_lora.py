"""Merge a LoRA adapter into its base causal language model."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from peft import PeftConfig, PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from .model import DTYPE_MAP


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Merge a LoRA adapter")
    parser.add_argument(
        "--base-model", "--base_model",
        dest="base_model",
        help="Base model path/name; inferred from adapter_config.json when omitted",
    )
    parser.add_argument(
        "--adapter", "--adapter-path", "--adapter_path",
        dest="adapter",
        required=True,
        help="LoRA adapter path",
    )
    parser.add_argument(
        "--output", "--output-path", "--output_path",
        dest="output",
        required=True,
        help="Output directory",
    )
    parser.add_argument("--dtype", choices=sorted(DTYPE_MAP), default="bfloat16")
    parser.add_argument(
        "--max-shard-size", default="5GB", help="Maximum safetensors shard size"
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    adapter_config = PeftConfig.from_pretrained(args.adapter)
    base_name = args.base_model or adapter_config.base_model_name_or_path
    if not base_name:
        raise ValueError("--base-model is required because the adapter has no base model")

    print(f"Loading base model: {base_name}")
    base_model = AutoModelForCausalLM.from_pretrained(
        base_name,
        torch_dtype=DTYPE_MAP[args.dtype],
        trust_remote_code=True,
    )
    print(f"Loading adapter: {args.adapter}")
    model = PeftModel.from_pretrained(base_model, args.adapter)
    print("Merging adapter...")
    model = model.merge_and_unload()

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(
        output_dir,
        safe_serialization=True,
        max_shard_size=args.max_shard_size,
    )
    tokenizer = AutoTokenizer.from_pretrained(base_name, trust_remote_code=True)
    tokenizer.save_pretrained(output_dir)
    print(f"Merged model saved to: {output_dir}")


if __name__ == "__main__":
    main()
