"""Text generation from a base, LoRA-adapted, or merged model."""

from __future__ import annotations

import argparse
import sys

import torch

from .model import DTYPE_MAP, load_for_inference, resolve_device as _resolve_device
from .utils import set_seed


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate text with Apophis models")
    parser.add_argument("--model", required=True, help="Base or merged model path/name")
    parser.add_argument("--adapter", help="Optional LoRA adapter path")
    prompt = parser.add_mutually_exclusive_group(required=True)
    prompt.add_argument("--prompt", help="Prompt text")
    prompt.add_argument("--prompt-file", help="UTF-8 text file containing the prompt")
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--repetition-penalty", type=float, default=1.0)
    parser.add_argument("--device-map", help="Transformers device map, e.g. auto, cpu or cuda")
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--dtype", choices=sorted(DTYPE_MAP), default="bfloat16")
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or cuda:N")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--greedy", action="store_true", help="Disable sampling for deterministic decoding"
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.max_new_tokens < 1:
        raise ValueError("--max-new-tokens must be >= 1")
    if not args.greedy and args.temperature <= 0:
        raise ValueError("--temperature must be positive when sampling")

    if args.prompt_file:
        with open(args.prompt_file, encoding="utf-8") as file:
            prompt = file.read()
    else:
        prompt = args.prompt

    if not prompt.strip():
        raise ValueError("Prompt must not be empty")
    set_seed(args.seed)
    device = _resolve_device(args.device_map or args.device)
    dtype = DTYPE_MAP[args.dtype]
    if device.type == "cpu" and dtype == torch.float16:
        dtype = torch.float32

    model, tokenizer = load_for_inference(
        args.model, args.adapter, dtype, args.device_map, args.trust_remote_code
    )
    if args.device_map:
        device = model.get_input_embeddings().weight.device
    else:
        model.to(device)
    model.eval()
    encoded = tokenizer(prompt, return_tensors="pt", return_token_type_ids=False)
    if not encoded["input_ids"].numel():
        raise ValueError("Prompt produced no tokens")
    encoded = {key: value.to(device) for key, value in encoded.items()}
    pad_token_id = tokenizer.pad_token_id
    if pad_token_id is None:
        pad_token_id = tokenizer.eos_token_id
    generation = {
        "max_new_tokens": args.max_new_tokens,
        "do_sample": not args.greedy,
        "repetition_penalty": args.repetition_penalty,
        "pad_token_id": pad_token_id,
    }
    if not args.greedy:
        generation.update(
            temperature=args.temperature,
            top_p=args.top_p,
            top_k=args.top_k,
        )

    with torch.inference_mode():
        output = model.generate(**encoded, **generation)
    text = tokenizer.decode(output[0], skip_special_tokens=True)
    try:
        print(text)
    except UnicodeEncodeError:
        encoding = sys.stdout.encoding or "ascii"
        print(text.encode(encoding, errors="backslashreplace").decode(encoding))


if __name__ == "__main__":
    main()
