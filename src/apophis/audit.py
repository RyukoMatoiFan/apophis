"""LoRA health and behavioral auditing for Mamba-family adapters."""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path
from typing import Any

import torch

from .evaluation import perplexity_from_loss
from .model import DTYPE_MAP, load_for_inference, resolve_device

_PAIR_MARKERS = (
    (".lora_A.weight", ".lora_B.weight", "linear"),
    (".lora_embedding_A", ".lora_embedding_B", "embedding"),
)
_LAYER_PATTERN = re.compile(r"(?:^|\.)layers?\.(\d+)(?:\.|$)")


def _load_adapter_state(adapter_dir: Path) -> dict[str, torch.Tensor]:
    safe_path = adapter_dir / "adapter_model.safetensors"
    if safe_path.exists():
        from safetensors.torch import load_file

        return load_file(str(safe_path), device="cpu")
    bin_path = adapter_dir / "adapter_model.bin"
    if bin_path.exists():
        return torch.load(str(bin_path), map_location="cpu", weights_only=True)
    raise FileNotFoundError(
        f"No adapter_model.safetensors or adapter_model.bin found in {adapter_dir}"
    )


def _load_adapter_config(adapter_dir: Path) -> dict[str, Any]:
    config_path = adapter_dir / "adapter_config.json"
    if not config_path.exists():
        raise FileNotFoundError(f"Adapter config not found: {config_path}")
    with open(config_path, encoding="utf-8") as file:
        return json.load(file)


def _classify_module(name: str) -> str:
    lowered = name.lower()
    if "embedding" in lowered or "embed_tokens" in lowered:
        return "embedding"
    if ".mixer." in lowered or ".ssm." in lowered or ".mamba." in lowered:
        return "ssm"
    if ".attention." in lowered or ".self_attn." in lowered:
        return "attention"
    return "other"


def _delta_frobenius_norm(a: torch.Tensor, b: torch.Tensor, scale: float) -> float:
    """Compute ||scale * B @ A||_F without materializing the dense update."""
    a = a.float()
    b = b.float()
    if a.ndim != 2 or b.ndim != 2 or a.shape[0] != b.shape[1]:
        raise ValueError(f"Incompatible LoRA shapes: A={tuple(a.shape)}, B={tuple(b.shape)}")
    gram_a = a @ a.transpose(0, 1)
    gram_b = b.transpose(0, 1) @ b
    norm_squared = torch.sum(gram_a * gram_b).clamp_min(0)
    return abs(scale) * math.sqrt(norm_squared.item())


def _adapter_scale(config: dict[str, Any]) -> float:
    rank = int(config.get("r", 0))
    alpha = float(config.get("lora_alpha", rank))
    if rank <= 0:
        raise ValueError("adapter_config.json must contain a positive LoRA rank")
    denominator = math.sqrt(rank) if config.get("use_rslora", False) else rank
    return alpha / denominator


def _rank(matrix: torch.Tensor) -> int:
    matrix = matrix.float()
    if matrix.shape[0] < matrix.shape[1]:
        matrix = matrix.T
    values = torch.linalg.svdvals(matrix)
    if not values.numel():
        return 0
    tolerance = values[0] * max(matrix.shape) * torch.finfo(values.dtype).eps
    return int((values > tolerance).sum().item())


def audit_adapter(adapter_path: str | Path) -> dict[str, Any]:
    """Inspect adapter coverage and low-rank update health."""
    adapter_dir = Path(adapter_path)
    config = _load_adapter_config(adapter_dir)
    state = _load_adapter_state(adapter_dir)
    scale = _adapter_scale(config)
    modules: list[dict[str, Any]] = []
    paired_keys: set[str] = set()

    non_finite = sorted(key for key, value in state.items()
                        if "lora_" in key and not torch.isfinite(value).all())
    for key, a in sorted(state.items()):
        for a_marker, b_marker, pair_type in _PAIR_MARKERS:
            if not key.endswith(a_marker):
                continue
            prefix = key[: -len(a_marker)]
            b_key = prefix + b_marker
            if b_key not in state:
                continue
            b = state[b_key]
            paired_keys.update((key, b_key))
            layer_match = _LAYER_PATTERN.search(prefix)
            finite = key not in non_finite and b_key not in non_finite
            modules.append(
                {
                    "name": prefix,
                    "type": pair_type,
                    "group": _classify_module(prefix),
                    "layer": int(layer_match.group(1)) if layer_match else None,
                    "rank": int(a.shape[0]),
                    "effective_rank_upper_bound": min(_rank(a), _rank(b)) if finite else None,
                    "a_shape": list(a.shape),
                    "b_shape": list(b.shape),
                    "a_l2": float(torch.linalg.vector_norm(a.float()).item()) if finite else None,
                    "b_l2": float(torch.linalg.vector_norm(b.float()).item()) if finite else None,
                    "b_nonzero_fraction": (
                        float(torch.count_nonzero(b).item() / b.numel()) if b.numel() else 0.0
                    ),
                    "delta_frobenius": _delta_frobenius_norm(a, b, scale) if finite else None,
                }
            )

    targets = config.get("target_modules") or []
    # PEFT string selectors are regular expressions or the all-linear shorthand.
    if isinstance(targets, str):
        missing_targets = [] if modules else [targets]
    else:
        missing_targets = sorted(
            target for target in targets
            if not any(("." + m["name"]).endswith("." + target) for m in modules)
        )
    dead_modules = [
        module["name"]
        for module in modules
        if module["delta_frobenius"] == 0.0
    ]
    unpaired_adapter_tensors = sorted(
        key for key in state if key not in paired_keys
        and any(key.endswith((a, b)) for a, b, _ in _PAIR_MARKERS)
    )
    groups: dict[str, int] = {}
    layers: set[int] = set()
    for module in modules:
        groups[module["group"]] = groups.get(module["group"], 0) + 1
        if module["layer"] is not None:
            layers.add(module["layer"])

    warnings = []
    if non_finite:
        warnings.append(f"non_finite_weights: {non_finite}")
    if missing_targets:
        warnings.append(f"Configured targets without saved pairs: {missing_targets}")
    if dead_modules:
        warnings.append(f"Zero effective updates: {len(dead_modules)}")
    if unpaired_adapter_tensors:
        warnings.append(f"Unpaired LoRA tensors: {len(unpaired_adapter_tensors)}")
    if not modules:
        warnings.append("No LoRA matrix pairs found")

    total_delta = math.sqrt(
        sum(module["delta_frobenius"] ** 2 for module in modules
            if module["delta_frobenius"] is not None)
    )
    return {
        "adapter": str(adapter_dir),
        "base_model": config.get("base_model_name_or_path"),
        "peft_type": config.get("peft_type"),
        "rank": config.get("r"),
        "alpha": config.get("lora_alpha"),
        "scale": scale,
        "summary": {
            "status": "healthy" if modules and not warnings else "warning",
            "matrix_pairs": len(modules),
            "covered_layers": len(layers),
            "groups": groups,
            "total_delta_frobenius": total_delta,
            "dead_updates": len(dead_modules),
            "non_finite_weights": non_finite,
            "missing_targets": missing_targets,
            "unpaired_tensors": len(unpaired_adapter_tensors),
        },
        "warnings": warnings,
        "modules": modules,
    }


def compare_base_and_adapter(
    adapter_path: str | Path,
    texts: list[str],
    *,
    base_model: str | None = None,
    dtype: str = "bfloat16",
    device: str = "auto",
    max_length: int = 512,
    device_map: str | None = None,
    trust_remote_code: bool = False,
) -> dict[str, Any]:
    """Compare base and adapted next-token loss on the same texts."""
    if not texts:
        raise ValueError("At least one non-empty evaluation text is required")
    adapter_dir = Path(adapter_path)
    config = _load_adapter_config(adapter_dir)
    base_name = base_model or config.get("base_model_name_or_path")
    if not base_name:
        raise ValueError("Base model is not recorded; pass --base-model")

    resolved_device = resolve_device(device_map or device)
    resolved_dtype = DTYPE_MAP[dtype]
    if resolved_device.type == "cpu" and resolved_dtype == torch.float16:
        resolved_dtype = torch.float32

    model, tokenizer = load_for_inference(
        base_name, str(adapter_dir), resolved_dtype, device_map, trust_remote_code
    )
    if device_map:
        resolved_device = model.get_input_embeddings().weight.device
    else:
        model.to(resolved_device)
    model.eval()

    samples = []
    for text in texts:
        encoded = tokenizer(
            text,
            return_tensors="pt",
            return_token_type_ids=False,
            truncation=True,
            max_length=max_length,
        )
        encoded = {key: value.to(resolved_device) for key, value in encoded.items()}
        labels = encoded["input_ids"]
        if labels.numel() < 2:
            raise ValueError(
                "Each evaluation text must produce at least two tokens"
            )
        with torch.inference_mode():
            with model.disable_adapter():
                base_loss = float(model(**encoded, labels=labels, use_cache=False).loss.item())
            adapter_loss = float(model(**encoded, labels=labels, use_cache=False).loss.item())
        samples.append(
            {
                "characters": len(text),
                "tokens": int(labels.numel()),
                "base_loss": base_loss,
                "adapter_loss": adapter_loss,
                "loss_delta": adapter_loss - base_loss,
            }
        )

    # Causal LM loss shifts labels by one token per independent sequence.
    total = sum(sample["tokens"] - 1 for sample in samples)

    def weighted_mean(key):
        return sum(sample[key] * (sample["tokens"] - 1) for sample in samples) / total

    mean_base = weighted_mean("base_loss")
    mean_adapter = weighted_mean("adapter_loss")
    return {
        "samples": len(samples),
        "mean_base_loss": mean_base,
        "mean_adapter_loss": mean_adapter,
        "mean_loss_delta": mean_adapter - mean_base,
        "adapter_win_rate": sum(
            sample["adapter_loss"] < sample["base_loss"] for sample in samples
        ) / len(samples),
        "base_perplexity": perplexity_from_loss(mean_base),
        "adapter_perplexity": perplexity_from_loss(mean_adapter),
        "details": samples,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Audit a Mamba-family LoRA adapter")
    parser.add_argument("--adapter", required=True, help="LoRA adapter directory")
    parser.add_argument("--output", help="Optional JSON report path")
    parser.add_argument(
        "--eval-text-file",
        help="Optional UTF-8 file with one evaluation text per non-empty line",
    )
    parser.add_argument("--base-model", help="Override the adapter's recorded base model")
    parser.add_argument("--device-map", help="Transformers device map, e.g. auto, cpu or cuda")
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--dtype", choices=sorted(DTYPE_MAP), default="bfloat16")
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or cuda:N")
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument(
        "--fail-on-warning",
        action="store_true",
        help="Return a non-zero exit status when audit warnings are present",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.max_length < 2:
        raise ValueError("--max-length must be >= 2")
    report = audit_adapter(args.adapter)
    if args.eval_text_file:
        with open(args.eval_text_file, encoding="utf-8") as file:
            texts = [line.strip() for line in file if line.strip()]
        report["behavior"] = compare_base_and_adapter(
            args.adapter,
            texts,
            base_model=args.base_model,
            dtype=args.dtype,
            device=args.device,
            max_length=args.max_length,
            device_map=args.device_map,
            trust_remote_code=args.trust_remote_code,
        )

    summary = report["summary"]
    print(
        f"Adapter status: {summary['status']}; "
        f"pairs={summary['matrix_pairs']}, layers={summary['covered_layers']}, "
        f"dead={summary['dead_updates']}, "
        f"||delta||={summary['total_delta_frobenius']:.6g}"
    )
    if "behavior" in report:
        behavior = report["behavior"]
        print(
            f"Behavior: base_loss={behavior['mean_base_loss']:.6f}, "
            f"adapter_loss={behavior['mean_adapter_loss']:.6f}, "
            f"delta={behavior['mean_loss_delta']:+.6f}, "
            f"win_rate={behavior['adapter_win_rate']:.1%}"
        )
    for warning in report["warnings"]:
        print(f"Warning: {warning}")

    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as file:
            json.dump(report, file, indent=2, ensure_ascii=False)
        print(f"Report saved to: {output_path}")

    if args.fail_on_warning and report["warnings"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
