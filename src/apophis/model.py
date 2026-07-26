"""Model loading with architecture auto-detection."""

from __future__ import annotations

import torch
from transformers import AutoConfig, AutoModelForCausalLM

from .config import TrainConfig

# model_type → human-readable name
SUPPORTED_ARCHITECTURES = {
    "mamba": "Mamba (state-spaces)",
    "mamba2": "Mamba-2",
    "falcon_mamba": "Falcon Mamba",
    "bamba": "Bamba (IBM)",
}

DTYPE_MAP = {
    "float32": torch.float32,
    "fp32": torch.float32,
    "float16": torch.float16,
    "fp16": torch.float16,
    "bfloat16": torch.bfloat16,
    "bf16": torch.bfloat16,
}


def detect_architecture(model_name: str) -> str:
    """Auto-detect model architecture from HF config."""
    config = AutoConfig.from_pretrained(model_name, trust_remote_code=True)
    model_type = getattr(config, "model_type", None)
    if model_type not in SUPPORTED_ARCHITECTURES:
        raise ValueError(
            f"Unsupported model_type '{model_type}' from {model_name}. "
            f"Supported: {list(SUPPORTED_ARCHITECTURES.keys())}"
        )
    return model_type


def load_model(cfg: TrainConfig) -> tuple[AutoModelForCausalLM, str]:
    """Load model and return (model, model_type).

    Handles dtype casting, gradient checkpointing, and disabling the cache.
    """
    model_name = cfg.model.name_or_path
    model_type = detect_architecture(model_name)
    dtype = DTYPE_MAP.get(cfg.model.dtype, torch.bfloat16)

    print(f"Loading {SUPPORTED_ARCHITECTURES[model_type]} model: {model_name}")
    print(f"  Architecture: {model_type}, dtype: {dtype}")

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=dtype,
        trust_remote_code=True,
    )

    # Disable KV cache for training
    if hasattr(model.config, "use_cache"):
        model.config.use_cache = False

    # Gradient checkpointing
    if cfg.precision.gradient_checkpointing:
        if hasattr(model, "gradient_checkpointing_enable"):
            model.gradient_checkpointing_enable()
            print("  Gradient checkpointing: enabled")

    return model, model_type


def upcast_trainable_parameters(model: torch.nn.Module) -> None:
    """Keep optimizer-owned parameters in fp32 without duplicating frozen weights."""
    converted = 0
    for param in model.parameters():
        if param.requires_grad and param.dtype != torch.float32:
            param.data = param.data.float()
            converted += param.numel()
    if converted:
        print(f"  Upcast {converted:,} trainable parameters to fp32")
