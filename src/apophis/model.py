"""Model loading with architecture auto-detection."""

from __future__ import annotations

import inspect
import sys
from importlib.metadata import version

import torch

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


def dtype_kwargs(loader, dtype: torch.dtype) -> dict:
    """AutoModel exposes **kwargs even on releases that only support torch_dtype."""
    params = inspect.signature(loader).parameters
    modern = "dtype" in params or (
        "torch_dtype" not in params and
        tuple(map(int, version("transformers").split(".")[:2])) >= (4, 56)
    )
    return {"dtype" if modern else "torch_dtype": dtype}


def configure_fast_path(model: torch.nn.Module, disable: bool) -> bool:
    """Check both global kernel flags and mixers that decide inside forward."""
    available = False
    for layer in model.modules():
        module = sys.modules.get(type(layer).__module__)
        for owner in (layer, module):
            if hasattr(owner, "is_fast_path_available"):
                available |= bool(owner.is_fast_path_available)
                if disable:
                    owner.is_fast_path_available = False
        if hasattr(layer, "slow_forward") and hasattr(layer, "cuda_kernels_forward"):
            kernels = ("selective_state_update", "selective_scan_fn", "causal_conv1d_fn",
                       "causal_conv1d_update", "mamba_inner_fn")
            available |= all(getattr(module, name, None) is not None for name in kernels)
            if disable:
                layer.forward = layer.slow_forward
    return available and not disable


def detect_architecture(model_name: str, trust_remote_code: bool = False) -> str:
    """Auto-detect model architecture from HF config."""
    from transformers import AutoConfig

    config = AutoConfig.from_pretrained(model_name, trust_remote_code=trust_remote_code)
    model_type = getattr(config, "model_type", None)
    if model_type not in SUPPORTED_ARCHITECTURES:
        raise ValueError(
            f"Unsupported model_type '{model_type}' from {model_name}. "
            f"Supported: {list(SUPPORTED_ARCHITECTURES.keys())}"
        )
    return model_type


def load_model(cfg: TrainConfig) -> tuple[torch.nn.Module, str]:
    """Load model and return (model, model_type).

    Handles dtype casting, gradient checkpointing, and disabling the cache.
    """
    from transformers import AutoModelForCausalLM

    trust_remote_code = cfg.model.trust_remote_code
    model_name = cfg.model.name_or_path
    model_type = detect_architecture(model_name, trust_remote_code)
    dtype = DTYPE_MAP[cfg.model.dtype]

    print(f"Loading {SUPPORTED_ARCHITECTURES[model_type]} model: {model_name}")
    print(f"  Architecture: {model_type}, dtype: {dtype}")

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        **dtype_kwargs(AutoModelForCausalLM.from_pretrained, dtype),
        trust_remote_code=trust_remote_code,
    )

    if cfg.precision.disable_fast_path:
        configure_fast_path(model, True)

    # Disable KV cache for training
    if hasattr(model.config, "use_cache"):
        model.config.use_cache = False

    # Gradient checkpointing
    if cfg.precision.gradient_checkpointing:
        if hasattr(model, "gradient_checkpointing_enable"):
            try:
                model.gradient_checkpointing_enable(
                    gradient_checkpointing_kwargs={"use_reentrant": False}
                )
            except TypeError as exc:
                if "gradient_checkpointing_kwargs" not in str(exc):
                    raise
                model.gradient_checkpointing_enable()
            if hasattr(model, "enable_input_require_grads"):
                model.enable_input_require_grads()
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


def load_for_inference(base_name, adapter, dtype, device_map=None, trust_remote_code=False):
    """Load tokenizer and align vocabulary before PEFT restores adapter weights."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from .tokenizer_utils import resize_embeddings, tokenizer_source

    tokenizer = AutoTokenizer.from_pretrained(
        tokenizer_source(base_name, adapter), trust_remote_code=trust_remote_code
    )
    model = AutoModelForCausalLM.from_pretrained(
        base_name, device_map=device_map, low_cpu_mem_usage=True,
        trust_remote_code=trust_remote_code,
        **dtype_kwargs(AutoModelForCausalLM.from_pretrained, dtype),
    )
    if adapter:
        from peft import PeftModel

        resize_embeddings(model, tokenizer)
        model = PeftModel.from_pretrained(model, adapter)
    return model, tokenizer


def resolve_device(value: str) -> torch.device:
    if value in ("auto", "balanced", "balanced_low_0", "sequential"):
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(value)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    return device
