"""PEFT LoRA setup with per-architecture target module resolution."""

from __future__ import annotations

import torch.nn as nn
from peft import LoraConfig as PeftLoraConfig
from peft import PeftModel, get_peft_model

from .config import TrainConfig

# Default LoRA target modules per architecture
# Note: PEFT blocks out_proj and conv1d for Mamba model types
ARCH_TARGET_MODULES: dict[str, list[str]] = {
    "mamba": ["in_proj", "x_proj", "dt_proj", "embeddings"],
    "mamba2": ["in_proj", "embeddings"],
    "falcon_mamba": ["in_proj", "x_proj", "dt_proj", "embeddings"],
    "bamba": ["in_proj", "q_proj", "k_proj", "v_proj", "o_proj"],
}


def get_target_modules(cfg: TrainConfig, model_type: str) -> list[str]:
    """Resolve LoRA target modules — use config override or arch defaults."""
    if cfg.lora.target_modules:
        return cfg.lora.target_modules
    if model_type not in ARCH_TARGET_MODULES:
        raise ValueError(
            f"No default LoRA targets for model_type '{model_type}'. "
            f"Set lora.target_modules explicitly in config."
        )
    return ARCH_TARGET_MODULES[model_type]


def apply_lora(model: nn.Module, cfg: TrainConfig, model_type: str) -> nn.Module:
    """Wrap model with PEFT LoRA adapter."""
    target_modules = get_target_modules(cfg, model_type)

    peft_config = PeftLoraConfig(
        r=cfg.lora.rank,
        lora_alpha=cfg.lora.alpha,
        lora_dropout=cfg.lora.dropout,
        target_modules=target_modules,
        bias="none",
        task_type="CAUSAL_LM",
    )

    model = get_peft_model(model, peft_config)

    print(f"LoRA applied: rank={cfg.lora.rank}, alpha={cfg.lora.alpha}, "
          f"dropout={cfg.lora.dropout}")
    print(f"  Target modules: {target_modules}")
    model.print_trainable_parameters()

    return model


def load_lora_for_training(model: nn.Module, adapter_path: str) -> PeftModel:
    """Load an existing adapter as trainable for checkpoint resume."""
    print(f"Loading trainable LoRA adapter: {adapter_path}")
    loaded = PeftModel.from_pretrained(model, adapter_path, is_trainable=True)
    loaded.print_trainable_parameters()
    return loaded
