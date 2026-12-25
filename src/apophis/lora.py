"""PEFT LoRA setup with per-architecture target module resolution."""

from __future__ import annotations

import inspect
import warnings

import torch.nn as nn
from peft import LoraConfig as PeftLoraConfig
from peft import PeftModel, get_peft_model

from .config import TrainConfig

# Default LoRA target modules per architecture
# Note: PEFT blocks out_proj and conv1d for Mamba model types
ARCH_TARGET_MODULES: dict[str, list[str]] = {
    "mamba": ["in_proj"],
    "mamba2": ["in_proj"],
    "falcon_mamba": ["in_proj"],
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


def _tied(model: nn.Module) -> bool:
    if hasattr(model, "get_output_embeddings") and hasattr(model, "get_input_embeddings"):
        head = model.get_output_embeddings()
        if head is not None:
            return model.get_input_embeddings().weight is head.weight
    return bool(getattr(getattr(model, "config", None), "tie_word_embeddings", False))


def preflight(model: nn.Module, cfg: TrainConfig, model_type: str) -> None:
    from .model import configure_fast_path

    if not any(p.requires_grad and p.numel() for p in model.parameters()):
        raise ValueError("No trainable parameters")
    if cfg.training.mode != "lora":
        return
    targets = {name.split(".")[-1] for name, layer in model.named_modules()
               if hasattr(layer, "lora_A") or hasattr(layer, "lora_embedding_A")}
    if not targets:
        targets = set(get_target_modules(cfg, model_type))
    if (model_type in ("mamba", "falcon_mamba") and targets & {"x_proj", "dt_proj"}
            and not cfg.precision.disable_fast_path and configure_fast_path(model, False)):
        warnings.warn("CUDA mamba_inner_fn bypasses x_proj/dt_proj LoRA wrappers. "
                      "Set precision.disable_fast_path = true to train these adapters.")
    if targets & {"embeddings", "embed_tokens"} and "lm_head" not in targets and _tied(model):
        warnings.warn("Embeddings and lm_head are tied. Targeting only embeddings can "
                      "cause train-vs-merge divergence. Include lm_head or omit embeddings.")


def apply_lora(model: nn.Module, cfg: TrainConfig, model_type: str) -> nn.Module:
    """Wrap model with PEFT LoRA adapter."""
    target_modules = get_target_modules(cfg, model_type)

    options = {}
    names = {name.split(".")[-1] for name in target_modules}
    if (names & {"embeddings", "embed_tokens"} and "lm_head" in names and _tied(model)
            and "ensure_weight_tying" in inspect.signature(PeftLoraConfig).parameters):
        options["ensure_weight_tying"] = True

    peft_config = PeftLoraConfig(
        **options,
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
