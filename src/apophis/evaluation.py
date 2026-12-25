"""Perplexity computation on validation set."""

from __future__ import annotations

import inspect
import math

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm


def perplexity_from_loss(loss: float) -> float:
    try:
        return math.exp(loss)
    except OverflowError:
        return float("inf")


def forward_inputs(model, batch, device):
    """Filter optional inputs through both PEFT and the underlying model."""
    inputs = {key: batch[key].to(device) for key in ("input_ids", "labels")}
    optional = {"attention_mask", "seq_idx"} & batch.keys()
    if optional:
        layers = [model]
        if hasattr(model, "get_base_model"):
            layers.append(model.get_base_model())
        for layer in layers:
            params = inspect.signature(layer.forward).parameters
            if not any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
                optional.intersection_update(params)
        inputs.update({key: batch[key].to(device) for key in optional})
    return inputs


@torch.no_grad()
def compute_perplexity(
    model: torch.nn.Module,
    val_loader: DataLoader,
    device: torch.device,
    use_amp: bool = False,
    amp_dtype: torch.dtype = torch.bfloat16,
) -> float:
    """Compute perplexity over the validation DataLoader."""
    was_training = model.training
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    try:
        for batch in tqdm(val_loader, desc="Evaluating", leave=False):
            inputs = forward_inputs(model, batch, device)
            n_tokens = (inputs["labels"][..., 1:] != -100).sum().item()
            if not n_tokens:
                continue
            with torch.amp.autocast(torch.device(device).type, dtype=amp_dtype, enabled=use_amp):
                loss = model(**inputs, use_cache=False).loss
            total_loss += loss.item() * n_tokens
            total_tokens += n_tokens
    finally:
        model.train(was_training)

    return perplexity_from_loss(total_loss / total_tokens) if total_tokens else float("inf")
