"""Perplexity computation on validation set."""

from __future__ import annotations

import math

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm


@torch.no_grad()
def compute_perplexity(
    model: torch.nn.Module,
    val_loader: DataLoader,
    device: torch.device,
) -> float:
    """Compute perplexity over the validation DataLoader."""
    model.eval()
    total_loss = 0.0
    total_tokens = 0

    for batch in tqdm(val_loader, desc="Evaluating", leave=False):
        input_ids = batch["input_ids"].to(device)
        labels = batch["labels"].to(device)

        outputs = model(input_ids=input_ids, labels=labels)
        loss = outputs.loss

        # Count non-padding tokens
        n_tokens = (labels != -100).sum().item()
        total_loss += loss.item() * n_tokens
        total_tokens += n_tokens

    model.train()

    if total_tokens == 0:
        return float("inf")

    avg_loss = total_loss / total_tokens
    try:
        return math.exp(avg_loss)
    except OverflowError:
        return float("inf")
