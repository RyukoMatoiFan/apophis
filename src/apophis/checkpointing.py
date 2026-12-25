"""Save, resume, merge, and export checkpoints."""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path

import torch

from .config import TrainConfig


def _save_weights(model, tokenizer, directory, is_lora):
    if is_lora:
        save_embeddings = True if getattr(model, "save_resized_embeddings", False) else "auto"
        model.save_pretrained(str(directory), save_embedding_layers=save_embeddings)
    else:
        model.save_pretrained(str(directory), safe_serialization=True)
    if tokenizer is not None:
        tokenizer.save_pretrained(str(directory))


def save_checkpoint(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: object,
    epoch: int,
    next_batch_index: int,
    global_step: int,
    cfg: TrainConfig,
    is_lora: bool,
    tokenizer=None,
    scaler=None,
) -> Path:
    """Save a training checkpoint."""
    output_dir = Path(cfg.checkpointing.output_dir)
    ckpt_dir = output_dir / f"checkpoint-{global_step}"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    _save_weights(model, tokenizer, ckpt_dir, is_lora)
    if scaler is not None and scaler.is_enabled():
        torch.save(scaler.state_dict(), ckpt_dir / "scaler.pt")

    # Save optimizer and scheduler state
    torch.save(optimizer.state_dict(), str(ckpt_dir / "optimizer.pt"))
    if scheduler is not None:
        torch.save(scheduler.state_dict(), str(ckpt_dir / "scheduler.pt"))

    # Save training state
    train_state = {
        "epoch": epoch,
        "next_batch_index": next_batch_index,
        "global_step": global_step,
    }
    with open(ckpt_dir / "training_state.json", "w", encoding="utf-8") as f:
        json.dump(train_state, f)

    print(f"Checkpoint saved: {ckpt_dir}")

    # Rotate old checkpoints
    _rotate_checkpoints(output_dir, cfg.checkpointing.save_total_limit)

    return ckpt_dir


def _rotate_checkpoints(output_dir: Path, save_total_limit: int) -> None:
    """Keep only the most recent save_total_limit checkpoints."""
    if save_total_limit <= 0:
        return

    ckpt_dirs = sorted(
        [d for d in output_dir.iterdir() if d.is_dir() and re.fullmatch(r"checkpoint-(\d+)", d.name)],
        key=lambda d: int(d.name.split("-")[1]),
    )

    while len(ckpt_dirs) > save_total_limit:
        oldest = ckpt_dirs.pop(0)
        print(f"  Removing old checkpoint: {oldest}")
        shutil.rmtree(oldest)


def load_checkpoint(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: object,
    resume_path: str,
    is_lora: bool,
    load_model_weights: bool = True,
    scaler=None,
) -> tuple[int, int, int]:
    """Resume state. Returns (epoch, next_batch_index, global_step)."""
    ckpt_dir = Path(resume_path)
    if not ckpt_dir.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_dir}")

    if is_lora and load_model_weights:
        from peft import PeftModel
        if isinstance(model, PeftModel):
            raise ValueError(
                "LoRA checkpoint weights must be loaded before trainer construction"
            )
    elif not is_lora and load_model_weights:
        from accelerate import load_checkpoint_in_model
        load_checkpoint_in_model(model, str(ckpt_dir))

    for filename, component in (("optimizer.pt", optimizer), ("scheduler.pt", scheduler),
                                ("scaler.pt", scaler if scaler and scaler.is_enabled() else None)):
        path = ckpt_dir / filename
        if component is not None and path.exists():
            component.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))

    state_path = ckpt_dir / "training_state.json"
    if state_path.exists():
        with open(state_path, "r", encoding="utf-8") as f:
            state = json.load(f)
        next_batch = state.get("next_batch_index", 0)
        print(
            f"Resumed from checkpoint: {ckpt_dir} "
            f"(epoch={state['epoch']}, batch={next_batch}, step={state['global_step']})"
        )
        return state["epoch"], next_batch, state["global_step"]

    print(f"Resumed from checkpoint: {ckpt_dir}")
    return 0, 0, 0


def save_final(
    model: torch.nn.Module,
    tokenizer: object,
    cfg: TrainConfig,
    is_lora: bool,
) -> Path:
    """Save the final model after training."""
    output_dir = Path(cfg.checkpointing.output_dir) / "checkpoint-final"
    output_dir.mkdir(parents=True, exist_ok=True)

    _save_weights(model, tokenizer, output_dir, is_lora)
    print(f"Final model saved: {output_dir}")
    return output_dir
