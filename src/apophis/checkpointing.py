"""Save, resume, merge, and export checkpoints."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import torch

from .config import TrainConfig


def save_checkpoint(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: object,
    epoch: int,
    next_batch_index: int,
    global_step: int,
    cfg: TrainConfig,
    is_lora: bool,
) -> Path:
    """Save a training checkpoint."""
    output_dir = Path(cfg.checkpointing.output_dir)
    ckpt_dir = output_dir / f"checkpoint-{global_step}"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    if is_lora:
        # PEFT handles LoRA adapter saving
        model.save_pretrained(str(ckpt_dir))
    else:
        model.save_pretrained(str(ckpt_dir), safe_serialization=True)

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
    with open(ckpt_dir / "training_state.json", "w") as f:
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
        [d for d in output_dir.iterdir() if d.is_dir() and d.name.startswith("checkpoint-")],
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

    opt_path = ckpt_dir / "optimizer.pt"
    if opt_path.exists():
        optimizer.load_state_dict(torch.load(str(opt_path), weights_only=True))

    sched_path = ckpt_dir / "scheduler.pt"
    if sched_path.exists() and scheduler is not None:
        scheduler.load_state_dict(torch.load(str(sched_path), weights_only=True))

    state_path = ckpt_dir / "training_state.json"
    if state_path.exists():
        with open(state_path, "r") as f:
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

    if is_lora:
        model.save_pretrained(str(output_dir))
    else:
        model.save_pretrained(str(output_dir), safe_serialization=True)

    tokenizer.save_pretrained(str(output_dir))
    print(f"Final model saved: {output_dir}")
    return output_dir
