"""Core training loop with accelerate integration."""

from __future__ import annotations

import math
import time

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import get_scheduler

from .checkpointing import load_checkpoint, save_checkpoint, save_final
from .config import TrainConfig
from .evaluation import compute_perplexity, forward_inputs
from .logging_utils import TrainLogger
from .utils import clean_memory, count_parameters, format_params


class MambaTrainer:
    """Training loop for Mamba-family models (LoRA or full fine-tune)."""

    def __init__(
        self,
        model: torch.nn.Module,
        tokenizer: object,
        train_loader: DataLoader,
        val_loader: DataLoader | None,
        cfg: TrainConfig,
        is_lora: bool,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.cfg = cfg
        self.is_lora = is_lora

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)

        # Optimizer
        self.optimizer = torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad],
            lr=cfg.training.learning_rate,
            weight_decay=cfg.training.weight_decay,
        )

        # Scheduler
        total_steps = (
            math.ceil(len(train_loader) / cfg.training.gradient_accumulation_steps)
        ) * cfg.training.num_epochs
        self.scheduler = get_scheduler(
            name=cfg.training.lr_scheduler,
            optimizer=self.optimizer,
            num_warmup_steps=cfg.training.warmup_steps,
            num_training_steps=total_steps,
        )

        self.logger = TrainLogger(cfg)
        self.global_step = 0
        self.last_eval_step = None
        self.start_epoch = 0
        self.start_batch_index = 0

        # AMP scaler for fp16 (bf16 doesn't need scaler)
        self.use_amp = (
            self.device.type == "cuda" and cfg.precision.mixed_precision != "no"
        )
        self.amp_dtype = (
            torch.float16 if cfg.precision.mixed_precision == "fp16" else torch.bfloat16
        )
        self.scaler = torch.amp.GradScaler(
            "cuda",
            enabled=(self.use_amp and cfg.precision.mixed_precision == "fp16"),
        )

        # Print stats
        trainable, total = count_parameters(model)
        print(f"Parameters: {format_params(trainable)} trainable / {format_params(total)} total "
              f"({100 * trainable / total:.2f}%)")
        print(f"Training: {cfg.training.num_epochs} epochs, {total_steps} optimizer steps")
        print(f"Device: {self.device}")

    def train(self) -> None:
        """Run the full training loop."""
        try:
            self._train()
        finally:
            self.logger.close()

    def _evaluate(self):
        if self.val_loader is None or self.last_eval_step == self.global_step:
            return
        ppl = compute_perplexity(self.model, self.val_loader, self.device,
                                 use_amp=self.use_amp, amp_dtype=self.amp_dtype)
        self.logger.log({"eval/perplexity": ppl}, self.global_step)
        self.last_eval_step = self.global_step
        print(f"Step {self.global_step}: perplexity = {ppl:.2f}")

    def _train(self):
        cfg = self.cfg

        # Resume if requested
        if cfg.checkpointing.resume_from:
            self.start_epoch, self.start_batch_index, self.global_step = load_checkpoint(
                self.model, self.optimizer, self.scheduler,
                cfg.checkpointing.resume_from, self.is_lora,
                load_model_weights=not self.is_lora, scaler=self.scaler,
            )

        self.model.train()
        accum_steps = cfg.training.gradient_accumulation_steps

        for epoch in range(self.start_epoch, cfg.training.num_epochs):
            sampler = getattr(self.train_loader, "sampler", None)
            if hasattr(sampler, "set_epoch"):
                sampler.set_epoch(epoch)

            epoch_loss = 0.0
            window_loss = 0.0
            processed_batches = 0
            t0 = time.time()

            progress = tqdm(
                enumerate(self.train_loader),
                total=len(self.train_loader),
                desc=f"Epoch {epoch + 1}/{cfg.training.num_epochs}",
            )

            for batch_idx, batch in progress:
                if epoch == self.start_epoch and batch_idx < self.start_batch_index:
                    continue

                inputs = forward_inputs(self.model, batch, self.device)

                remainder = len(self.train_loader) % accum_steps
                is_partial_tail = remainder and batch_idx >= len(self.train_loader) - remainder
                loss_divisor = remainder if is_partial_tail else accum_steps

                with torch.amp.autocast(
                    self.device.type,
                    dtype=self.amp_dtype,
                    enabled=self.use_amp,
                ):
                    outputs = self.model(**inputs)
                    loss = outputs.loss / loss_divisor

                self.scaler.scale(loss).backward()

                # Track loss
                micro_loss = outputs.loss.item()
                epoch_loss += micro_loss
                window_loss += micro_loss
                processed_batches += 1

                # Optimizer step at accumulation boundary
                is_accumulation_boundary = (batch_idx + 1) % accum_steps == 0
                is_last_batch = batch_idx + 1 == len(self.train_loader)
                if is_accumulation_boundary or is_last_batch:
                    if cfg.training.max_grad_norm > 0:
                        self.scaler.unscale_(self.optimizer)
                        torch.nn.utils.clip_grad_norm_(
                            self.model.parameters(),
                            cfg.training.max_grad_norm,
                        )

                    mean_loss = window_loss / loss_divisor
                    window_loss = 0.0
                    scale_before = self.scaler.get_scale()
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                    self.optimizer.zero_grad()
                    if self.scaler.get_scale() < scale_before:
                        continue
                    self.scheduler.step()
                    self.global_step += 1

                    # Logging
                    if (cfg.logging.logging_steps > 0
                            and self.global_step % cfg.logging.logging_steps == 0):
                        lr = self.scheduler.get_last_lr()[0]
                        avg_loss = epoch_loss / processed_batches
                        metrics = {
                            "train/loss": mean_loss,
                            "train/avg_loss": avg_loss,
                            "train/lr": lr,
                            "train/epoch": epoch + (batch_idx + 1) / len(self.train_loader),
                        }
                        self.logger.log(metrics, self.global_step)
                        progress.set_postfix(loss=f"{mean_loss:.4f}", lr=f"{lr:.2e}")

                    # Evaluation
                    if (self.val_loader is not None
                            and cfg.evaluation.eval_steps > 0
                            and self.global_step % cfg.evaluation.eval_steps == 0):
                        self._evaluate()

                    # Checkpointing
                    if (cfg.checkpointing.save_steps > 0
                            and self.global_step % cfg.checkpointing.save_steps == 0):
                        save_checkpoint(
                            self.model, self.optimizer, self.scheduler,
                            epoch + 1 if is_last_batch else epoch,
                            0 if is_last_batch else batch_idx + 1,
                            self.global_step, cfg, self.is_lora,
                            tokenizer=self.tokenizer, scaler=self.scaler,
                        )

            # End of epoch
            elapsed = time.time() - t0
            avg_loss = epoch_loss / max(processed_batches, 1)
            print(f"Epoch {epoch + 1} complete: avg_loss={avg_loss:.4f}, time={elapsed:.1f}s")

            self._evaluate()
            clean_memory()
            self.start_batch_index = 0

        # Save final model
        save_final(self.model, self.tokenizer, cfg, self.is_lora)
        print("Training complete.")
