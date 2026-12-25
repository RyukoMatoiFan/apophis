"""Unified logging interface for WandB and TensorBoard."""

from __future__ import annotations

from pathlib import Path

from .config import TrainConfig


class TrainLogger:
    """Unified logger wrapping optional WandB and TensorBoard writers."""

    def __init__(self, cfg: TrainConfig):
        self.cfg = cfg
        self._wandb_run = None
        self._tb_writer = None

        if cfg.logging.use_wandb:
            try:
                import wandb
                self._wandb_run = wandb.init(
                    project=cfg.logging.project_name,
                    name=cfg.logging.run_name,
                    config=self._flatten_config(cfg),
                )
                print("WandB logging: enabled")
            except ImportError:
                print("WandB logging: wandb not installed, skipping")

        if cfg.logging.use_tensorboard:
            try:
                from torch.utils.tensorboard import SummaryWriter
                tb_dir = Path(cfg.checkpointing.output_dir) / "tensorboard"
                tb_dir.mkdir(parents=True, exist_ok=True)
                self._tb_writer = SummaryWriter(log_dir=str(tb_dir))
                print(f"TensorBoard logging: {tb_dir}")
            except ImportError:
                print("TensorBoard logging: tensorboard not installed, skipping")

    def log(self, metrics: dict[str, float], step: int) -> None:
        if self._wandb_run is not None:
            import wandb
            wandb.log(metrics, step=step)

        if self._tb_writer is not None:
            for k, v in metrics.items():
                self._tb_writer.add_scalar(k, v, step)

    def close(self) -> None:
        try:
            if self._wandb_run is not None:
                self._wandb_run.finish()
        finally:
            if self._tb_writer is not None:
                self._tb_writer.close()

    @staticmethod
    def _flatten_config(cfg: TrainConfig) -> dict:
        """Flatten nested dataclass config for logging."""
        flat = {}
        for section_name in ("model", "training", "precision", "lora", "dataset",
                             "evaluation", "checkpointing", "logging"):
            section = getattr(cfg, section_name)
            for k, v in section.__dict__.items():
                flat[f"{section_name}.{k}"] = v
        return flat
