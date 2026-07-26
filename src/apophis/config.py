"""TOML config parsing → TrainConfig dataclass."""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path

if sys.version_info >= (3, 11):
    import tomllib
else:
    import tomli as tomllib


@dataclass
class ModelConfig:
    name_or_path: str = ""
    dtype: str = "bfloat16"


@dataclass
class TrainingConfig:
    mode: str = "lora"  # "lora" or "full"
    num_epochs: int = 3
    batch_size: int = 2
    gradient_accumulation_steps: int = 8
    learning_rate: float = 2e-4
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0
    warmup_steps: int = 100
    lr_scheduler: str = "cosine"
    seed: int = 42


@dataclass
class PrecisionConfig:
    mixed_precision: str = "bf16"
    fp32_params: bool = True
    gradient_checkpointing: bool = True


@dataclass
class LoraConfig:
    rank: int = 16
    alpha: int = 32
    dropout: float = 0.05
    target_modules: list[str] | None = None  # auto-detected if None


@dataclass
class DatasetConfig:
    name_or_path: str = ""
    split: str = "train"
    text_field: str = "text"
    max_seq_length: int = 2048
    validation_split: float = 0.05
    num_workers: int = 4


@dataclass
class EvaluationConfig:
    eval_steps: int = 500


@dataclass
class CheckpointingConfig:
    output_dir: str = "./output"
    save_steps: int = 500
    save_total_limit: int = 3
    resume_from: str | None = None


@dataclass
class LoggingConfig:
    logging_steps: int = 10
    use_wandb: bool = False
    use_tensorboard: bool = True
    project_name: str = "apophis"
    run_name: str | None = None


@dataclass
class TrainConfig:
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    precision: PrecisionConfig = field(default_factory=PrecisionConfig)
    lora: LoraConfig = field(default_factory=LoraConfig)
    dataset: DatasetConfig = field(default_factory=DatasetConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
    checkpointing: CheckpointingConfig = field(default_factory=CheckpointingConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)


def _apply_dict(dc: object, d: dict) -> None:
    for k, v in d.items():
        if not hasattr(dc, k):
            raise ValueError(f"Unknown config key: {k}")
        setattr(dc, k, v)


def load_config(path: str | Path) -> TrainConfig:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")

    with open(path, "rb") as f:
        raw = tomllib.load(f)

    cfg = TrainConfig()
    section_map = {
        "model": cfg.model,
        "training": cfg.training,
        "precision": cfg.precision,
        "lora": cfg.lora,
        "dataset": cfg.dataset,
        "evaluation": cfg.evaluation,
        "checkpointing": cfg.checkpointing,
        "logging": cfg.logging,
    }

    for section_name, section_obj in section_map.items():
        if section_name in raw:
            _apply_dict(section_obj, raw[section_name])

    _validate(cfg)
    return cfg


def _validate(cfg: TrainConfig) -> None:
    if not cfg.model.name_or_path:
        raise ValueError("model.name_or_path is required")
    if not cfg.dataset.name_or_path:
        raise ValueError("dataset.name_or_path is required")
    if cfg.training.mode not in ("lora", "full"):
        raise ValueError(f"training.mode must be 'lora' or 'full', got '{cfg.training.mode}'")
    if cfg.precision.mixed_precision not in ("no", "fp16", "bf16"):
        raise ValueError(f"precision.mixed_precision must be 'no', 'fp16', or 'bf16'")
    if cfg.training.learning_rate <= 0:
        raise ValueError("training.learning_rate must be positive")
    if cfg.training.num_epochs < 1:
        raise ValueError("training.num_epochs must be >= 1")
    if cfg.training.batch_size < 1:
        raise ValueError("training.batch_size must be >= 1")
    if cfg.training.gradient_accumulation_steps < 1:
        raise ValueError("training.gradient_accumulation_steps must be >= 1")
    if cfg.lora.rank < 1:
        raise ValueError("lora.rank must be >= 1")
    if not 0 <= cfg.dataset.validation_split < 1:
        raise ValueError("dataset.validation_split must be in [0, 1)")
    if cfg.dataset.max_seq_length < 1:
        raise ValueError("dataset.max_seq_length must be >= 1")
    if cfg.checkpointing.save_total_limit < 0:
        raise ValueError("checkpointing.save_total_limit must be >= 0")
