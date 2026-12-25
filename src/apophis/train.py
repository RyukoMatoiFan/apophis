"""Command-line entry point for training."""

from __future__ import annotations

import argparse


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Apophis — Mamba SSM training")
    parser.add_argument("--config", required=True, help="Path to a TOML config file")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    from .config import load_config
    from .dataset import create_dataloaders
    from .lora import preflight, apply_lora, load_lora_for_training
    from .model import load_model, upcast_trainable_parameters
    from .tokenizer_utils import load_tokenizer, resize_embeddings
    from .trainer import MambaTrainer
    from .utils import set_seed

    cfg = load_config(args.config)
    set_seed(cfg.training.seed)

    model, model_type = load_model(cfg)
    tokenizer, added_token = load_tokenizer(
        cfg.model.name_or_path, cfg.model.trust_remote_code, cfg.checkpointing.resume_from
    )
    resized = resize_embeddings(model, tokenizer)

    is_lora = cfg.training.mode == "lora"
    if is_lora:
        if cfg.checkpointing.resume_from:
            model = load_lora_for_training(model, cfg.checkpointing.resume_from)
        else:
            model = apply_lora(model, cfg, model_type)
    else:
        for parameter in model.parameters():
            parameter.requires_grad = True

    if is_lora and (added_token or resized):
        model.save_resized_embeddings = True
    preflight(model, cfg, model_type)
    if cfg.precision.fp32_params:
        upcast_trainable_parameters(model)

    train_loader, val_loader = create_dataloaders(cfg, tokenizer)
    trainer = MambaTrainer(
        model, tokenizer, train_loader, val_loader, cfg, is_lora
    )
    trainer.train()


if __name__ == "__main__":
    main()
