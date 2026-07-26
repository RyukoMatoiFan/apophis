"""Dataset loading, tokenization, sequence packing, and DataLoader creation."""

from __future__ import annotations

from pathlib import Path
import random

import torch
from torch.utils.data import DataLoader, Dataset, Sampler
from transformers import PreTrainedTokenizer

from .config import TrainConfig


class PackedDataset(Dataset):
    """Pre-tokenized, packed dataset — fixed-length chunks with no padding waste."""

    def __init__(self, token_ids: list[list[int]], seq_length: int):
        self.chunks = token_ids
        self.seq_length = seq_length

    def __len__(self) -> int:
        return len(self.chunks)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        ids = torch.tensor(self.chunks[idx], dtype=torch.long)
        return {
            "input_ids": ids,
            "labels": ids.clone(),
        }


class EpochRandomSampler(Sampler[int]):
    """Deterministic shuffle that can be reconstructed when resuming an epoch."""

    def __init__(self, data_source: Dataset, seed: int):
        self.data_source = data_source
        self.seed = seed
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __iter__(self):
        generator = torch.Generator()
        generator.manual_seed(self.seed + self.epoch)
        yield from torch.randperm(len(self.data_source), generator=generator).tolist()

    def __len__(self) -> int:
        return len(self.data_source)


def _load_raw_texts(cfg: TrainConfig) -> list[str]:
    """Load raw text strings from HF dataset, JSONL, or plain text files."""
    path = cfg.dataset.name_or_path
    text_field = cfg.dataset.text_field

    p = Path(path)
    if p.exists():
        if p.suffix == ".jsonl":
            import json
            texts = []
            with open(p, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        obj = json.loads(line)
                        texts.append(obj[text_field])
            return texts
        elif p.suffix == ".txt":
            with open(p, "r", encoding="utf-8") as f:
                return [f.read()]
        elif p.is_dir():
            # Directory of text files
            texts = []
            for txt_file in sorted(p.glob("*.txt")):
                with open(txt_file, "r", encoding="utf-8") as f:
                    texts.append(f.read())
            return texts

    # HuggingFace dataset
    from datasets import load_dataset
    ds = load_dataset(path, split=cfg.dataset.split)
    return [row[text_field] for row in ds]


def _tokenize_and_pack(
    texts: list[str],
    tokenizer: PreTrainedTokenizer,
    seq_length: int,
) -> list[list[int]]:
    """Tokenize all texts, concatenate, and chunk into fixed-length sequences."""
    all_ids: list[int] = []
    eos_id = tokenizer.eos_token_id

    for text in texts:
        ids = tokenizer.encode(text, add_special_tokens=False)
        all_ids.extend(ids)
        if eos_id is not None:
            all_ids.append(eos_id)

    # Chunk into seq_length pieces, discard trailing incomplete chunk
    chunks = []
    for i in range(0, len(all_ids) - seq_length + 1, seq_length):
        chunks.append(all_ids[i : i + seq_length])

    return chunks


def create_dataloaders(
    cfg: TrainConfig,
    tokenizer: PreTrainedTokenizer,
) -> tuple[DataLoader, DataLoader | None]:
    """Create train and optional validation DataLoaders.

    Returns (train_loader, val_loader). val_loader is None if validation_split <= 0.
    """
    print(f"Loading dataset: {cfg.dataset.name_or_path}")
    texts = _load_raw_texts(cfg)
    print(f"  Raw samples: {len(texts)}")

    chunks = _tokenize_and_pack(texts, tokenizer, cfg.dataset.max_seq_length)
    print(f"  Packed chunks (seq_len={cfg.dataset.max_seq_length}): {len(chunks)}")

    if len(chunks) == 0:
        raise ValueError("Dataset produced 0 chunks. Check data and max_seq_length.")

    # Deterministic split avoids reserving a potentially biased prefix.
    random.Random(cfg.training.seed).shuffle(chunks)

    # Train/val split
    val_loader = None
    if cfg.dataset.validation_split > 0 and len(chunks) > 1:
        n_val = max(1, int(len(chunks) * cfg.dataset.validation_split))
        val_chunks = chunks[:n_val]
        train_chunks = chunks[n_val:]
        val_ds = PackedDataset(val_chunks, cfg.dataset.max_seq_length)
        val_loader = DataLoader(
            val_ds,
            batch_size=cfg.training.batch_size,
            shuffle=False,
            num_workers=cfg.dataset.num_workers,
            pin_memory=torch.cuda.is_available(),
        )
        print(f"  Validation chunks: {n_val}")
    else:
        train_chunks = chunks

    train_ds = PackedDataset(train_chunks, cfg.dataset.max_seq_length)
    sampler = EpochRandomSampler(train_ds, cfg.training.seed)
    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.training.batch_size,
        sampler=sampler,
        drop_last=False,
        num_workers=cfg.dataset.num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    print(f"  Training chunks: {len(train_chunks)}, batches/epoch: {len(train_loader)}")

    return train_loader, val_loader
