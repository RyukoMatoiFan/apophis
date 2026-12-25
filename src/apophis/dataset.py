"""Dataset loading, tokenization, sequence packing, and DataLoader creation."""

from __future__ import annotations

import json
import random
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset, Sampler

from .config import TrainConfig


class PackedDataset(Dataset):
    """Pre-tokenized fixed-length chunks with optional masks and document IDs."""

    def __init__(self, token_ids: list[list[int] | dict[str, list[int]]], seq_length: int):
        self.chunks = token_ids
        self.seq_length = seq_length

    def __len__(self) -> int:
        return len(self.chunks)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        chunk = self.chunks[idx]
        if isinstance(chunk, dict):
            return {key: torch.tensor(value, dtype=torch.int32 if key == "seq_idx" else torch.long)
                    for key, value in chunk.items()}
        ids = torch.tensor(chunk, dtype=torch.long)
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


def _rows(cfg: TrainConfig):
    data = cfg.dataset
    path = Path(data.name_or_path)
    if not path.exists():
        from datasets import load_dataset

        yield from load_dataset(data.name_or_path, split=data.split)
    elif path.is_dir() and any((path / f).exists() for f in ("state.json", "dataset_dict.json")):
        from datasets import DatasetDict, load_from_disk

        ds = load_from_disk(str(path))
        yield from (ds[data.split] if isinstance(ds, DatasetDict) else ds)
    else:
        for file in sorted(path.iterdir()) if path.is_dir() else [path]:
            if not file.is_file():
                continue
            if file.suffix.lower() == ".txt":
                yield {data.text_field: file.read_text(encoding="utf-8")}
            elif file.suffix.lower() == ".jsonl":
                with file.open(encoding="utf-8") as stream:
                    for line in stream:
                        if line.strip():
                            yield json.loads(line)


def _examples(cfg: TrainConfig):
    data = cfg.dataset
    fields = (data.prompt_field, data.response_field) if data.prompt_field else (data.text_field,)
    for row in _rows(cfg):
        if isinstance(row, dict):
            parts = tuple(row.get(field) for field in fields)
            if all(isinstance(part, str) and part.strip() for part in parts):
                yield parts


def _load_raw_texts(cfg: TrainConfig) -> list[str]:
    return ["".join(parts) for parts in _examples(cfg)]


def _chunks(examples, tokenizer, data):
    """Keep token IDs, loss masks and document boundaries aligned across splits."""
    size = data.max_seq_length
    ids, labels, docs = [], [], []
    for doc, parts in enumerate(examples):
        tokens = []
        targets = []
        for i, part in enumerate(parts):
            encoded = tokenizer.encode(part, add_special_tokens=False)
            tokens.extend(encoded)
            if data.mask_prompt_loss:
                targets.extend([-100] * len(encoded) if i == 0 else encoded)
        if tokenizer.eos_token_id is not None:
            tokens.append(tokenizer.eos_token_id)
            if data.mask_prompt_loss:
                targets.append(tokenizer.eos_token_id)
        if not data.mask_prompt_loss:
            targets = tokens

        if not data.packing:
            tokens, targets = tokens[:size], targets[:size]
            pad = size - len(tokens)
            if any(t != -100 for t in targets[1:]):
                yield {"input_ids": [tokenizer.pad_token_id] * pad + tokens,
                       "labels": [-100] * pad + targets,
                       "attention_mask": [0] * pad + [1] * len(tokens)}
            continue

        offset = 0
        while offset < len(tokens):
            count = min(size - len(ids), len(tokens) - offset)
            ids.extend(tokens[offset:offset + count])
            if data.mask_prompt_loss:
                labels.extend(targets[offset:offset + count])
            if data.use_seq_idx:
                docs.extend([doc] * count)
            offset += count
            if len(ids) == size:
                if not labels and not docs:
                    yield ids
                elif not labels or any(t != -100 for t in labels[1:]):
                    chunk = {"input_ids": ids, "labels": labels or ids}
                    if docs:
                        chunk["seq_idx"] = [index - docs[0] for index in docs]
                    yield chunk
                ids, labels, docs = [], [], []


def _tokenize_and_pack(texts: list[str], tokenizer, seq_length: int) -> list[list[int]]:
    from .config import DatasetConfig

    examples = ((text,) for text in texts if isinstance(text, str) and text.strip())
    return list(_chunks(examples, tokenizer, DatasetConfig(max_seq_length=seq_length)))


def create_dataloaders(
    cfg: TrainConfig,
    tokenizer,
) -> tuple[DataLoader, DataLoader | None]:
    """Create train and optional validation DataLoaders.

    Returns (train_loader, val_loader). val_loader is None if validation_split <= 0.
    """
    print(f"Loading dataset: {cfg.dataset.name_or_path}")
    chunks = list(_chunks(_examples(cfg), tokenizer, cfg.dataset))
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
