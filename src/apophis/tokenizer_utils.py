"""Tokenizer loading with left-padding setup."""

from __future__ import annotations

from pathlib import Path


def tokenizer_source(base: str, adapter: str | None) -> str:
    files = ("tokenizer.json", "tokenizer_config.json", "tokenizer.model", "vocab.json",
             "vocab.txt", "spiece.model")
    if adapter and any((Path(adapter) / name).is_file() for name in files):
        return adapter
    return base


def resize_embeddings(model, tokenizer) -> bool:
    if len(tokenizer) == model.get_input_embeddings().weight.shape[0]:
        return False
    model.resize_token_embeddings(len(tokenizer))
    return True


def load_tokenizer(model_name: str, trust_remote_code: bool = False,
                   adapter: str | None = None) -> tuple[object, bool]:
    """Load tokenizer with left-padding and pad_token fallback."""
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        tokenizer_source(model_name, adapter),
        trust_remote_code=trust_remote_code,
    )

    # Mamba requires left-padding
    tokenizer.padding_side = "left"

    # Ensure pad token exists
    added_token = False
    if tokenizer.pad_token is None:
        if tokenizer.eos_token is not None:
            tokenizer.pad_token = tokenizer.eos_token
            tokenizer.pad_token_id = tokenizer.eos_token_id
        else:
            # Last resort: add a pad token
            tokenizer.add_special_tokens({"pad_token": "[PAD]"})
            added_token = True

    print(f"Tokenizer loaded: vocab_size={tokenizer.vocab_size}, "
          f"padding_side={tokenizer.padding_side}, "
          f"pad_token='{tokenizer.pad_token}'")

    return tokenizer, added_token
