"""Tokenizer loading with left-padding setup."""

from __future__ import annotations

from transformers import AutoTokenizer


def load_tokenizer(model_name: str) -> tuple[AutoTokenizer, bool]:
    """Load tokenizer with left-padding and pad_token fallback."""
    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        trust_remote_code=True,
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
