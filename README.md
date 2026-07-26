# Apophis

Apophis provides command-line tools for training Mamba-family causal language
models. It supports LoRA and full fine-tuning, checkpoint resume, perplexity
evaluation, TensorBoard or Weights & Biases logging, adapter inference,
exporting a merged standalone model, and post-training adapter auditing.

Supported architecture identifiers:

- `mamba`
- `mamba2`
- `falcon_mamba`
- `bamba`

Bamba support requires Transformers 4.49 or newer, as enforced by the package
dependencies.

## Installation

Python 3.10 or newer and a CUDA-capable PyTorch installation are recommended.

```bash
python -m pip install -e ".[cuda,tensorboard]"
```

The optional `cuda` dependencies provide native Mamba kernels. When they are
not installed, training uses the Transformers fallback implementation.

## Train

Choose one of the configurations in `configs/` or create a TOML file:

```bash
apophis-train --config configs/mamba_130m_lora.toml
```

From a source checkout, this equivalent command does not require installation:

```bash
python train.py --config configs/mamba_130m_lora.toml
```

Datasets may be:

- a Hugging Face dataset name;
- one JSON object per line in a `.jsonl` file;
- a `.txt` file;
- a directory containing `.txt` files.

For Hugging Face datasets, `dataset.split` defaults to `train`. The
`dataset.text_field` value selects the source text column.

### Resume

Set the checkpoint in the same training configuration:

```toml
[checkpointing]
output_dir = "./output/mamba-130m-lora"
resume_from = "./output/mamba-130m-lora/checkpoint-200"
```

Resume restores model or adapter weights, optimizer state, scheduler state,
epoch, batch position, and global step. Keep model, dataset, batch size, and
gradient accumulation settings unchanged when resuming.

## Generate with a LoRA adapter

```bash
apophis-generate \
  --model state-spaces/mamba-130m-hf \
  --adapter output/mamba-130m-lora/checkpoint-final \
  --prompt "State space language models" \
  --max-new-tokens 128
```

Use `--greedy` for deterministic decoding. Sampling controls include
`--temperature`, `--top-p`, `--top-k`, `--repetition-penalty`, and `--seed`.
Prompts can also be loaded from a UTF-8 file with `--prompt-file`.

## Merge and run a standalone model

The base model is normally inferred from the adapter:

```bash
apophis-merge \
  --adapter output/mamba-130m-lora/checkpoint-final \
  --output output/mamba-130m-merged
```

Generate from the merged directory without `--adapter`:

```bash
apophis-generate \
  --model output/mamba-130m-merged \
  --prompt "State space language models"
```

Large merged models are saved as sharded safetensors. Configure the shard size
with `--max-shard-size`.

## Audit a trained adapter

The audit command checks a LoRA checkpoint for non-zero low-rank updates and
reports their coverage across Mamba SSM, attention, and embedding modules:

```bash
apophis-audit \
  --adapter output/mamba-130m-lora/checkpoint-final \
  --output output/mamba-130m-lora/audit.json \
  --fail-on-warning
```

The static audit does not load the base model. It reports:

- paired LoRA matrices and covered layers;
- configured targets missing from the checkpoint;
- zero or unpaired adapter updates;
- effective-rank upper bounds;
- per-module and aggregate Frobenius norms of the scaled dense update;
- coverage grouped into SSM, attention, embedding, and other modules.

The update norm is calculated from the low-rank factors without allocating the
corresponding dense weight matrix.

For a behavioral comparison, provide representative evaluation texts with one
sample per line:

```bash
apophis-audit \
  --adapter output/mamba-130m-lora/checkpoint-final \
  --eval-text-file eval.txt \
  --output output/mamba-130m-lora/audit.json
```

The behavioral audit evaluates the same tokenized samples with the adapter
disabled and enabled. It reports mean loss, perplexity, loss delta, per-sample
results, and the fraction of samples where the adapter improves next-token
loss. A negative mean loss delta indicates improvement on the supplied
evaluation set; it is not by itself a general quality guarantee.

## Configuration reference

The main sections are:

- `model`: model name/path and loading dtype;
- `training`: mode, epochs, batch size, accumulation, optimizer and scheduler;
- `precision`: mixed precision, fp32 trainable parameters, checkpointing;
- `lora`: rank, alpha, dropout, and optional target module override;
- `dataset`: source, split, text field, sequence length, validation fraction;
- `evaluation`: perplexity interval;
- `checkpointing`: output, interval, retention, and resume checkpoint;
- `logging`: console interval, TensorBoard, and Weights & Biases.

When `precision.fp32_params = true`, only trainable parameters are promoted to
fp32. Frozen base weights retain their configured dtype.

## Tests

```bash
python -m unittest discover -s tests -v
```

## License

Apophis is available under the Apache License 2.0. See [LICENSE](LICENSE).
