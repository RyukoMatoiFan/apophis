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

### LoRA and recurrent layers

The default LoRA target is `in_proj` for Mamba, Mamba-2 and Falcon Mamba.
Bamba also targets `q_proj`, `k_proj`, `v_proj` and `o_proj`. Override the list
with `lora.target_modules`. For Mamba or Falcon Mamba adapters targeting
`x_proj` or `dt_proj`, set `precision.disable_fast_path = true` (default
`false`). The fused CUDA kernel reads the weights directly and bypasses those
LoRA wrappers. Disabling it trades throughput for gradient flow. Some
Transformers versions share the kernel flag across models in one process.

On models with tied weights, adapting only the input embeddings can change
predictions after merging. When targeting both `embeddings` (or `embed_tokens`)
and `lm_head`, Apophis requests weight tying from PEFT if supported.
Gradient checkpointing defaults to enabled, prefers non-reentrant execution,
and enables gradients on embedding outputs even with frozen weights.

Use `configs/mamba2_2.7b_lora.toml` with `AntonV/mamba2-2.7b-hf`.
Mamba-2 requires HF-format weights and a config with `model_type = "mamba2"`.

### Data and supervised fine-tuning

Supported sources include

- a Hugging Face dataset name;
- one JSON object per line in a `.jsonl` file;
- a `.txt` file;
- a directory containing `.txt` or `.jsonl` files, or a Hugging Face dataset
  saved with `save_to_disk`.

For Hugging Face datasets, `dataset.split` defaults to `train`. The
`dataset.text_field` value selects the source text column (default
`text`). Empty and non-string values are skipped. The in-memory dataset
defaults to `num_workers = 0` to avoid extra copies on Windows.

For response-only supervision, provide both field names and include any
separators or chat formatting in the data. For example, use the following
section with a JSONL file containing `{"question":"Q: Hi\nA: ", "answer":"Hello"}`.

```toml
[dataset]
name_or_path = "examples.jsonl"
prompt_field = "question"
response_field = "answer"
mask_prompt_loss = true
packing = false
max_seq_length = 512
```

Prompt and response are tokenized separately, followed by EOS when available.
Prompt masking defaults to off. With masking enabled, prompt labels are
`-100`. Unpacked examples truncate on the right, pad on the left, mask pad
labels with `-100`, and include an attention mask. Choose a length that leaves
room for the response. Examples with no predictable target are skipped.

Packing defaults to on. It concatenates documents into fixed-length chunks
and drops the incomplete tail. Set `use_seq_idx = true` (default off) to
emit int32 document indices within each chunk. State resets require model
and kernel support for `seq_idx`. Some Bamba versions require CUDA kernels
for this feature. Use unpacked examples when document isolation is essential.

### Resume

Set the checkpoint in the same training configuration:

```toml
[checkpointing]
output_dir = "./output/mamba-130m-lora"
resume_from = "./output/mamba-130m-lora/checkpoint-200"
```

Resume restores model or adapter weights, optimizer state, scheduler state,
active fp16 scaler state, epoch, batch position, and global step. Keep model, dataset, batch size, and
gradient accumulation settings unchanged when resuming. Numbered checkpoints
include the tokenizer. Retention applies only to numbered directories.
Use `checkpoint-final` for inference or export.

### Loading options

Generation, merging and behavioral audits use low-memory model loading.
Pass `--device-map auto` to let Transformers place weights, or select
`--device-map cpu` or `--device-map cuda`. Without a map, generation and
behavioral audits use `--device auto` by default. Local adapter tokenizers
take precedence over the base tokenizer. Embeddings are resized before
adapter loading to accommodate added tokens.

Remote model code is disabled by default. Only enable `--trust-remote-code`
or training's `model.trust_remote_code = true` for repositories you trust.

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
Non-empty prompts can also be loaded from a UTF-8 file with `--prompt-file`.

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
- zero updates, unpaired factors and non-finite LoRA weights;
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
disabled and enabled. It reports token-weighted mean next-token loss, perplexity, loss delta, per-sample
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
fp32. Frozen base weights retain their configured dtype. When loading fp16
weights with fp16 AMP, keep this option enabled for GradScaler. Supported
loading dtypes are `float32`, `float16`, `bfloat16` (default) and their
aliases `fp32`, `fp16`, `bf16`.

Step intervals and warmup must be nonnegative integers. Zero disables
periodic logging, evaluation or saving for the respective interval.
Validation still runs once at epoch end if needed. A zero
`save_total_limit` keeps every numbered checkpoint.

## Tests

Install the development extra once. Both runners use local synthetic data
and tiny randomly initialized models. No model downloads are required.

```bash
python -m pip install -e ".[dev]"
python -m pytest -q
python -m unittest discover -s tests -v
```

## License

Apophis is available under the Apache License 2.0. See [LICENSE](LICENSE).
