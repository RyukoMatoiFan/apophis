import inspect
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

os.environ["HF_HUB_OFFLINE"] = "1"

import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import (
    AutoModelForCausalLM, AutoTokenizer, BambaConfig, BambaForCausalLM,
    MambaConfig, MambaForCausalLM, PreTrainedTokenizerFast,
)

from apophis import generate, merge_lora, train
from apophis.checkpointing import save_final
from apophis.config import TrainConfig
from apophis.lora import ARCH_TARGET_MODULES, PeftLoraConfig, apply_lora, preflight
from apophis.model import configure_fast_path, dtype_kwargs, load_for_inference, load_model
from apophis.tokenizer_utils import load_tokenizer, resize_embeddings


def tiny_mamba():
    return MambaForCausalLM(MambaConfig(
        hidden_size=8, num_hidden_layers=1, vocab_size=16, state_size=4,
        tie_word_embeddings=True,
    ))


class ModelTests(unittest.TestCase):
    def setUp(self):
        self.cfg = TrainConfig()
        self.cfg.model.dtype = "float32"
        self.cfg.lora.rank = 2
        self.cfg.lora.dropout = 0
        # These tests use dense weights and do not require optional quantization backends.
        if "awq" not in sys.modules:
            sys.modules["awq"] = None
            self.addCleanup(sys.modules.pop, "awq", None)

    def test_targets_and_preflight(self):
        for name in ("mamba", "mamba2", "falcon_mamba"):
            self.assertEqual(ARCH_TARGET_MODULES[name], ["in_proj"])
        self.assertEqual(ARCH_TARGET_MODULES["bamba"],
                         ["in_proj", "q_proj", "k_proj", "v_proj", "o_proj"])
        model = tiny_mamba()
        model.is_fast_path_available = True
        self.cfg.lora.target_modules = ["x_proj", "dt_proj"]
        with self.assertWarnsRegex(UserWarning, "mamba_inner_fn"):
            preflight(model, self.cfg, "falcon_mamba")
        configure_fast_path(model, True)
        self.assertFalse(model.is_fast_path_available)
        for name in ("embeddings", "embed_tokens"):
            self.cfg.lora.target_modules = [name]
            with self.assertWarnsRegex(UserWarning, "lm_head"):
                preflight(model, self.cfg, "mamba")
        model.requires_grad_(False)
        with self.assertRaisesRegex(ValueError, "trainable"):
            preflight(model, self.cfg, "mamba")

    def test_weight_tying_option(self):
        self.cfg.lora.target_modules = ["embeddings", "lm_head"]
        with patch("apophis.lora.get_peft_model") as wrap:
            apply_lora(tiny_mamba(), self.cfg, "mamba")
        config = wrap.call_args.args[1]
        if "ensure_weight_tying" in inspect.signature(PeftLoraConfig).parameters:
            self.assertTrue(config.ensure_weight_tying)
        self.assertEqual(set(config.target_modules), {"embeddings", "lm_head"})

    def test_legacy_kwargs(self):
        def old_loader(torch_dtype=None):
            pass

        self.assertEqual(dtype_kwargs(old_loader, torch.float16), {"torch_dtype": torch.float16})
        self.assertEqual(dtype_kwargs(lambda dtype: None, torch.float32), {"dtype": torch.float32})
        with patch("apophis.model.version", return_value="4.49.0"):
            self.assertIn("torch_dtype", dtype_kwargs(lambda **kwargs: None, torch.float32))
        model = tiny_mamba()
        model.gradient_checkpointing_enable = lambda: setattr(model, "enabled", True)
        model.enable_input_require_grads = Mock()
        with patch("apophis.model.detect_architecture", return_value="mamba"), \
                patch.object(AutoModelForCausalLM, "from_pretrained", return_value=model) as load:
            load_model(self.cfg)
        self.assertFalse(load.call_args.kwargs["trust_remote_code"])
        self.assertTrue(model.enabled)
        model.enable_input_require_grads.assert_called_once()

    def check_gradients(self, base, expected):
        with tempfile.TemporaryDirectory() as folder:
            base.save_pretrained(folder)
            self.cfg.model.name_or_path = folder
            model, arch = load_model(self.cfg)
            model = apply_lora(model, self.cfg, arch)
            model.train()
            self.assertFalse(model.get_input_embeddings().weight.requires_grad)
            ids = torch.tensor([[1, 2, 3, 4]])
            model(input_ids=ids, labels=ids, use_cache=False).loss.backward()
            for target in expected:
                grads = [p.grad for name, p in model.named_parameters()
                         if target + ".lora_B" in name]
                self.assertTrue(grads, target)
                self.assertTrue(all(g is not None and g.abs().sum() > 0 for g in grads), target)

    def test_checkpointed_mamba_slow_path(self):
        self.cfg.precision.disable_fast_path = True
        self.cfg.lora.target_modules = ["x_proj", "dt_proj"]
        self.check_gradients(tiny_mamba(), self.cfg.lora.target_modules)

    def test_checkpointed_bamba(self):
        config = BambaConfig(vocab_size=16, hidden_size=16, intermediate_size=32,
                             num_attention_heads=2, num_key_value_heads=2, num_hidden_layers=2,
                             attn_layer_indices=[1], mamba_n_heads=2, mamba_d_state=4,
                             mamba_chunk_size=4)
        self.check_gradients(BambaForCausalLM(config), ["in_proj", "v_proj"])

    def test_added_pad_adapter_roundtrip(self):
        with tempfile.TemporaryDirectory() as folder:
            self.cfg.checkpointing.output_dir = folder
            base = Path(folder) / "base"
            tiny_mamba().save_pretrained(base)
            vocab = {str(i): i for i in range(16)}
            PreTrainedTokenizerFast(tokenizer_object=Tokenizer(WordLevel(vocab))).save_pretrained(base)
            self.cfg.model.name_or_path = str(base)
            model, arch = load_model(self.cfg)
            tokenizer, added = load_tokenizer(str(base))
            self.assertTrue(added)
            self.assertTrue(resize_embeddings(model, tokenizer))
            model = apply_lora(model, self.cfg, arch)
            model.save_resized_embeddings = True
            path = save_final(model, tokenizer, self.cfg, True)
            expected = model.get_input_embeddings().weight.detach().clone()
            with patch.object(AutoModelForCausalLM, "from_pretrained",
                              wraps=AutoModelForCausalLM.from_pretrained) as load:
                loaded, tok = load_for_inference(str(base), str(path), torch.float32, "cpu")
            self.assertEqual(len(tok), 17)
            self.assertEqual(tok.pad_token_id, 16)
            self.assertTrue(load.call_args.kwargs["low_cpu_mem_usage"])
            self.assertEqual(load.call_args.kwargs["device_map"], "cpu")
            self.assertFalse(load.call_args.kwargs["trust_remote_code"])
            torch.testing.assert_close(loaded.get_input_embeddings().weight, expected)
            merged = loaded.merge_and_unload()
            torch.testing.assert_close(merged.get_input_embeddings().weight, expected)

    def test_train_resume_merge_and_generate(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            base = root / "base"
            tiny_mamba().save_pretrained(base)
            vocab = {str(i): i for i in range(16)}
            PreTrainedTokenizerFast(tokenizer_object=Tokenizer(WordLevel(vocab))).save_pretrained(base)
            data = root / "data.jsonl"
            data.write_text('{"q":"1","a":"2"}\n{"q":"3","a":"4"}', encoding="utf-8")
            output = root / "trained"
            config = root / "config.toml"
            body = f"""
[model]
name_or_path = "{base.as_posix()}"
dtype = "float32"
[training]
num_epochs = 1
batch_size = 2
gradient_accumulation_steps = 1
warmup_steps = 0
[precision]
mixed_precision = "no"
[dataset]
name_or_path = "{data.as_posix()}"
prompt_field = "q"
response_field = "a"
mask_prompt_loss = true
packing = false
max_seq_length = 4
validation_split = 0.0
[logging]
use_tensorboard = false
[checkpointing]
save_steps = 1
output_dir = "{output.as_posix()}"
"""
            config.write_text(body, encoding="utf-8")
            with patch.object(sys, "argv", ["train", "--config", str(config)]), \
                    patch("torch.cuda.is_available", return_value=False):
                train.main()
                first = output / "checkpoint-1"
                self.assertTrue((first / "tokenizer.json").exists())
                config.write_text(body.replace("num_epochs = 1", "num_epochs = 2") +
                                  f'resume_from = "{first.as_posix()}"\n', encoding="utf-8")
                train.main()
            state = (output / "checkpoint-2" / "training_state.json").read_text(encoding="utf-8")
            self.assertEqual(json.loads(state), dict(epoch=2, next_batch_index=0, global_step=2))
            merged = root / "merged"
            args = ["merge", "--adapter", str(output / "checkpoint-final"),
                    "--output", str(merged), "--device-map", "cpu", "--dtype", "fp32"]
            with patch.object(sys, "argv", args):
                merge_lora.main()
            self.assertEqual(len(AutoTokenizer.from_pretrained(merged)), 17)
            args = ["generate", "--model", str(merged), "--prompt", "1", "--greedy",
                    "--max-new-tokens", "1", "--dtype", "fp32", "--device", "cpu"]
            with patch.object(sys, "argv", args), patch("builtins.print") as show:
                generate.main()
            self.assertTrue(show.call_args.args[0].startswith("1"))

    def test_tokenizer_fallback(self):
        with tempfile.TemporaryDirectory() as folder:
            with patch.object(AutoTokenizer, "from_pretrained") as load:
                load_tokenizer("base", True, folder)
            load.assert_called_once_with("base", trust_remote_code=True)
