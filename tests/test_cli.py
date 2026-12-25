import importlib
import io
import sys
import unittest
from unittest.mock import Mock, patch

import torch

from apophis import generate

from apophis.generate import build_parser as generate_parser
from apophis.audit import build_parser as audit_parser
from apophis.merge_lora import build_parser as merge_parser
from apophis.train import build_parser as train_parser


class CliTests(unittest.TestCase):
    def test_parser_imports_without_model_backends(self):
        with patch.dict(sys.modules, {"peft": None, "transformers": None}):
            for name in ("train", "merge_lora", "generate", "audit"):
                module = importlib.reload(importlib.import_module("apophis." + name))
                self.assertIn("usage", module.build_parser().format_help())

    def test_loading_flags(self):
        for parser, args in ((generate_parser, ["--model", "m", "--prompt", "p"]),
                             (merge_parser, ["--adapter", "a", "--output", "out"]),
                             (audit_parser, ["--adapter", "a"])):
            self.assertFalse(parser().parse_args(args).trust_remote_code)
            parsed = parser().parse_args(args + ["--trust-remote-code", "--device-map", "auto"])
            self.assertTrue(parsed.trust_remote_code)
            self.assertEqual(parsed.device_map, "auto")

    def test_empty_prompts(self):
        with patch.object(sys, "argv", ["generate", "--model", "m", "--prompt", "  "]):
            with self.assertRaisesRegex(ValueError, "empty"):
                generate.main()
        tokenizer = Mock(return_value={"input_ids": torch.empty(1, 0)})
        with patch.object(sys, "argv", ["generate", "--model", "m", "--prompt", "p"]), \
                patch("apophis.generate.load_for_inference", return_value=(Mock(), tokenizer)):
            with self.assertRaisesRegex(ValueError, "no tokens"):
                generate.main()

    def test_console_encoding_and_dispatch(self):
        tokenizer = Mock(return_value={"input_ids": torch.tensor([[1]])})
        tokenizer.decode.return_value = "λ"
        model = Mock()
        model.get_input_embeddings.return_value.weight = torch.zeros(1)
        model.generate.return_value = [[2]]
        stream = io.TextIOWrapper(io.BytesIO(), encoding="ascii", write_through=True)
        args = ["generate", "--model", "m", "--prompt", "p", "--device-map", "cpu"]
        with patch.object(sys, "argv", args), patch.object(sys, "stdout", stream), \
                patch("apophis.generate.load_for_inference", return_value=(model, tokenizer)):
            generate.main()
        self.assertIn(b"\\u03bb", stream.buffer.getvalue())
        model.to.assert_not_called()

    def test_train_cli(self):
        args = train_parser().parse_args(["--config", "train.toml"])
        self.assertEqual(args.config, "train.toml")

    def test_generate_cli_with_adapter(self):
        args = generate_parser().parse_args(
            ["--model", "base", "--adapter", "adapter", "--prompt", "Hello"]
        )
        self.assertEqual(args.adapter, "adapter")
        self.assertEqual(args.max_new_tokens, 128)

    def test_generate_requires_exactly_one_prompt_source(self):
        with self.assertRaises(SystemExit):
            generate_parser().parse_args(["--model", "base"])

    def test_merge_can_infer_base_model(self):
        args = merge_parser().parse_args(["--adapter", "adapter", "--output", "out"])
        self.assertIsNone(args.base_model)

    def test_audit_cli(self):
        args = audit_parser().parse_args(["--adapter", "adapter"])
        self.assertEqual(args.adapter, "adapter")


if __name__ == "__main__":
    unittest.main()
