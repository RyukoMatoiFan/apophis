import unittest

from apophis.generate import build_parser as generate_parser
from apophis.audit import build_parser as audit_parser
from apophis.merge_lora import build_parser as merge_parser
from apophis.train import build_parser as train_parser


class CliTests(unittest.TestCase):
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
