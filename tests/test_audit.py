import json
import math
import tempfile
import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock, patch
from pathlib import Path

import torch
from safetensors.torch import save_file

from apophis.audit import _delta_frobenius_norm, audit_adapter, build_parser, compare_base_and_adapter


class AuditTests(unittest.TestCase):
    def _adapter(self, *, target_modules=None, b=None) -> Path:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        path = Path(directory.name)
        config = {
            "base_model_name_or_path": "example/model",
            "peft_type": "LORA",
            "r": 2,
            "lora_alpha": 4,
            "target_modules": target_modules or ["in_proj"],
        }
        (path / "adapter_config.json").write_text(
            json.dumps(config), encoding="utf-8"
        )
        prefix = "base_model.model.backbone.layers.0.mixer.in_proj"
        save_file(
            {
                f"{prefix}.lora_A.weight": torch.eye(2),
                f"{prefix}.lora_B.weight": b if b is not None else torch.diag(torch.tensor([3.0, 4.0])),
            },
            path / "adapter_model.safetensors",
        )
        return path

    def test_dense_delta_norm_without_materializing_delta(self):
        norm = _delta_frobenius_norm(
            torch.eye(2), torch.diag(torch.tensor([3.0, 4.0])), scale=2.0
        )
        self.assertAlmostEqual(norm, 10.0)

    def test_healthy_mamba_adapter_report(self):
        report = audit_adapter(self._adapter())
        self.assertEqual(report["summary"]["status"], "healthy")
        self.assertEqual(report["summary"]["matrix_pairs"], 1)
        self.assertEqual(report["summary"]["covered_layers"], 1)
        self.assertEqual(report["summary"]["groups"], {"ssm": 1})
        self.assertTrue(math.isclose(report["summary"]["total_delta_frobenius"], 10.0))
        self.assertEqual(report["modules"][0]["effective_rank_upper_bound"], 2)

    def test_zero_update_and_missing_target_warn(self):
        report = audit_adapter(
            self._adapter(
                target_modules=["in_proj", "x_proj"],
                b=torch.zeros(2, 2),
            )
        )
        self.assertEqual(report["summary"]["status"], "warning")
        self.assertEqual(report["summary"]["dead_updates"], 1)
        self.assertEqual(report["summary"]["missing_targets"], ["x_proj"])

    def test_bamba_selectors_and_auxiliary_tensors(self):
        for selector in ("all-linear", r".*in_proj", ["mamba.in_proj"]):
            path = self._adapter(target_modules=selector)
            prefix = "model.layers.2.mamba.in_proj"
            save_file({
                prefix + ".lora_A.weight": torch.ones(2, 8192),
                prefix + ".lora_B.weight": torch.eye(2),
                prefix + ".lora_B.bias": torch.ones(2),
                prefix + ".lora_magnitude_vector": torch.ones(2),
            }, path / "adapter_model.safetensors")
            report = audit_adapter(path)
            self.assertEqual(report["summary"]["groups"], {"ssm": 1})
            self.assertEqual(report["warnings"], [])
            self.assertEqual(report["modules"][0]["effective_rank_upper_bound"], 1)

    def test_non_finite_skips_svd_and_is_json_safe(self):
        for value in (float("nan"), float("inf")):
            path = self._adapter(b=torch.full((2, 2), value))
            with patch("torch.linalg.svdvals", side_effect=AssertionError):
                report = audit_adapter(path)
            self.assertIn("non_finite_weights", report["warnings"][0])
            self.assertEqual(report["summary"]["status"], "warning")
            json.dumps(report, allow_nan=False)

    def test_token_weighted_comparison(self):
        tokenizer = Mock(side_effect=[{"input_ids": torch.ones(1, n, dtype=torch.long)}
                                      for n in (2, 4)])
        model = Mock(side_effect=[SimpleNamespace(loss=torch.tensor(loss))
                                  for loss in (1., 0., 3., 2.)])
        model.disable_adapter.return_value = nullcontext()
        with patch("apophis.audit.load_for_inference", return_value=(model, tokenizer)):
            result = compare_base_and_adapter(self._adapter(), ["one", "two"], device="cpu")
        self.assertAlmostEqual(result["base_perplexity"], math.exp(2.5))
        self.assertAlmostEqual(result["mean_adapter_loss"], 1.5)
        self.assertFalse(tokenizer.call_args.kwargs["return_token_type_ids"])
        self.assertFalse(model.call_args.kwargs["use_cache"])

    def test_audit_cli_defaults_to_static_analysis(self):
        args = build_parser().parse_args(["--adapter", "adapter"])
        self.assertIsNone(args.eval_text_file)
        self.assertFalse(args.fail_on_warning)


if __name__ == "__main__":
    unittest.main()
