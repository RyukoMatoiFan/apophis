import json
import math
import tempfile
import unittest
from pathlib import Path

import torch
from safetensors.torch import save_file

from apophis.audit import _delta_frobenius_norm, audit_adapter, build_parser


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

    def test_audit_cli_defaults_to_static_analysis(self):
        args = build_parser().parse_args(["--adapter", "adapter"])
        self.assertIsNone(args.eval_text_file)
        self.assertFalse(args.fail_on_warning)


if __name__ == "__main__":
    unittest.main()
