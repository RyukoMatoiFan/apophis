import tempfile
import unittest
from pathlib import Path

from apophis.config import TrainConfig, load_config, validate_config


class ConfigTests(unittest.TestCase):
    def _write(self, body: str) -> Path:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        path = Path(directory.name) / "config.toml"
        path.write_text(body, encoding="utf-8")
        return path

    def test_minimal_config_uses_defaults(self):
        config = load_config(
            self._write(
                """
[model]
name_or_path = "example/model"
[dataset]
name_or_path = "example/data"
"""
            )
        )
        self.assertEqual(config.training.mode, "lora")
        self.assertEqual(config.dataset.split, "train")

    def test_shipped_configs(self):
        for path in Path("configs").glob("*.toml"):
            cfg = load_config(path)
            self.assertFalse(cfg.model.trust_remote_code)
            self.assertFalse(cfg.precision.disable_fast_path)
            if path.name.startswith("mamba2"):
                self.assertEqual(cfg.model.name_or_path, "AntonV/mamba2-2.7b-hf")

    def test_invalid_options(self):
        for section, key, value in (
            ("model", "dtype", "unknown"), ("logging", "logging_steps", -1),
            ("evaluation", "eval_steps", -1), ("checkpointing", "save_steps", -1),
            ("training", "warmup_steps", -1), ("checkpointing", "save_total_limit", -1),
            ("dataset", "mask_prompt_loss", True), ("dataset", "prompt_field", "prompt"),
            ("precision", "disable_fast_path", "false"), ("model", "trust_remote_code", 1),
        ):
            with self.subTest(key=key):
                cfg = TrainConfig()
                cfg.model.name_or_path = cfg.dataset.name_or_path = "example"
                setattr(getattr(cfg, section), key, value)
                with self.assertRaises(ValueError):
                    validate_config(cfg)

    def test_fp16_scaler_needs_upcast(self):
        cfg = TrainConfig()
        cfg.model.name_or_path = cfg.dataset.name_or_path = "example"
        cfg.precision.mixed_precision = "fp16"
        for dtype in ("float16", "fp16"):
            cfg.model.dtype = dtype
            cfg.precision.fp32_params = False
            with self.assertRaisesRegex(ValueError, "GradScaler"):
                validate_config(cfg)
            cfg.precision.fp32_params = True
            validate_config(cfg)

    def test_unknown_key_is_rejected(self):
        path = self._write(
            """
[model]
name_or_path = "example/model"
unknown = true
[dataset]
name_or_path = "example/data"
"""
        )
        with self.assertRaisesRegex(ValueError, "Unknown config key"):
            load_config(path)

    def test_invalid_accumulation_is_rejected(self):
        path = self._write(
            """
[model]
name_or_path = "example/model"
[dataset]
name_or_path = "example/data"
[training]
gradient_accumulation_steps = 0
"""
        )
        with self.assertRaisesRegex(ValueError, "gradient_accumulation_steps"):
            load_config(path)


if __name__ == "__main__":
    unittest.main()
