import tempfile
import unittest
from pathlib import Path

from apophis.config import load_config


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
