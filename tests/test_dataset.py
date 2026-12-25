import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from apophis.config import TrainConfig
from apophis.dataset import _load_raw_texts, create_dataloaders

from apophis.dataset import EpochRandomSampler, PackedDataset, _tokenize_and_pack


class FakeTokenizer:
    eos_token_id = 99
    pad_token_id = 0

    def encode(self, text, add_special_tokens=False):
        return [int(value) for value in text.split()]


class DatasetTests(unittest.TestCase):
    def test_pack_inserts_eos_and_discards_short_tail(self):
        chunks = _tokenize_and_pack(["1 2", "3 4"], FakeTokenizer(), 3)
        self.assertEqual(chunks, [[1, 2, 99], [3, 4, 99]])

    def test_epoch_sampler_is_deterministic_per_epoch(self):
        dataset = PackedDataset([[index] for index in range(10)], 1)
        first = EpochRandomSampler(dataset, seed=7)
        second = EpochRandomSampler(dataset, seed=7)
        self.assertEqual(list(first), list(second))
        first.set_epoch(1)
        self.assertNotEqual(list(first), list(second))


class LocalDataTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.cfg = TrainConfig()
        self.data = self.cfg.dataset
        self.data.name_or_path = str(self.root)
        self.data.validation_split = 0
        self.data.max_seq_length = 6

    def test_mixed_directory_and_invalid_rows(self):
        (self.root / "a.JsOnL").write_text(
            'null\n{}\n{"text":null}\n{"text":42}\n{"text":" "}\n{"text":"1"}',
            encoding="utf-8")
        (self.root / "b.TXT").write_text("2", encoding="utf-8")
        self.assertEqual(_load_raw_texts(self.cfg), ["1", "2"])
        self.assertEqual(self.data.num_workers, 0)

    def test_disk_dataset(self):
        import sys
        from types import SimpleNamespace

        (self.root / "dataset_dict.json").touch()
        disk = SimpleNamespace(DatasetDict=dict, load_from_disk=lambda path: {
            "train": [{"text": None}, {"text": "valid"}]})
        with patch.dict(sys.modules, {"datasets": disk}):
            self.assertEqual(_load_raw_texts(self.cfg), ["valid"])

    def test_packed_sft_and_padding(self):
        (self.root / "a.JSONL").write_text(
            '{"q":"1","a":"2"}\n{"q":"3","a":"4"}\n{"q":"5","a":null}',
            encoding="utf-8")
        self.data.prompt_field = "q"
        self.data.response_field = "a"
        self.data.mask_prompt_loss = True
        self.data.use_seq_idx = True
        train, _ = create_dataloaders(self.cfg, FakeTokenizer())
        item = train.dataset[0]
        self.assertEqual(item["input_ids"].tolist(), [1, 2, 99, 3, 4, 99])
        self.assertEqual(item["labels"].tolist(), [-100, 2, 99, -100, 4, 99])
        self.assertEqual(item["seq_idx"].tolist(), [0, 0, 0, 1, 1, 1])
        self.assertEqual(item["seq_idx"].dtype, torch.int32)
        self.data.packing = False
        train, _ = create_dataloaders(self.cfg, FakeTokenizer())
        self.assertEqual(len(train.dataset), 2)
        for item in train.dataset:
            self.assertNotIn("seq_idx", item)
            self.assertEqual(item["attention_mask"].tolist(), [0, 0, 0, 1, 1, 1])
            self.assertEqual(item["labels"].tolist(), [-100] * 4 + item["input_ids"][-2:].tolist())


if __name__ == "__main__":
    unittest.main()
