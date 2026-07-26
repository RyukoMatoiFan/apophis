import unittest

from apophis.dataset import EpochRandomSampler, PackedDataset, _tokenize_and_pack


class FakeTokenizer:
    eos_token_id = 99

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


if __name__ == "__main__":
    unittest.main()
