import json
import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from apophis.checkpointing import load_checkpoint, save_checkpoint
from apophis.config import TrainConfig
from apophis.evaluation import compute_perplexity, forward_inputs
from apophis.logging_utils import TrainLogger
from apophis.trainer import MambaTrainer


def sample(values):
    ids = torch.tensor([values])
    return dict(input_ids=ids, labels=ids.clone(), attention_mask=torch.ones_like(ids),
                seq_idx=torch.zeros_like(ids, dtype=torch.int32))


class TinyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(1.0))
        self.calls = []

    def forward(self, input_ids, labels, attention_mask, seq_idx, use_cache=False):
        self.calls.append((self.training, use_cache, seq_idx.dtype))
        return SimpleNamespace(loss=self.weight * input_ids.float().mean())

    def save_pretrained(self, path, **kwargs):
        torch.save(self.state_dict(), Path(path) / "model.pt")


class TrainingTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.cfg = TrainConfig()
        self.cfg.training.num_epochs = 1
        self.cfg.training.gradient_accumulation_steps = 2
        self.cfg.logging.use_tensorboard = False
        self.cfg.logging.logging_steps = 1
        self.cfg.evaluation.eval_steps = 1
        self.cfg.checkpointing.output_dir = str(self.root)
        self.cfg.checkpointing.save_steps = 1
        self.model = TinyModel()
        self.data = [sample([1, 1]), sample([3, 3, 3, 3])]

    def trainer(self):
        with patch("torch.cuda.is_available", return_value=False):
            trainer = MambaTrainer(self.model, Mock(), self.data, self.data, self.cfg, False)
        trainer.logger = Mock()
        return trainer

    def test_eval_shifted_tokens_amp_and_state(self):
        self.model.eval()
        self.data[1]["labels"][0, 2] = -100
        with patch("torch.amp.autocast", wraps=torch.amp.autocast) as amp:
            ppl = compute_perplexity(self.model, self.data, torch.device("cpu"), use_amp=True)
        self.assertAlmostEqual(ppl, math.exp(7 / 3))
        amp.assert_called_with("cpu", dtype=torch.bfloat16, enabled=True)
        self.assertFalse(self.model.training)
        self.assertEqual(self.model.calls, [(False, False, torch.int32)] * 2)
        self.model.train()
        with patch.object(self.model, "forward", side_effect=RuntimeError):
            with self.assertRaises(RuntimeError):
                compute_perplexity(self.model, self.data, "cpu")
        self.assertTrue(self.model.training)

    def test_filter_optional_inputs(self):
        model = SimpleNamespace(forward=lambda input_ids, labels, attention_mask: None)
        inputs = forward_inputs(model, self.data[0], "cpu")
        self.assertEqual(set(inputs), {"input_ids", "labels", "attention_mask"})
        wrapper = SimpleNamespace(forward=lambda **kwargs: None, get_base_model=lambda: model)
        self.assertNotIn("seq_idx", forward_inputs(wrapper, self.data[0], "cpu"))

    def test_window_loss_epoch_boundary_and_single_eval(self):
        trainer = self.trainer()
        trainer.train()
        logs = trainer.logger.log.call_args_list
        self.assertEqual(logs[0].args[0]["train/loss"], 2)
        self.assertEqual(len(logs), 2)
        self.assertEqual(trainer.last_eval_step, 1)
        self.assertEqual(trainer.tokenizer.save_pretrained.call_count, 2)
        state = self.root / "checkpoint-1" / "training_state.json"
        self.assertEqual(json.loads(state.read_text(encoding="utf-8")),
                         dict(epoch=1, next_batch_index=0, global_step=1))
        trainer.logger.close.assert_called_once()

    def test_overflow_skips_scheduler(self):
        trainer = self.trainer()
        trainer.scaler = Mock()
        trainer.scaler.scale.side_effect = lambda loss: loss
        trainer.scaler.get_scale.side_effect = [8, 4]
        trainer.scheduler = Mock()
        trainer.train()
        trainer.scheduler.step.assert_not_called()
        self.assertEqual(trainer.global_step, 0)

    def test_zero_logging_and_partial_window(self):
        self.cfg.logging.logging_steps = 0
        self.cfg.training.gradient_accumulation_steps = 3
        trainer = self.trainer()
        trainer.train()
        self.assertEqual(trainer.global_step, 1)
        trainer.logger.log.assert_called_once()
        self.assertIn("eval/perplexity", trainer.logger.log.call_args.args[0])

    def test_close_both_logging_backends(self):
        logger = TrainLogger(self.cfg)
        logger._wandb_run = Mock()
        logger._wandb_run.finish.side_effect = RuntimeError
        logger._tb_writer = Mock()
        with self.assertRaises(RuntimeError):
            logger.close()
        logger._tb_writer.close.assert_called_once()

    def test_close_on_error(self):
        trainer = self.trainer()
        with patch.object(self.model, "forward", side_effect=RuntimeError):
            with self.assertRaises(RuntimeError):
                trainer.train()
        trainer.logger.close.assert_called_once()

    def test_rotation_and_scaler_roundtrip(self):
        self.cfg.checkpointing.save_total_limit = 1
        for suffix in ("final", "2", "3-other"):
            (self.root / ("checkpoint-" + suffix)).mkdir()
        trainer = self.trainer()
        scaler = Mock()
        scaler.state_dict.return_value = {"scale": 8}
        path = save_checkpoint(self.model, trainer.optimizer, trainer.scheduler, 2, 4,
                               10, self.cfg, False, trainer.tokenizer, scaler)
        self.assertEqual({p.name for p in self.root.iterdir()},
                         {"checkpoint-10", "checkpoint-final", "checkpoint-3-other"})
        with patch("torch.load", wraps=torch.load) as load:
            result = load_checkpoint(self.model, trainer.optimizer, trainer.scheduler,
                                     str(path), False, False, scaler)
        self.assertEqual(result, (2, 4, 10))
        self.assertEqual(load.call_count, 3)
        for call in load.call_args_list:
            self.assertEqual(call.kwargs, dict(map_location="cpu", weights_only=True))
        scaler.load_state_dict.assert_called_once_with({"scale": 8})
