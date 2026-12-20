from pathlib import Path
import tempfile
import unittest

import torch

from ludus_magnus.model import ChessTransformer
from ludus_magnus.tokenizer import VOCAB
from ludus_magnus.training.train import load_training_checkpoint, save_training_checkpoint


class CheckpointTests(unittest.TestCase):
    def test_optimizer_state_round_trip(self):
        config = {"dimension": 8, "layers": 1, "max_length": 16, "dropout": 0.1}
        model = ChessTransformer(**config)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
        model(torch.tensor([[1, 2]])).sum().backward()
        optimizer.step()
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "checkpoint.pt"
            save_training_checkpoint(path, model, optimizer, config, 1, 1, {})
            restored, restored_optimizer, checkpoint = load_training_checkpoint(path, "cpu", 0.1)
            self.assertEqual(checkpoint["steps"], 1)
            self.assertEqual(restored_optimizer.param_groups[0]["lr"], 0.001)
            self.assertTrue(restored_optimizer.state)
            torch.testing.assert_close(model.token_embedding.weight, restored.token_embedding.weight)

    def test_legacy_requires_explicit_consent(self):
        config = {"dimension": 8, "layers": 1, "max_length": 16, "dropout": 0.1}
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "legacy.pt"
            torch.save({"model": ChessTransformer(**config).state_dict(), "config": config,
                        "vocab": VOCAB, "steps": 3}, path)
            with self.assertRaises(ValueError):
                load_training_checkpoint(path, "cpu", 0.001)
            _, optimizer, _ = load_training_checkpoint(path, "cpu", 0.001, True)
            self.assertFalse(optimizer.state)


if __name__ == "__main__":
    unittest.main()
