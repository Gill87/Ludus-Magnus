import unittest

import torch

from model import ChessTransformer
from prepare_data import make_example
from tokenizer import IGNORE, VOCAB, encode
from train import batch_loss, tensor_batch


class ModelTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(1)
        self.model = ChessTransformer(dimension=16, layers=1, max_length=16, dropout=0)

    def test_shape_and_causal_mask(self):
        self.model.eval()
        first = torch.tensor([encode(["<BOS>", "e2e4", "e7e5", "g1f3"])])
        second = torch.tensor([encode(["<BOS>", "e2e4", "c7c5", "b1c3"])])
        with torch.no_grad():
            a, b = self.model(first), self.model(second)
        self.assertEqual(a.shape, (1, 4, len(VOCAB)))
        torch.testing.assert_close(a[:, :2], b[:, :2])

    def test_winner_only_loss_ignores_other_targets(self):
        game = make_example(["e2e4", "e7e5", "g1f3"], "1-0")
        batch = tensor_batch([game])
        loss = batch_loss(self.model, batch, "cpu")
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertIsNotNone(self.model.token_embedding.weight.grad)
        self.assertEqual(game["targets"][1], IGNORE)

    def test_tiny_batch_can_be_memorized(self):
        torch.set_num_threads(1)
        self.model.train()
        batch = tensor_batch([make_example(["e2e4", "e7e5", "g1f3"], "1-0")])
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=0.01)
        initial = batch_loss(self.model, batch, "cpu").item()
        for _ in range(40):
            optimizer.zero_grad()
            loss = batch_loss(self.model, batch, "cpu")
            loss.backward()
            optimizer.step()
        self.assertLess(batch_loss(self.model, batch, "cpu").item(), initial * 0.25)


if __name__ == "__main__":
    unittest.main()
