import unittest

import torch

from ludus_magnus.model import ChessTransformer
from ludus_magnus.data.prepare_data import make_example
from ludus_magnus.tokenizer import IGNORE, VOCAB, encode
from ludus_magnus.training.train import batch_loss, tensor_batch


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

    def test_all_prefix_outputs_match_full_forward(self):
        self.model.eval()
        ids = torch.tensor([encode(["<BOS>", "e2e4", "e7e5", "g1f3", "b8c6"])])
        with torch.no_grad():
            full = self.model(ids)
            for length in range(1, ids.shape[1] + 1):
                torch.testing.assert_close(
                    full[:, length - 1], self.model(ids[:, :length])[:, -1],
                    atol=1e-6, rtol=1e-5)

    def test_padding_does_not_affect_real_predictions(self):
        self.model.eval()
        short = make_example(["e2e4"], "1-0")
        long = make_example(["d2d4", "d7d5", "c2c4"], "0-1")
        batch = tensor_batch([short, long])
        with torch.no_grad():
            outputs = self.model(batch["input_ids"], batch["attention_mask"])
            alone = self.model(torch.tensor([short["input_ids"]]))
            torch.testing.assert_close(outputs[0, :2], alone[0])
            changed = batch["input_ids"].clone()
            changed[0, 2:] = torch.tensor(encode(["g1f3", "b8c6"]))
            masked_outputs = self.model(changed, batch["attention_mask"])
            torch.testing.assert_close(outputs[0, :2], masked_outputs[0, :2])

    def test_ignored_output_positions_have_zero_loss_gradient(self):
        class OutputModel(torch.nn.Module):
            def __init__(self, scores):
                super().__init__()
                self.scores = scores

            def forward(self, inputs, mask):
                return self.scores

        batch = tensor_batch([
            make_example(["e2e4", "e7e5", "g1f3"], "1-0"),
            make_example(["d2d4", "d7d5"], "0-1"),
        ])
        scores = torch.randn(2, 4, len(VOCAB), requires_grad=True)
        model = OutputModel(scores)
        loss = batch_loss(model, batch, "cpu")
        supervised = batch["targets"] != IGNORE
        manual = torch.nn.functional.cross_entropy(scores[supervised], batch["targets"][supervised])
        torch.testing.assert_close(loss, manual)
        loss.backward()
        self.assertEqual(scores.grad[~supervised].abs().sum().item(), 0)
        self.assertGreater(scores.grad[supervised].abs().sum().item(), 0)


if __name__ == "__main__":
    unittest.main()
