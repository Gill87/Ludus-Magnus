import unittest

import torch

from ludus_magnus.model import CausalAttention, ChessTransformer


class MultiheadTests(unittest.TestCase):
    def test_one_head_matches_original_math_exactly(self):
        attention = CausalAttention(8, 0)
        x = torch.randn(2, 5, 8)
        mask = torch.tensor([[1, 1, 1, 1, 1], [1, 1, 1, 0, 0]], dtype=torch.bool)
        q, k, v = attention.query(x), attention.key(x), attention.value(x)
        scores = (q @ k.transpose(-2, -1) / (8 ** .5))
        scores = scores.masked_fill(torch.ones(5, 5, dtype=torch.bool).triu(1), -torch.inf)
        scores = scores.masked_fill(~mask[:, None], -torch.inf)
        expected = attention.output(scores.softmax(-1) @ v)
        torch.testing.assert_close(attention(x, mask), expected, rtol=0, atol=0)

    def test_four_heads_reference_and_gradients(self):
        attention = CausalAttention(8, 0, heads=4)
        x = torch.randn(2, 5, 8, requires_grad=True)
        mask = torch.tensor([[1, 1, 1, 1, 1], [1, 1, 1, 0, 0]], dtype=torch.bool)
        parts = []
        for head in range(4):
            q, k, v = [projection(x)[..., head * 2:(head + 1) * 2]
                       for projection in (attention.query, attention.key, attention.value)]
            scores = q @ k.transpose(-2, -1) / (2 ** .5)
            scores = scores.masked_fill(torch.ones(5, 5, dtype=torch.bool).triu(1), -torch.inf)
            scores = scores.masked_fill(~mask[:, None], -torch.inf)
            parts.append(scores.softmax(-1) @ v)
        torch.testing.assert_close(attention(x, mask), attention.output(torch.cat(parts, -1)))
        attention(x, mask).square().mean().backward()
        self.assertTrue(torch.isfinite(x.grad).all())
        for chunk in attention.query.weight.grad.chunk(4):
            self.assertGreater(chunk.abs().sum().item(), 0)

    def test_causality_and_parameters_preserved(self):
        one = ChessTransformer(dimension=8, layers=2, dropout=0)
        four = ChessTransformer(dimension=8, layers=2, dropout=0, heads=4)
        four.load_state_dict(one.state_dict())
        self.assertEqual(sum(p.numel() for p in one.parameters()),
                         sum(p.numel() for p in four.parameters()))
        x = torch.tensor([[1, 10, 20, 30]])
        changed = x.clone()
        changed[0, -1] = 40
        torch.testing.assert_close(four(x)[:, :-1], four(changed)[:, :-1], rtol=0, atol=0)
        with self.assertRaises(ValueError):
            CausalAttention(8, 0, heads=3)


if __name__ == "__main__":
    unittest.main()
