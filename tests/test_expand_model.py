import unittest

import torch

from ludus_magnus.training.expand_model import expand
from ludus_magnus.model import ChessTransformer


class ExpandModelTests(unittest.TestCase):
    def test_identity_expansion_retains_moments_and_learns(self):
        torch.manual_seed(3)
        config = {"dimension": 8, "layers": 1, "max_length": 16, "dropout": 0}
        model = ChessTransformer(**config)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.0001)
        inputs = torch.tensor([[1, 10, 20]])
        model(inputs).square().mean().backward()
        optimizer.step()
        grown, grown_optimizer, _ = expand(model, optimizer, config, 3)
        model.eval()
        grown.eval()
        torch.testing.assert_close(model(inputs), grown(inputs), rtol=0, atol=0)
        old_state = optimizer.state[model.token_embedding.weight]
        new_state = grown_optimizer.state[grown.token_embedding.weight]
        torch.testing.assert_close(old_state["exp_avg"], new_state["exp_avg"])
        torch.testing.assert_close(old_state["step"], new_state["step"])
        self.assertEqual(grown_optimizer.param_groups[0]["lr"], 0.0001)
        grown_optimizer.zero_grad()
        grown(inputs).square().mean().backward()
        self.assertGreater(grown.blocks[1].attention.output.weight.grad.abs().sum().item(), 0)
        grown_optimizer.step()
        self.assertGreater(grown.blocks[1].attention.output.weight.abs().sum().item(), 0)


if __name__ == "__main__":
    unittest.main()
