import unittest

import torch

from evaluate import evaluate
from prepare_data import make_example
from tokenizer import TOKEN_TO_ID, VOCAB


class FixedModel(torch.nn.Module):
    def forward(self, inputs, mask):
        scores = torch.zeros((*inputs.shape, len(VOCAB)))
        scores[:, :, TOKEN_TO_ID["e2e4"]] = 10
        return scores


class EvaluateTests(unittest.TestCase):
    def test_legal_and_correct_counted_only_on_winner_turns(self):
        # e2e4 is a correct legal first move, but illegal after it was played.
        game = make_example(["e2e4", "e7e5", "g1f3"], "1-0")
        result = evaluate(FixedModel(), [game], 1, "cpu")
        self.assertEqual(result["positions"], 2)
        self.assertEqual(result["legal"], 1)
        self.assertEqual(result["correct"], 1)


if __name__ == "__main__":
    unittest.main()
