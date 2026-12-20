import unittest

import torch

from ludus_magnus.evaluation.evaluate import evaluate
from ludus_magnus.data.prepare_data import make_example
from ludus_magnus.tokenizer import IGNORE, TOKEN_TO_ID, VOCAB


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

    def test_replay_matches_target_board_for_both_colors(self):
        class ScriptedModel(torch.nn.Module):
            def __init__(self, labels):
                super().__init__()
                self.labels = labels

            def forward(self, inputs, mask):
                scores = torch.zeros((*inputs.shape, len(VOCAB)))
                for row, labels in enumerate(self.labels):
                    for position, target in enumerate(labels):
                        if target != IGNORE:
                            scores[row, position, target] = 10
                return scores

        # Both colors win in separate synthetic examples; both sets of targets
        # must be tested against the board BEFORE that move, including castling.
        moves = ["e2e4", "e7e5", "g1f3", "b8c6", "f1c4", "g8f6", "e1g1"]
        games = [make_example(moves, result) for result in ("1-0", "0-1")]
        result = evaluate(ScriptedModel([g["targets"] for g in games]), games, 2, "cpu")
        self.assertEqual(result["positions"], len(moves))
        self.assertEqual(result["legal"], len(moves))
        self.assertEqual(result["correct"], len(moves))


if __name__ == "__main__":
    unittest.main()
