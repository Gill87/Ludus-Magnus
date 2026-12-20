import math
import unittest

import chess
import torch

from ludus_magnus.evaluation.estimate_strength import choose_move, performance, rating_for_score
from ludus_magnus.tokenizer import TOKEN_TO_ID, VOCAB


class FixedModel:
    max_length = 512

    def __call__(self, ids):
        scores = torch.zeros(*ids.shape, len(VOCAB), device=ids.device)
        scores[..., TOKEN_TO_ID["e2e5"]] = 10  # illegal
        scores[..., TOKEN_TO_ID["e2e4"]] = 9
        return scores


class StrengthTests(unittest.TestCase):
    def test_raw_forfeits_while_filtered_chooses_legal(self):
        board = chess.Board()
        move, token, illegal = choose_move(FixedModel(), board, "raw", "cpu")
        self.assertIsNone(move)
        self.assertEqual(token, "e2e5")
        self.assertTrue(illegal)
        move, _, illegal = choose_move(FixedModel(), board, "filtered", "cpu")
        self.assertEqual(move.uci(), "e2e4")
        self.assertTrue(illegal)

    def test_rating_formula(self):
        self.assertAlmostEqual(rating_for_score(.5, [1500]), 1500)
        self.assertAlmostEqual(rating_for_score(.25, [1500]), 1500 + 400 * math.log10(1/3))
        self.assertIsNone(rating_for_score(0, [1500]))
        self.assertIsNone(rating_for_score(1, [1500]))

    def test_zero_score_returns_bound_not_fake_rating(self):
        games = [{"opponent_configured_elo": 1500, "model_points": 0,
                  "termination": "model_illegal_move_forfeit", "raw_illegal_turns": 1,
                  "model_turns": 10} for _ in range(100)]
        result = performance(games)
        self.assertIsNone(result["rough_performance_rating"])
        self.assertIsNone(result["rough_rating_interval"][0])
        self.assertLess(result["rough_rating_interval"][1], 1500)
        self.assertEqual(result["losses"], 100)


if __name__ == "__main__":
    unittest.main()
