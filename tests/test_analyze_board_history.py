from collections import Counter
import unittest

import torch

from ludus_magnus.evaluation.analyze_board_history import add_position, analyze, summarize
from ludus_magnus.model import ChessTransformer
from ludus_magnus.data.prepare_data import make_example


class BoardHistoryAnalysisTests(unittest.TestCase):
    def test_accuracy_and_conditional_denominators(self):
        target = [1] * 32 + [0] * 32
        changed = target.copy()
        changed[0] = 0
        counts = Counter()
        add_position(counts, target, target, True, True)
        add_position(counts, changed, target, False, False)
        result = summarize(counts)
        self.assertEqual(result["square_accuracy"], 127 / 128)
        self.assertEqual(result["occupied_square_accuracy"], 63 / 64)
        self.assertEqual(result["exact_board_accuracy"], .5)
        self.assertEqual(result["legality_when_board_exact"], 1.)
        self.assertEqual(result["legality_when_board_inexact"], 0.)
        self.assertEqual(result["mean_wrong_squares_on_illegal_move"], 1.)

    def test_empty_condition_returns_none(self):
        counts = Counter()
        add_position(counts, [0] * 64, [0] * 64, True, True)
        self.assertIsNone(summarize(counts)["legality_when_board_inexact"])
        self.assertIsNone(summarize(counts)["mean_wrong_squares_on_illegal_move"])

    def test_replay_and_padded_batch_count_winners_only(self):
        model = ChessTransformer(dimension=8, layers=1, max_length=16,
                                 dropout=0, board_tracking=True)
        games = [
            make_example(["e2e4", "e7e5", "g1f3"], "1-0"),
            make_example(["d2d4", "d7d5"], "0-1"),
        ]
        with torch.inference_mode():
            result = analyze(model, games, 2, "cpu")
        self.assertEqual(result["overall"]["positions"], 3)
        self.assertEqual(result["overall"]["occupied_total"], 96)
        self.assertEqual(result["by_ply"]["001-020"]["positions"], 3)


if __name__ == "__main__":
    unittest.main()
