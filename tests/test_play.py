import unittest

import torch

from ludus_magnus.play import board_from_moves, describe, predict
from ludus_magnus.tokenizer import TOKEN_TO_ID, VOCAB


class PlayTests(unittest.TestCase):
    def test_board_replays_and_describes_moves(self):
        board = board_from_moves(["e2e4", "e7e5"])
        info = describe(board)
        self.assertEqual(info["san"], ["e4", "e5"])
        self.assertEqual(info["turn"], "white")
        self.assertEqual(info["board"]["e4"], "P")

    def test_illegal_move_is_rejected(self):
        with self.assertRaises(ValueError):
            board_from_moves(["e2e5"])

    def test_illegal_top_prediction_is_not_filtered(self):
        class FixedModel:
            max_length = 32

            def __call__(self, inputs):
                scores = torch.zeros((1, inputs.shape[1], len(VOCAB)))
                scores[0, -1, TOKEN_TO_ID["e2e4"]] = 10
                scores[0, -1, TOKEN_TO_ID["e7e5"]] = 9
                return scores

        board = board_from_moves(["e2e4"])
        result = predict(FixedModel(), ["e2e4"], board, legal_filter=False)
        self.assertEqual(result["move"], "e2e4")
        self.assertFalse(result["legal"])
        self.assertEqual(len(result["raw"]), 5)


if __name__ == "__main__":
    unittest.main()
