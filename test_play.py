import unittest

import chess

from model import ChessTransformer
from play import board_from_moves, describe, predict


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

    def test_prediction_is_legal(self):
        model = ChessTransformer(dimension=16, layers=1, max_length=32, dropout=0).eval()
        board = board_from_moves(["e2e4"])
        result = predict(model, ["e2e4"], board)
        self.assertIn(chess.Move.from_uci(result["move"]), board.legal_moves)
        self.assertEqual(len(result["raw"]), 5)


if __name__ == "__main__":
    unittest.main()
