import unittest

import chess

from ludus_magnus.evaluation.analyze_illegal_moves import classify, ply_bucket


class IllegalMoveAnalysisTests(unittest.TestCase):
    def test_categories(self):
        cases = [
            (chess.STARTING_FEN, "e2e4", "legal"),
            (chess.STARTING_FEN, "<EOS>", "invalid_or_special_token"),
            (chess.STARTING_FEN, "e3e4", "empty_source_square"),
            (chess.STARTING_FEN, "e7e5", "opponent_piece"),
            (chess.STARTING_FEN, "a1b1", "friendly_destination"),
            (chess.STARTING_FEN, "a1a3", "blocked_sliding_path"),
            (chess.STARTING_FEN, "b1b3", "invalid_piece_geometry"),
            (chess.STARTING_FEN, "e2d3", "pawn_diagonal_to_empty_no_valid_en_passant"),
            ("4k3/8/8/8/8/4p3/4P3/4K3 w - - 0 1", "e2e4", "blocked_pawn_push"),
            ("4k3/P7/8/8/8/8/8/4K3 w - - 0 1", "a7a8", "missing_promotion"),
            (chess.STARTING_FEN, "e2e4q", "invalid_promotion"),
            ("4k3/8/8/8/8/8/8/4K2R w - - 0 1", "e1g1", "castling_rule"),
            ("k3r3/8/8/8/8/8/4R3/4K3 w - - 0 1", "e2d2", "exposes_own_king"),
            ("k3r3/8/8/8/8/8/P7/4K3 w - - 0 1", "a2a3", "fails_to_escape_check"),
            ("k3r3/8/8/8/8/8/8/3K4 w - - 0 1", "d1e1", "king_moves_into_check"),
        ]
        for fen, token, category in cases:
            with self.subTest(token=token, fen=fen):
                self.assertEqual(classify(chess.Board(fen), token), category)

    def test_halfmove_buckets(self):
        self.assertEqual(ply_bucket(20), "001-020")
        self.assertEqual(ply_bucket(21), "021-040")
        self.assertEqual(ply_bucket(151), "151+")


if __name__ == "__main__":
    unittest.main()
