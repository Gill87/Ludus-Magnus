import hashlib
import unittest

from ludus_magnus.data.audit_data import check_game
from ludus_magnus.data.prepare_data import make_example
from ludus_magnus.tokenizer import IGNORE, TOKEN_TO_ID


def record(moves, result):
    return {"game_id": hashlib.sha256(" ".join(moves).encode()).hexdigest(),
            "result": result, **make_example(moves, result)}


class AuditTests(unittest.TestCase):
    def test_both_winner_colors_and_real_special_moves(self):
        # Legal sequence featuring an en passant capture.
        moves = ["e2e4", "a7a6", "e4e5", "d7d5", "e5d6"]
        self.assertEqual(check_game(record(moves, "1-0"))[1], 3)
        self.assertEqual(check_game(record(moves, "0-1"))[1], 2)

    def test_bad_alignment_detected(self):
        game = record(["e2e4", "e7e5", "g1f3"], "1-0")
        game["targets"][0] = TOKEN_TO_ID["g1f3"]
        with self.assertRaisesRegex(ValueError, "alignment"):
            check_game(game)

    def test_wrong_winner_mask_detected(self):
        game = record(["e2e4", "e7e5"], "0-1")
        game["targets"][1] = IGNORE
        with self.assertRaisesRegex(ValueError, "mask"):
            check_game(game)

    def test_illegal_replay_detected(self):
        with self.assertRaisesRegex(ValueError, "Illegal"):
            check_game(record(["e2e5"], "1-0"))

    def test_bad_digest_detected(self):
        game = record(["e2e4"], "1-0")
        game["game_id"] = "wrong"
        with self.assertRaisesRegex(ValueError, "Game ID"):
            check_game(game)

    def test_wrong_winner_on_terminal_board_flagged(self):
        # Fool's mate is a Black win even if the metadata says otherwise.
        moves = ["f2f3", "e7e5", "g2g4", "d8h4"]
        info = check_game(record(moves, "1-0"))[2]
        self.assertTrue(info["terminal_result_mismatch"])
        self.assertEqual(info["board_result"], "0-1")
        self.assertEqual(info["termination"], "CHECKMATE")


if __name__ == "__main__":
    unittest.main()
