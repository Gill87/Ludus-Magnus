import json
from pathlib import Path
import tempfile
import unittest

import chess

from ludus_magnus.data.clean_data import clean_dataset
from ludus_magnus.data.prepare_data import result_matches_board
from tests.test_audit_data import record


class CleanDataTests(unittest.TestCase):
    def test_excludes_conflict_and_preserves_validation(self):
        moves = ["f2f3", "e7e5", "g2g4", "d8h4"]
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "source"
            output = Path(directory) / "clean"
            source.mkdir()
            games = [record(moves, "1-0"), record(["e2e4", "e7e5"], "1-0")]
            (source / "train.jsonl").write_text("\n".join(map(json.dumps, games)) + "\n")
            validation_bytes = (json.dumps(record(["d2d4"], "1-0")) + "\n").encode()
            (source / "validation.jsonl").write_bytes(validation_bytes)
            stats = clean_dataset(source, output)
            self.assertEqual(stats["excluded_count"], 1)
            self.assertEqual(stats["train_games"], 1)
            self.assertEqual((output / "validation.jsonl").read_bytes(), validation_bytes)
            self.assertEqual(len((source / "train.jsonl").read_text().splitlines()), 2)

    def test_ingestion_guard(self):
        board = chess.Board()
        self.assertTrue(result_matches_board(board, "1-0"))  # resignation allowed
        for move in ["f2f3", "e7e5", "g2g4", "d8h4"]:
            board.push_uci(move)
        self.assertFalse(result_matches_board(board, "1-0"))
        self.assertTrue(result_matches_board(board, "0-1"))
        self.assertFalse(result_matches_board(chess.Board("7k/5K2/6Q1/8/8/8/8/8 b - - 0 1"), "1-0"))


if __name__ == "__main__":
    unittest.main()
