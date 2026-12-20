import random
import unittest

import chess
import torch

from ludus_magnus.board_legality import (
    BoardLegalityModel, balanced_legality_loss, board_tokens, legal_ids, tensor_batch,
)
from ludus_magnus.data.prepare_data import make_example
from ludus_magnus.data.prepare_legality import scenarios
from ludus_magnus.tokenizer import TOKEN_TO_ID, VOCAB


class BoardLegalityTests(unittest.TestCase):
    def test_square_and_state_encoding(self):
        board = chess.Board()
        tokens = board_tokens(board)
        self.assertEqual(len(tokens), 68)
        self.assertEqual(tokens[chess.E1], chess.KING)
        self.assertEqual(tokens[chess.E8], chess.KING + 6)
        self.assertEqual(tokens[chess.E4], 0)
        board.push_uci("e2e4")
        changed = board_tokens(board)
        self.assertEqual(changed[chess.E4], chess.PAWN)
        self.assertEqual(changed[chess.E2], 0)
        self.assertNotEqual(tokens[64], changed[64])
        self.assertEqual(changed[66], 31 + chess.E3)

    def test_special_rules_labels(self):
        cases = (
            (chess.STARTING_FEN, "e2e4", "e2e5"),
            ("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1", "e1g1", "e1e3"),
            ("4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1", "e5d6", "e5f6"),
            ("4k3/P7/8/8/8/8/8/4K3 w - - 0 1", "a7a8q", "a7a8"),
            ("k3r3/8/8/8/8/8/4R3/4K3 w - - 0 1", "e2e3", "e2d2"),
        )
        for fen, legal, illegal in cases:
            with self.subTest(fen=fen):
                ids = legal_ids(chess.Board(fen))
                self.assertIn(TOKEN_TO_ID[legal], ids)
                self.assertNotIn(TOKEN_TO_ID[illegal], ids)

    def test_replay_alignment(self):
        game = {"game_id": "test", **make_example(
            ["e2e4", "e7e5", "g1f3", "b8c6"], "1-0")}
        rows = list(scenarios(game, 8, random.Random(1)))
        self.assertEqual([row["ply"] for row in rows], [0, 2])
        for row in rows:
            board = chess.Board(row["fen"])
            self.assertEqual(row["tokens"], board_tokens(board))
            self.assertEqual(set(row["legal_ids"]), set(legal_ids(board)))
            self.assertIn(row["target"], row["legal_ids"])

    def test_loss_and_backward(self):
        board = chess.Board()
        row = {"tokens": board_tokens(board), "legal_ids": legal_ids(board),
               "target": TOKEN_TO_ID["e2e4"]}
        tokens, labels, _ = tensor_batch([row])
        model = BoardLegalityModel(
            {"dimension": 8, "layers": 2, "max_length": 128, "dropout": 0})
        logits, moves = model(tokens)
        self.assertEqual(tuple(moves.shape), (1, len(VOCAB)))
        loss = balanced_legality_loss(logits, labels)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertGreater(model.board_embedding.weight.grad.abs().sum().item(), 0)
        all_illegal = balanced_legality_loss(torch.full_like(labels, -10), labels)
        self.assertGreater(all_illegal.item(), 4)


if __name__ == "__main__":
    unittest.main()
