import random
import unittest

import chess
import torch

from ludus_magnus.history_legality import label_game, top_score_penalty
from ludus_magnus.data.prepare_data import make_example
from ludus_magnus.data.prepare_legality_exercises import make_exercise, king_safety_negatives


class OvernightLegalityTests(unittest.TestCase):
    def test_king_safety_negative_labels(self):
        cases = [
            ("k3r3/8/8/8/8/8/8/3K4 w - - 0 1", "king_moves_into_check", "d1e1"),
            ("k3r3/8/8/8/8/8/P7/4K3 w - - 0 1", "fails_to_escape_check", "a2a3"),
            ("k3r3/8/8/8/8/8/4R3/4K3 w - - 0 1", "exposes_own_king", "e2d2"),
        ]
        for fen, category, move in cases:
            board = chess.Board(fen)
            groups = king_safety_negatives(board)
            self.assertIn(move, groups[category])
            for tokens in groups.values():
                for token in tokens:
                    candidate = chess.Move.from_uci(token)
                    self.assertTrue(board.is_pseudo_legal(candidate))
                    self.assertFalse(board.is_legal(candidate))

    def test_ranking_gradient_and_padding(self):
        scores = torch.tensor([[5., 4., 0.]], requires_grad=True)
        ids = torch.tensor([[1, 0]])
        mask = torch.tensor([[True, False]])
        loss = top_score_penalty(scores, ids, mask, .5)
        self.assertAlmostEqual(loss.item(), 1.5)
        loss.backward()
        torch.testing.assert_close(scores.grad, torch.tensor([[1., -1., 0.]]))

    def test_margin_satisfied_has_zero_loss(self):
        scores = torch.tensor([[0., 3., 1.]], requires_grad=True)
        loss = top_score_penalty(scores, torch.tensor([[1]]), torch.tensor([[True]]), .5)
        self.assertEqual(loss.item(), 0)
        loss.backward()
        self.assertEqual(scores.grad.abs().sum().item(), 0)

    def test_exercises_are_legal_and_generated_moves_not_imitated(self):
        rng = random.Random(7)
        board = chess.Board()
        moves = []
        for _ in range(100):
            if board.is_game_over():
                break
            move = rng.choice(list(board.legal_moves))
            moves.append(move.uci())
            board.push(move)
        game = {"game_id": "source", "result": "1-0", **make_example(moves, "1-0")}
        outcome = make_exercise(game, random.Random(3))
        self.assertIsNotNone(outcome)
        exercise, stats = outcome
        prefix = exercise["prefix_plies"]
        self.assertEqual(exercise["targets"][:prefix], game["targets"][:prefix])
        self.assertTrue(all(t == -100 for t in exercise["targets"][prefix:]))
        self.assertLessEqual(len(exercise["input_ids"]), 512)
        self.assertEqual(exercise["input_ids"][:prefix + 1], game["input_ids"][:prefix + 1])
        labeled = label_game(exercise, track_board=True, legality_both_sides=True, board_both_sides=True)
        self.assertEqual(sum(bool(ids) for ids in labeled["legal_ids"]), len(exercise["input_ids"]) - 1)


if __name__ == "__main__":
    unittest.main()
