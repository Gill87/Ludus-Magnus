import unittest

import chess
import chess.engine
import torch

from ludus_magnus.history_legality import joint_batch, label_game, teacher_loss
from ludus_magnus.data.prepare_stockfish_teacher import soft_targets, teacher_example
from ludus_magnus.data.prepare_data import make_example
from ludus_magnus.tokenizer import TOKEN_TO_ID, VOCAB, IGNORE


class StockfishTeacherTests(unittest.TestCase):
    def test_soft_targets_are_normalized_and_stable(self):
        probabilities = soft_targets([10000, 100, -10000])
        self.assertAlmostEqual(sum(probabilities), 1)
        self.assertGreater(probabilities[0], probabilities[1])
        self.assertGreater(probabilities[1], probabilities[2])

    def test_teacher_target_alignment_and_side_to_move_perspective(self):
        game = {"game_id": "source", **make_example(["e2e4", "e7e5", "g1f3"], "1-0")}
        board = chess.Board()
        board.push_uci("e2e4")
        infos = [
            {"pv": [chess.Move.from_uci("e7e5")], "score": chess.engine.PovScore(chess.engine.Cp(30), chess.BLACK)},
            {"pv": [chess.Move.from_uci("c7c5")], "score": chess.engine.PovScore(chess.engine.Cp(10), chess.BLACK)},
        ]
        row = teacher_example(game, 1, board, infos)
        self.assertEqual(row["input_ids"], [1, TOKEN_TO_ID["e2e4"], TOKEN_TO_ID["e7e5"]])
        self.assertEqual(row["targets"], [IGNORE, TOKEN_TO_ID["e7e5"], IGNORE])
        self.assertEqual(row["teacher"]["centipawns"], [30, 10])
        labeled = label_game(row, track_board=True, legality_both_sides=True, board_both_sides=True)
        self.assertEqual(labeled["board_targets"][1][chess.E7], chess.PAWN + 6)
        batch = joint_batch([labeled])
        self.assertEqual(batch["teacher_positions"].tolist(), [1])

    def test_sparse_teacher_loss_and_gradients(self):
        scores = torch.tensor([[[1., 2., 3.], [4., 5., 6.]]], requires_grad=True)
        positions, ids, p = torch.tensor([1]), torch.tensor([[0, 2]]), torch.tensor([[.25, .75]])
        loss = teacher_loss(scores, positions, ids, p)
        expected = -.25 * scores[0, 1].log_softmax(0)[0] - .75 * scores[0, 1].log_softmax(0)[2]
        torch.testing.assert_close(loss, expected)
        loss.backward()
        self.assertEqual(scores.grad[0, 0].abs().sum().item(), 0)
        self.assertGreater(scores.grad[0, 1, 1].item(), 0)  # non-teacher move suppressed


if __name__ == "__main__":
    unittest.main()
