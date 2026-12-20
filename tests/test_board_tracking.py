from pathlib import Path
import tempfile
import unittest

import chess
import torch

from ludus_magnus.board_tracking import board_loss, board_target, evaluate_board
from ludus_magnus.history_legality import joint_batch, label_game
from ludus_magnus.model import ChessTransformer
from ludus_magnus.data.prepare_data import make_example
from ludus_magnus.training.train import load_training_checkpoint, save_training_checkpoint


class BoardTrackingTests(unittest.TestCase):
    def test_both_sides_board_targets_and_changed_squares(self):
        game = make_example(["e2e4", "d7d5", "e4d5", "d8d5"], "1-0")
        labeled = label_game(game, track_board=True, legality_both_sides=True, board_both_sides=True)
        batch = joint_batch([labeled])
        self.assertEqual(batch["board_positions"].tolist(), [[True, True, True, True, False]])
        self.assertEqual(batch["board_targets"].shape, (4, 70))
        self.assertEqual(batch["board_changed"][0].sum().item(), 0)
        self.assertEqual(batch["board_changed"][1].nonzero().flatten().tolist(), [chess.E2, chess.E4])
        self.assertEqual(batch["board_changed"][3].nonzero().flatten().tolist(), [chess.E4, chess.D5])
        self.assertEqual(labeled["targets"], game["targets"])

    def test_special_move_changed_squares(self):
        # En passant changes three squares, castling four.
        moves = ["e2e4", "a7a6", "e4e5", "d7d5", "e5d6", "e7e6"]
        game = label_game(make_example(moves, "1-0"), track_board=True,
                          legality_both_sides=True, board_both_sides=True)
        self.assertEqual(sum(game["board_changed"][5]), 3)
        moves = ["g1f3", "g8f6", "g2g3", "g7g6", "f1g2", "f8g7", "e1g1", "e8g8"]
        game = label_game(make_example(moves, "1-0"), track_board=True,
                          legality_both_sides=True, board_both_sides=True)
        self.assertEqual(sum(game["board_changed"][7]), 4)

    def test_readout_only_step_freezes_weights_and_old_optimizer_state(self):
        model = ChessTransformer(dimension=8, layers=1, max_length=16,
                                 dropout=.1, board_tracking=True)
        optimizer = torch.optim.AdamW(model.parameters(), lr=.0001)
        inputs = torch.tensor([[1, 10, 20]])
        model(inputs).square().mean().backward()
        optimizer.step()
        original = {k: v.detach().clone() for k, v in model.state_dict().items()}
        old_step = optimizer.state[model.token_embedding.weight]["step"].clone()
        model.requires_grad_(False)
        model.board_heads.requires_grad_(True)
        model.eval()
        optimizer.zero_grad(set_to_none=True)
        targets = torch.tensor([list(board_target(chess.Board()))])
        loss = board_loss(model, model.hidden_states(inputs)[:, -1], targets,
                          torch.ones(1, 64, dtype=torch.bool), 2.)
        loss.backward()
        optimizer.step()
        for name, value in model.state_dict().items():
            if not name.startswith("board_heads."):
                torch.testing.assert_close(value, original[name], rtol=0, atol=0)
        torch.testing.assert_close(optimizer.state[model.token_embedding.weight]["step"], old_step)
        self.assertFalse(torch.equal(model.board_heads["pieces"].weight, original["board_heads.pieces.weight"]))

    def test_readouts_leave_move_predictions_identical(self):
        model = ChessTransformer(dimension=8, layers=1, max_length=16, dropout=0)
        inputs = torch.tensor([[1, 20, 30]])
        model.eval()
        before = model(inputs).detach().clone()
        model.enable_board_tracking()
        torch.testing.assert_close(before, model(inputs), rtol=0, atol=0)
        scores, hidden = model(inputs, return_hidden=True)
        torch.testing.assert_close(before, scores, rtol=0, atol=0)
        self.assertEqual(tuple(hidden.shape), (1, 3, 8))

    def test_labels_follow_history_not_target(self):
        game = make_example(["e2e4", "e7e5", "g1f3"], "1-0")
        labeled = label_game(game, track_board=True)
        self.assertEqual(labeled["input_ids"], game["input_ids"])
        self.assertEqual(labeled["board_targets"][0], board_target(chess.Board()))
        board = chess.Board()
        board.push_uci("e2e4")
        board.push_uci("e7e5")
        self.assertEqual(labeled["board_targets"][2], board_target(board))
        # Target g1f3 has NOT happened yet.
        self.assertEqual(labeled["board_targets"][2][chess.G1], chess.KNIGHT)
        self.assertEqual(labeled["board_targets"][2][chess.F3], 0)
        batch = joint_batch([labeled])
        self.assertEqual(tuple(batch["board_targets"].shape), (2, 70))

    def test_state_encoding(self):
        board = chess.Board()
        target = board_target(board)
        self.assertEqual(list(target[64:]), [1, 1, 1, 1, 1, 64])
        board.push_uci("e2e4")
        self.assertEqual(list(board_target(board)[64:]), [0, 1, 1, 1, 1, chess.E3])
        board = chess.Board("4k3/8/8/8/8/8/8/R3K2R w KQ - 0 1")
        board.push_uci("e1g1")
        target = board_target(board)
        self.assertEqual(list(target[65:69]), [0, 0, 0, 0])
        self.assertEqual(target[chess.G1], chess.KING)
        self.assertEqual(target[chess.F1], chess.ROOK)

    def test_auxiliary_loss_updates_shared_layers_and_optimizer_resumes(self):
        config = {"dimension": 8, "layers": 1, "max_length": 16, "dropout": 0}
        model = ChessTransformer(**config)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.0001)
        inputs = torch.tensor([[1, 20]])
        model(inputs).square().mean().backward()
        optimizer.step()
        old_parameter = model.token_embedding.weight
        old_step = optimizer.state[old_parameter]["step"].clone()
        old_moment = optimizer.state[old_parameter]["exp_avg"].clone()
        model.enable_board_tracking()
        optimizer.param_groups[0]["params"].extend(model.board_heads.parameters())
        torch.testing.assert_close(optimizer.state[old_parameter]["exp_avg"], old_moment)
        optimizer.zero_grad(set_to_none=True)
        targets = torch.tensor([list(board_target(chess.Board()))])
        hidden = model.hidden_states(inputs)[:, -1]
        loss = board_loss(model, hidden, targets)
        loss.backward()
        self.assertGreater(model.blocks[0].attention.query.weight.grad.abs().sum().item(), 0)
        self.assertGreater(model.board_heads["pieces"].weight.grad.abs().sum().item(), 0)
        optimizer.step()
        torch.testing.assert_close(optimizer.state[old_parameter]["step"], old_step + 1)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "tracking.pt"
            save_training_checkpoint(path, model, optimizer,
                                     {**config, "board_tracking": True}, 2, 1, {})
            restored, resumed, _ = load_training_checkpoint(path, "cpu", 0.1)
            torch.testing.assert_close(model(inputs), restored(inputs), rtol=0, atol=0)
            self.assertEqual(len(resumed.state), len(optimizer.state))

    def test_board_evaluation_counts_only_winner_positions(self):
        model = ChessTransformer(dimension=8, layers=1, max_length=16, dropout=0,
                                 board_tracking=True)
        game = label_game(make_example(["e2e4", "e7e5", "g1f3"], "1-0"),
                          track_board=True)
        metrics = evaluate_board(model, [game], 1, "cpu")
        self.assertEqual(metrics["positions"], 2)
        self.assertEqual(metrics["occupied_total"], 64)
        for key in ("square_accuracy", "occupied_square_accuracy", "exact_board_accuracy"):
            self.assertGreaterEqual(metrics[key], 0)
            self.assertLessEqual(metrics[key], 1)


if __name__ == "__main__":
    unittest.main()
