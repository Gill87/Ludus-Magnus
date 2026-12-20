import unittest

import chess
import torch

from ludus_magnus.history_legality import joint_batch, joint_loss, label_game
from ludus_magnus.model import ChessTransformer
from ludus_magnus.data.prepare_data import make_example
from ludus_magnus.tokenizer import IGNORE, TOKEN_TO_ID, VOCAB


class HistoryLegalityTests(unittest.TestCase):
    def test_both_sides_legality_without_imitation_of_loser(self):
        game = make_example(["e2e4", "e7e5", "g1f3", "b8c6"], "1-0")
        labeled = label_game(game, legality_both_sides=True)
        self.assertEqual(labeled["targets"], game["targets"])
        self.assertEqual(labeled["targets"][1], IGNORE)
        self.assertTrue(labeled["legal_ids"][1])
        self.assertEqual(labeled["legal_ids"][-1], [])
        batch = joint_batch([labeled])
        self.assertEqual(batch["legality_positions"].sum().item(), 4)
        self.assertEqual((batch["targets"] != IGNORE).sum().item(), 2)
        scores = torch.zeros(1, 5, len(VOCAB), requires_grad=True)
        _, gm, penalty = joint_loss(scores, batch["targets"], batch["legal_ids"],
                                   batch["legal_mask"], 1, batch["legality_positions"])
        gm.backward(retain_graph=True)
        self.assertEqual(scores.grad[0, 1].abs().sum().item(), 0)
        scores.grad.zero_()
        penalty.backward()
        self.assertGreater(scores.grad[0, 1].abs().sum().item(), 0)
        self.assertEqual(scores.grad[0, -1].abs().sum().item(), 0)

    def test_both_sides_masks_padding_and_terminal_position(self):
        games = [
            label_game(make_example(moves, result), legality_both_sides=True)
            for moves, result in (
                (["f2f3", "e7e5", "g2g4", "d8h4"], "0-1"),
                (["e2e4", "e7e5"], "1-0"),
            )
        ]
        batch = joint_batch(games)
        self.assertEqual(batch["legality_positions"].tolist(), [
            [True, True, True, True, False], [True, True, False, False, False]])

    def test_alignment_and_unmodified_inputs(self):
        game = make_example(["e2e4", "e7e5", "g1f3", "b8c6"], "0-1")
        labeled = label_game(game)
        self.assertEqual(labeled["input_ids"], game["input_ids"])
        self.assertEqual(labeled["targets"], game["targets"])
        board = chess.Board()
        for pos, (token, target) in enumerate(zip(game["input_ids"], game["targets"])):
            if pos:
                board.push_uci(VOCAB[token])
            expected = {TOKEN_TO_ID[m.uci()] for m in board.legal_moves} if target != IGNORE else set()
            self.assertEqual(set(labeled["legal_ids"][pos]), expected)

    def test_loss_is_negative_log_legal_mass(self):
        scores = torch.tensor([[[1., 2., 3., 4.]]], requires_grad=True)
        targets = torch.tensor([[2]])
        ids, mask = torch.tensor([[1, 2]]), torch.tensor([[True, True]])
        joint, gm, penalty = joint_loss(scores, targets, ids, mask, 1.)
        expected = -scores.softmax(-1)[0, 0, [1, 2]].sum().log()
        torch.testing.assert_close(penalty, expected)
        torch.testing.assert_close(joint, gm + expected)
        penalty.backward()
        self.assertGreater(scores.grad[0, 0, 0].item(), 0)
        self.assertGreater(scores.grad[0, 0, 3].item(), 0)
        self.assertLess(scores.grad[0, 0, 1].item(), 0)
        self.assertLess(scores.grad[0, 0, 2].item(), 0)

    def test_padding_ignored_and_gm_recovered_at_zero_weight(self):
        games = [label_game(make_example(moves, result)) for moves, result in (
            (["e2e4", "e7e5", "g1f3"], "1-0"), (["d2d4", "d7d5"], "0-1"))]
        batch = joint_batch(games)
        model = ChessTransformer(dimension=8, layers=1, max_length=16, dropout=0)
        before = {k: p.shape for k, p in model.named_parameters()}
        scores = model(batch["input_ids"], batch["attention_mask"])
        total, gm, penalty = joint_loss(scores, batch["targets"], batch["legal_ids"],
                                       batch["legal_mask"], 0)
        expected = torch.nn.functional.cross_entropy(
            scores.reshape(-1, len(VOCAB)), batch["targets"].flatten(), ignore_index=IGNORE)
        torch.testing.assert_close(total, expected)
        torch.testing.assert_close(gm, expected)
        self.assertTrue(torch.isfinite(penalty))
        (gm + penalty).backward()
        self.assertGreater(model.blocks[0].attention.query.weight.grad.abs().sum().item(), 0)
        self.assertEqual(before, {k: p.shape for k, p in model.named_parameters()})

    def test_illegal_history_rejected(self):
        game = make_example(["e2e5", "e7e5"], "0-1")
        with self.assertRaises(ValueError):
            label_game(game)


if __name__ == "__main__":
    unittest.main()
