import json
import threading
import unittest
from urllib.request import Request, urlopen

import chess
import torch

from ludus_magnus.legality import select_legal_move
from ludus_magnus.play import LocalServer, argument_parser, handler_for, predict
from ludus_magnus.tokenizer import TOKEN_TO_ID, VOCAB


def scores(preferred, fallback):
    result = torch.zeros(len(VOCAB))
    result[TOKEN_TO_ID[preferred]] = 10
    result[TOKEN_TO_ID[fallback]] = 9
    return result


class FixedModel:
    max_length = 512

    def __call__(self, inputs):
        return scores("e2e4", "e7e5").expand(1, inputs.shape[1], -1)


class LegalityTests(unittest.TestCase):
    def test_illegal_best_is_replaced_without_mutating_scores(self):
        logits = scores("e2e5", "e2e4")
        original = logits.clone()
        self.assertEqual(select_legal_move(logits, chess.Board()).uci(), "e2e4")
        torch.testing.assert_close(logits, original, rtol=0, atol=0)

    def test_special_tokens_can_never_be_played(self):
        logits = scores("<EOS>", "e2e4")
        self.assertEqual(select_legal_move(logits, chess.Board()).uci(), "e2e4")

    def test_check_and_castling_rules_are_enforced(self):
        positions = [
            ("4r1k1/8/8/8/8/8/8/4K3 w - - 0 1", "e1e2", "e1f1"),
            ("4kr2/8/8/8/8/8/8/4K2R w K - 0 1", "e1g1", "e1d1"),
        ]
        for fen, illegal, legal in positions:
            with self.subTest(fen=fen):
                board = chess.Board(fen)
                self.assertEqual(select_legal_move(scores(illegal, legal), board).uci(), legal)

    def test_en_passant_and_underpromotion_remain_available(self):
        for fen, move in [
            ("4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 2", "e5d6"),
            ("7k/P7/8/8/8/8/8/7K w - - 0 1", "a7a8n"),
        ]:
            with self.subTest(move=move):
                self.assertEqual(select_legal_move(scores(move, "e2e4"), chess.Board(fen)).uci(), move)

    def test_no_legal_move_returns_none(self):
        board = chess.Board("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1")
        self.assertTrue(board.is_stalemate())
        self.assertIsNone(select_legal_move(torch.zeros(len(VOCAB)), board))

    def test_ties_are_deterministic(self):
        board = chess.Board()
        expected = min(board.legal_moves, key=lambda move: TOKEN_TO_ID[move.uci()])
        self.assertEqual(select_legal_move(torch.zeros(len(VOCAB)), board), expected)

    def test_invalid_shape_or_scores_fail_closed(self):
        with self.assertRaises(ValueError):
            select_legal_move(torch.zeros(2), chess.Board())
        logits = torch.zeros(len(VOCAB))
        logits[TOKEN_TO_ID["e2e4"]] = float("nan")
        with self.assertRaises(ValueError):
            select_legal_move(logits, chess.Board())

    def test_predict_defaults_to_legal_and_preserves_raw(self):
        board = chess.Board()
        board.push_uci("e2e4")
        result = predict(FixedModel(), ["e2e4"], board)
        self.assertEqual(result["move"], "e7e5")
        self.assertEqual(result["raw_move"], "e2e4")
        self.assertTrue(result["legal"])
        self.assertFalse(result["raw_legal"])
        self.assertTrue(result["filtered"])

    def test_cli_defaults_and_explicit_raw_mode(self):
        self.assertTrue(argument_parser().parse_args([]).legal_filter)
        self.assertFalse(argument_parser().parse_args(["--raw"]).legal_filter)
        self.assertTrue(argument_parser().parse_args(["--legal-filter"]).legal_filter)

    def test_http_server_filters_by_default(self):
        server = LocalServer(("127.0.0.1", 0), handler_for(FixedModel()))
        worker = threading.Thread(target=server.serve_forever, daemon=True)
        worker.start()
        try:
            request = Request(
                f"http://127.0.0.1:{server.server_port}/api/predict",
                data=json.dumps({"moves": ["e2e4"]}).encode(),
                headers={"Content-Type": "application/json"},
            )
            with urlopen(request) as response:
                result = json.load(response)
            self.assertTrue(result["legal_filter"])
            self.assertEqual(result["move"], "e7e5")
            self.assertFalse(result["raw_legal"])
        finally:
            server.shutdown()
            server.server_close()
            worker.join()


if __name__ == "__main__":
    unittest.main()
