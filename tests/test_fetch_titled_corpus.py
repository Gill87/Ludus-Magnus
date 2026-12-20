import io
import unittest

import chess.pgn

from ludus_magnus.data.fetch_titled_corpus import eligible_example, validate_collection_settings
from ludus_magnus.tokenizer import IGNORE, TOKEN_TO_ID


def game(result="1-0", white="GM", black=None):
    headers = f'[Result "{result}"]\n[WhiteTitle "{white}"]\n'
    if black:
        headers += f'[BlackTitle "{black}"]\n'
    return chess.pgn.read_game(io.StringIO(headers + f'\n1. e4 e5 2. Nf3 Nc6 {result}\n'))


class TitledCorpusTests(unittest.TestCase):
    def test_target_can_change_without_changing_dataset_policy(self):
        previous = {"target": 1_000_000, "page_size": 10000, "validation_hash": "original"}
        validate_collection_settings(previous, {**previous, "target": 100_000})
        with self.assertRaises(ValueError):
            validate_collection_settings(previous, {**previous, "validation_hash": "different"})

    def test_winner_title_and_winner_only_targets(self):
        row, error = eligible_example(game(), "https://lichess.org/api/test")
        self.assertIsNone(error)
        self.assertEqual(row["winner_title"], "GM")
        self.assertEqual(row["targets"][:4], [
            TOKEN_TO_ID["e2e4"], IGNORE, TOKEN_TO_ID["g1f3"], IGNORE])
        self.assertIsNone(row["black_title"])

    def test_losing_title_not_sufficient(self):
        row, error = eligible_example(game(result="0-1"), "test")
        self.assertIsNone(row)
        self.assertEqual(error, "winner_not_gm_im")
        row, error = eligible_example(game(result="0-1", black="IM"), "test")
        self.assertIsNone(error)
        self.assertEqual(row["winner_title"], "IM")
        self.assertEqual(row["targets"][0], IGNORE)
        self.assertEqual(row["targets"][1], TOKEN_TO_ID["e7e5"])

    def test_draws_and_over_context_excluded(self):
        self.assertEqual(eligible_example(game(result="1/2-1/2"), "test")[1], "non_decisive")
        self.assertEqual(eligible_example(game(), "test", max_length=3)[1], "empty_or_over_context")


if __name__ == "__main__":
    unittest.main()
