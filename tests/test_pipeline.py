import unittest

from ludus_magnus.data.prepare_data import collate, make_example
from ludus_magnus.tokenizer import BOS, EOS, IGNORE, PAD, decode, encode


class PipelineTests(unittest.TestCase):
    def test_round_trip_and_promotions(self):
        tokens = ["<BOS>", "e2e4", "e7e8q", "b2a1n", "<EOS>"]
        self.assertEqual(decode(encode(tokens)), tokens)

    def test_white_and_black_winner(self):
        moves = ["e2e4", "e7e5", "g1f3"]
        white = make_example(moves, "1-0")
        black = make_example(moves, "0-1")
        ids = encode(moves)
        self.assertEqual(white["input_ids"], [BOS, *ids])
        self.assertEqual(white["targets"], [ids[0], IGNORE, ids[2], IGNORE])
        self.assertEqual(black["targets"], [IGNORE, ids[1], IGNORE, IGNORE])
        self.assertNotIn(EOS, white["targets"])

    def test_padding(self):
        batch = collate([make_example(["e2e4"], "1-0"),
                         make_example(["e2e4", "e7e5"], "0-1")])
        self.assertEqual(batch["input_ids"][0][-1], PAD)
        self.assertEqual(batch["targets"][0][-1], IGNORE)
        self.assertEqual(batch["attention_mask"][0], [1, 1, 0])


if __name__ == "__main__":
    unittest.main()
