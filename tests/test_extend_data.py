import json
from pathlib import Path
import tempfile
import unittest

from ludus_magnus.data.extend_data import extend


def write(path, ids):
    path.write_text("".join(json.dumps({"game_id": game_id}) + "\n" for game_id in ids))


class ExtendTests(unittest.TestCase):
    def test_preserves_validation_and_deduplicates_all_splits(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory) / "base"
            extra = Path(directory) / "extra"
            base.mkdir()
            extra.mkdir()
            write(base / "train.jsonl", ["train"])
            write(base / "validation.jsonl", ["heldout"])
            write(extra / "train.jsonl", ["heldout", "new"])
            write(extra / "validation.jsonl", ["train", "new", "newer"])
            train, validation, added, duplicates = extend(base, extra)
            self.assertEqual([g["game_id"] for g in validation], ["heldout"])
            self.assertEqual([g["game_id"] for g in train], ["train"])
            self.assertEqual([g["game_id"] for g in added], ["new", "newer"])
            self.assertEqual(duplicates, 3)


if __name__ == "__main__":
    unittest.main()
