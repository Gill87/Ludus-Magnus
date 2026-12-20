"""Add prepared games to a training set while preserving its validation set."""

import argparse
import json
from pathlib import Path
import shutil

from ludus_magnus.tokenizer import IGNORE


def read_games(path):
    with path.open(encoding="utf-8") as source:
        return [json.loads(line) for line in source if line.strip()]


def extend(base, extra):
    train = read_games(base / "train.jsonl")
    validation = read_games(base / "validation.jsonl")
    original_ids = [game["game_id"] for game in train + validation]
    if len(original_ids) != len(set(original_ids)):
        raise ValueError("Base training and validation games must be unique")
    seen = set(original_ids)
    added = []
    duplicates = 0
    for name in ("train.jsonl", "validation.jsonl"):
        for game in read_games(extra / name):
            if game["game_id"] in seen:
                duplicates += 1
                continue
            seen.add(game["game_id"])
            added.append(game)
    return train, validation, added, duplicates


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--extra", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output directory already exists; choose a new one")
    train, validation, added, duplicates = extend(args.base, args.extra)
    args.output.mkdir(parents=True)
    with (args.output / "train.jsonl").open("x", encoding="utf-8") as output:
        for game in train + added:
            output.write(json.dumps(game, separators=(",", ":")) + "\n")
    shutil.copyfile(args.base / "validation.jsonl", args.output / "validation.jsonl")
    stats = {
        "base": str(args.base), "extra": str(args.extra),
        "base_train_games": len(train), "added_games": len(added),
        "duplicates_excluded": duplicates, "train_games": len(train) + len(added),
        "train_winner_targets": sum(sum(t != IGNORE for t in game["targets"]) for game in train + added),
        "validation_games": len(validation),
        "validation_winner_targets": sum(sum(t != IGNORE for t in game["targets"]) for game in validation),
        "validation_note": "Identical to base validation set; extra games used only for training.",
    }
    (args.output / "stats.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
