"""Exclude terminal-result conflicts from training without changing validation."""

import argparse
import json
from pathlib import Path
import shutil

from ludus_magnus.data.audit_data import check_game
from ludus_magnus.tokenizer import IGNORE


def clean_dataset(source, output):
    if output.exists():
        raise ValueError("Output already exists; use a new directory")
    kept, excluded = [], []
    with (source / "train.jsonl").open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            game = json.loads(line)
            _, _, info = check_game(game)
            if info["terminal_result_mismatch"]:
                excluded.append({"line": line_number, "game_id": game["game_id"],
                                 "source": info["source"], "recorded_result": info["result"],
                                 "board_result": info["board_result"],
                                 "termination": info["termination"]})
            else:
                kept.append(game)
    with (source / "validation.jsonl").open(encoding="utf-8") as stream:
        validation = [json.loads(line) for line in stream if line.strip()]
    for game in validation:
        if check_game(game)[2]["terminal_result_mismatch"]:
            raise ValueError("Validation has result conflicts; review without silently altering the holdout")
    output.mkdir(parents=True)
    with (output / "train.jsonl").open("x", encoding="utf-8") as stream:
        for game in kept:
            stream.write(json.dumps(game, separators=(",", ":")) + "\n")
    shutil.copyfile(source / "validation.jsonl", output / "validation.jsonl")
    stats = {
        "source_dataset": str(source), "train_games": len(kept),
        "train_winner_targets": sum(sum(t != IGNORE for t in g["targets"]) for g in kept),
        "validation_games": len(validation),
        "validation_winner_targets": sum(sum(t != IGNORE for t in g["targets"]) for g in validation),
        "excluded_count": len(excluded), "excluded": excluded,
        "validation_note": "Copied byte-for-byte from the source dataset.",
    }
    (output / "stats.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(clean_dataset(args.source, args.output), indent=2))


if __name__ == "__main__":
    main()
