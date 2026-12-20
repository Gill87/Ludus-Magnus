"""Filter GM games from a PGN stream and prepare winner-only training targets."""

import argparse
import hashlib
import json
from pathlib import Path
import random
import sys

import chess
import chess.pgn

from ludus_magnus.tokenizer import BOS, EOS, IGNORE, PAD, encode


def result_matches_board(board, result):
    """Allow resignation/time wins, but reject contradictory terminal results."""
    outcome = board.outcome()
    return outcome is None or outcome.result() == result


def make_example(moves, result):
    """Keep every move in context, but only score moves played by the winner."""
    if result not in ("1-0", "0-1"):
        raise ValueError("A decisive result is required")
    ids = [BOS, *encode(moves), EOS]
    winner_parity = 0 if result == "1-0" else 1
    targets = [
        token if i % 2 == winner_parity else IGNORE
        for i, token in enumerate(ids[1:-1])
    ]
    # EOS is not a winner move; do not train the model to predict it.
    targets.append(IGNORE)
    return {"input_ids": ids[:-1], "targets": targets}


def collate(examples):
    """Pad a batch; -100 targets are ignored by PyTorch cross entropy."""
    if not examples:
        raise ValueError("Cannot batch zero examples")
    length = max(len(example["input_ids"]) for example in examples)
    return {
        "input_ids": [x["input_ids"] + [PAD] * (length - len(x["input_ids"])) for x in examples],
        "targets": [x["targets"] + [IGNORE] * (length - len(x["targets"])) for x in examples],
        "attention_mask": [[1] * len(x["input_ids"]) + [0] * (length - len(x["input_ids"])) for x in examples],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="new output directory")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--source", default="unspecified", help="source URL or description")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output directory already exists; choose a new one")

    games, seen = [], set()
    stats = {"read": 0, "non_gm": 0, "non_decisive": 0, "unsupported": 0,
             "duplicates": 0, "result_conflicts": 0}
    while game := chess.pgn.read_game(sys.stdin):
        stats["read"] += 1
        h = game.headers
        if h.get("WhiteTitle") != "GM" or h.get("BlackTitle") != "GM":
            stats["non_gm"] += 1
            continue
        if h.get("Result") not in ("1-0", "0-1"):
            stats["non_decisive"] += 1
            continue
        if game.errors or h.get("FEN") or h.get("Variant", "Standard") not in ("Standard", "Chess"):
            stats["unsupported"] += 1
            continue
        moves = [move.uci() for move in game.mainline_moves()]
        if not moves:
            stats["unsupported"] += 1
            continue
        if not result_matches_board(game.end().board(), h["Result"]):
            stats["result_conflicts"] += 1
            continue
        # Identical full move sequences have identical targets: keep just one.
        key = hashlib.sha256(" ".join(moves).encode()).hexdigest()
        if key in seen:
            stats["duplicates"] += 1
            continue
        seen.add(key)
        games.append({"game_id": key, "white": h.get("White"), "black": h.get("Black"),
                      "result": h["Result"], "source": h.get("GameURL", h.get("Site")),
                      "white_title": h["WhiteTitle"], "black_title": h["BlackTitle"],
                      **make_example(moves, h["Result"])})

    if len(games) < 2:
        raise ValueError("Need at least two eligible games to create a game-level split")
    random.Random(args.seed).shuffle(games)
    val_size = max(1, round(len(games) * 0.1))
    args.output.mkdir(parents=True)
    for name, split in (("train", games[val_size:]), ("validation", games[:val_size])):
        with (args.output / f"{name}.jsonl").open("x", encoding="utf-8") as out:
            for game in split:
                out.write(json.dumps(game, separators=(",", ":")) + "\n")
        stats[name + "_games"] = len(split)
        stats[name + "_winner_targets"] = sum(sum(t != IGNORE for t in g["targets"]) for g in split)
    stats["seed"] = args.seed
    stats["source"] = args.source
    (args.output / "stats.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
