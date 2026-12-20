"""Replay existing split GM games; label sampled winner positions with python-chess."""

import argparse
import hashlib
import json
from pathlib import Path
import random

import chess

from ludus_magnus.board_legality import board_tokens, legal_ids
from ludus_magnus.tokenizer import IGNORE, VOCAB


def scenarios(game, per_game, rng):
    board = chess.Board()
    eligible = [i for i, target in enumerate(game["targets"]) if target != IGNORE]
    selected = set(rng.sample(eligible, min(per_game, len(eligible))))
    for ply, target in enumerate(game["targets"]):
        if ply in selected:
            legal = legal_ids(board)
            if target not in legal:
                raise ValueError("Recorded winner move is illegal")
            tokens = board_tokens(board)
            yield {
                "key": hashlib.sha256(bytes(tokens)).hexdigest(),
                "game_id": game["game_id"], "ply": ply,
                "fen": board.fen(en_passant="fen"), "tokens": tokens,
                "legal_ids": legal, "target": target,
            }
        if ply + 1 < len(game["input_ids"]):
            board.push_uci(VOCAB[game["input_ids"][ply + 1]])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--per-game", type=int, default=8)
    parser.add_argument("--seed", type=int, default=314)
    args = parser.parse_args()
    if args.output.exists() or args.per_game < 1:
        parser.error("Choose a new output directory and positive per-game count")
    games = {}
    for split in ("train", "validation"):
        games[split] = [json.loads(line) for line in
                        (args.source / f"{split}.jsonl").read_text().splitlines()]
    if {g["game_id"] for g in games["train"]} & {g["game_id"] for g in games["validation"]}:
        raise ValueError("Source game split overlaps")
    args.output.mkdir(parents=True)
    seen = set()
    stats = {"source": str(args.source), "seed": args.seed,
             "per_game": args.per_game, "labeler": chess.__version__,
             "validation_scope": "sampled winner positions, unique board states"}
    # Validation takes precedence: exclude matching board states from training,
    # even if they arose via a different move order.
    for split in ("validation", "train"):
        rng = random.Random(args.seed)
        count = duplicates = 0
        with (args.output / f"{split}.jsonl").open("x") as output:
            for game in games[split]:
                for row in scenarios(game, args.per_game, rng):
                    if row["key"] in seen:
                        duplicates += 1
                        continue
                    seen.add(row["key"])
                    output.write(json.dumps(row, separators=(",", ":")) + "\n")
                    count += 1
        stats[split] = {"positions": count, "duplicate_states_excluded": duplicates,
                        "source_games": len(games[split])}
        print(f"{split}: {count} positions; excluded {duplicates} duplicate states", flush=True)
    (args.output / "stats.json").write_text(json.dumps(stats, indent=2) + "\n")


if __name__ == "__main__":
    main()
