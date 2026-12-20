"""Engine-label history prefixes; no board input or held-out training positions."""

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import random
import shutil

import chess
import chess.engine

from ludus_magnus.tokenizer import BOS, IGNORE, TOKEN_TO_ID, VOCAB


def state_key(board):
    return " ".join(board.fen(en_passant="fen").split()[:4])


def position_boards(game):
    board = chess.Board()
    for position, token in enumerate(game["input_ids"]):
        if position:
            board.push_uci(VOCAB[token])
        yield position, board


def soft_targets(centipawns, temperature=150.):
    maximum = max(centipawns)
    weights = [math.exp((score - maximum) / temperature) for score in centipawns]
    return [w / sum(weights) for w in weights]


def teacher_example(game, position, board, infos):
    candidates = [info for info in infos if info.get("pv")]
    ids = [TOKEN_TO_ID[info["pv"][0].uci()] for info in candidates]
    if not ids or len(ids) != len(set(ids)):
        raise ValueError("Missing/duplicate teacher moves")
    if any(chess.Move.from_uci(VOCAB[token]) not in board.legal_moves for token in ids):
        raise ValueError("Teacher returned illegal move")
    cp = [info["score"].pov(board.turn).score(mate_score=10000) for info in candidates]
    # Append the best move as the next token, but the causal prediction at
    # position cannot see it. Only that next-move target is supervised.
    inputs = game["input_ids"][:position + 1] + [ids[0]]
    targets = [IGNORE] * len(inputs)
    targets[position] = ids[0]
    return {
        "game_id": hashlib.sha256(" ".join(VOCAB[t] for t in inputs[1:]).encode()).hexdigest(),
        "source_game_id": game["game_id"], "result": "*", "target_type": "stockfish",
        "input_ids": inputs, "targets": targets,
        "teacher": {
            "position": position, "fen": board.fen(en_passant="fen"),
            "state_key": state_key(board), "move_ids": ids, "centipawns": cp,
            "probabilities": soft_targets(cp), "soft_target_temperature_cp": 150,
            "depths": [info.get("depth") for info in candidates],
            "nodes": max(info.get("nodes", 0) for info in candidates),
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--engine", default="/opt/homebrew/bin/stockfish")
    parser.add_argument("--positions", type=int, default=20000)
    parser.add_argument("--holdout", type=int, default=500)
    parser.add_argument("--nodes", type=int, default=50000)
    args = parser.parse_args()
    if args.output.exists() or min(args.positions, args.holdout, args.nodes) < 1:
        parser.error("New output and positive counts required")
    args.output.mkdir(parents=True)
    validation = [json.loads(line) for line in (args.data / "validation.jsonl").read_text().splitlines()]
    holdout = [json.loads(line) for line in (args.data / "new_validation.jsonl").read_text().splitlines()]
    protected = {state_key(board) for game in validation + holdout for _, board in position_boards(game)}
    seen = set()
    seen_histories = set()
    stats = {
        "source": str(args.data), "positions_requested": args.positions, "seed": 20261220,
        "nodes_per_position": args.nodes, "multipv": 5, "legal_filtering_at_inference": False,
        "policy": "one engine-labeled position per distinct source game; board history is sole input",
        "exclusion": "training boards exclude every board in original and online holdout histories",
        "soft_targets": "heuristic softmax of centipawn differences, not calibrated probabilities",
    }
    with chess.engine.SimpleEngine.popen_uci(args.engine) as engine:
        engine.configure({"Threads": 1, "Hash": 64, "UCI_LimitStrength": False, "Skill Level": 20})
        stats["teacher_engine"] = engine.id
        for split, source_games, count in (
            ("train", None, args.positions), ("teacher_validation", holdout, args.holdout),
        ):
            games = (source_games if source_games is not None else
                     [json.loads(line) for line in (args.data / "train.jsonl").read_text().splitlines()])
            random.Random(20261220).shuffle(games)
            rng = random.Random(101 if split == "train" else 102)
            accepted = 0
            coverage = Counter()
            with (args.output / f"{split}.jsonl").open("x") as output:
                for game in games:
                    candidates = []
                    for ply, board in position_boards(game):
                        if ply + 1 >= len(game["input_ids"]) or ply >= 510 or board.is_game_over():
                            continue
                        if split == "train" and state_key(board) in protected:
                            continue
                        if state_key(board) in seen:
                            continue
                        if ply >= 10:
                            candidates.append(ply)
                    if not candidates:
                        continue
                    stage = accepted % 3
                    preferred = [p for p in candidates if (10 <= p < 40 if stage == 0 else
                                                         40 <= p < 80 if stage == 1 else p >= 80)]
                    position = rng.choice(preferred or candidates)
                    board = chess.Board()
                    for token in game["input_ids"][1:position + 1]:
                        board.push_uci(VOCAB[token])
                    engine.configure({"Clear Hash": None})
                    infos = engine.analyse(board, chess.engine.Limit(nodes=args.nodes), multipv=5)
                    row = teacher_example(game, position, board, infos)
                    if row["game_id"] in seen_histories:
                        continue
                    seen.add(row["teacher"]["state_key"])
                    seen_histories.add(row["game_id"])
                    output.write(json.dumps(row, separators=(",", ":")) + "\n")
                    accepted += 1
                    coverage["in_check"] += board.is_check()
                    coverage["plies_10_39" if position < 40 else "plies_40_79" if position < 80 else "plies_80_plus"] += 1
                    if accepted % 250 == 0:
                        output.flush()
                        print(f"{split}: {accepted:,}/{count:,} engine-labeled positions", flush=True)
                    if accepted == count:
                        break
            if accepted != count:
                raise ValueError(f"Insufficient unique eligible positions: {split} {accepted}/{count}")
            stats[split] = {"positions": accepted, "coverage": dict(coverage)}
    for filename in ("validation.jsonl", "new_validation.jsonl"):
        shutil.copyfile(args.data / filename, args.output / filename)
    (args.output / "stats.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(json.dumps(stats, indent=2), flush=True)


if __name__ == "__main__":
    main()
