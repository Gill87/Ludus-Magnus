"""Training-only branching histories emphasizing checks and later positions."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import shutil

import chess

from ludus_magnus.tokenizer import BOS, IGNORE, TOKEN_TO_ID, VOCAB


def king_safety_negatives(board):
    """Moves obeying piece geometry but violating own-king safety."""
    groups = {"king_moves_into_check": [], "fails_to_escape_check": [],
              "exposes_own_king": []}
    checked = board.is_check()
    for move in board.generate_pseudo_legal_moves():
        if not board.is_into_check(move):
            continue
        piece = board.piece_at(move.from_square)
        category = ("king_moves_into_check" if piece.piece_type == chess.KING
                    else "fails_to_escape_check" if checked else "exposes_own_king")
        groups[category].append(move.uci())
    return groups


def make_exercise(game, rng, max_length=512, focus="general"):
    moves = [chess.Move.from_uci(VOCAB[token]) for token in game["input_ids"][1:]]
    board = chess.Board()
    candidates = []
    for ply, move in enumerate(moves):
        if ply >= 20 and (focus == "king_safety" or board.is_check() or ply >= 60):
            candidates.append((ply, board.is_check()))
        board.push(move)
    checks = [ply for ply, check in candidates if check]
    choices = checks if checks and rng.random() < .7 else [ply for ply, _ in candidates]
    if not choices:
        return None
    prefix = rng.choice(choices)
    board = chess.Board()
    for move in moves[:prefix]:
        board.push(move)
    continuation = []
    stats = Counter()
    safety_labels = []
    for _ in range(min(16, max_length - 1 - prefix)):
        legal = list(board.legal_moves)
        if not legal or board.is_game_over():
            break
        stats["positions_in_check"] += board.is_check()
        if focus == "king_safety":
            negatives = king_safety_negatives(board)
            safety_labels.append({"ply": prefix + len(continuation), **negatives})
            for category, tokens in negatives.items():
                stats[category + "_negative_candidates"] += len(tokens)
                stats[category + "_positions"] += bool(tokens)
        checking = [m for m in legal if board.gives_check(m)]
        captures = [m for m in legal if board.is_capture(m)]
        if focus == "king_safety" and board.is_check():
            # Sample different legal response types, not just king escapes.
            responses = {"king": [], "capture": [], "block": []}
            for candidate in legal:
                kind = ("king" if board.piece_type_at(candidate.from_square) == chess.KING
                        else "capture" if board.is_capture(candidate) else "block")
                responses[kind].append(candidate)
            pool = rng.choice([group for group in responses.values() if group])
        else:
            pool = checking if checking and rng.random() < (.9 if focus == "king_safety" else .7) else captures if captures and rng.random() < .5 else legal
        move = rng.choice(pool)
        continuation.append(move)
        stats["captures"] += board.is_capture(move)
        board.push(move)
    if not continuation or (focus == "king_safety" and not any(
            stats[category + "_positions"] for category in (
                "king_moves_into_check", "fails_to_escape_check", "exposes_own_king"))):
        return None
    tokens = [move.uci() for move in moves[:prefix] + continuation]
    key = hashlib.sha256(" ".join(tokens).encode()).hexdigest()
    # Only expert moves from the recorded prefix receive imitation targets.
    # Generated branch moves have no expert/winner-quality claim.
    row = {
        "game_id": key, "source_game_id": game["game_id"],
        "source": "legal continuation from training game only",
        "result": "*", "source_result": game["result"], "synthetic": True,
        "prefix_plies": prefix, "generated_plies": len(continuation),
        "focus": focus,
        "input_ids": [BOS] + [TOKEN_TO_ID[token] for token in tokens],
        "targets": game["targets"][:prefix] + [IGNORE] * (len(continuation) + 1),
    }
    if focus == "king_safety":
        row["king_safety_negatives"] = safety_labels
    return row, stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fraction", type=float, default=.1)
    parser.add_argument("--focus", choices=("general", "king_safety"), default="general")
    args = parser.parse_args()
    if args.output.exists() or not 0 < args.fraction <= 1:
        parser.error("Choose new output and fraction in (0,1]")
    games = [json.loads(line) for line in (args.data / "train.jsonl").read_text().splitlines()]
    excluded = {g["game_id"] for g in games}
    for name in ("validation.jsonl", "new_validation.jsonl"):
        if (args.data / name).exists():
            excluded.update(json.loads(line)["game_id"] for line in (args.data / name).read_text().splitlines())
    rng = random.Random(20261220)
    order = list(range(len(games)))
    rng.shuffle(order)
    replacements = {}
    stats = Counter()
    target = max(1, round(len(games) * args.fraction))
    for index in order:
        outcome = make_exercise(games[index], rng, focus=args.focus)
        if outcome is None:
            continue
        row, counts = outcome
        if row["game_id"] in excluded:
            continue
        excluded.add(row["game_id"])
        replacements[index] = row
        stats.update(counts)
        stats["generated_plies"] += row["generated_plies"]
        if len(replacements) >= target:
            break
    args.output.mkdir(parents=True)
    with (args.output / "train.jsonl").open("x") as output:
        for index, game in enumerate(games):
            output.write(json.dumps(replacements.get(index, game), separators=(",", ":")) + "\n")
    for name in ("validation.jsonl", "new_validation.jsonl"):
        if (args.data / name).exists():
            shutil.copyfile(args.data / name, args.output / name)
    report = {"training_games": len(games), "replaced_with_exercises": len(replacements),
              "focus": args.focus,
              "seed": 20261220, "counts": dict(stats),
              "expert_targets": "recorded winner moves in prefix only; generated moves ignored",
              "source_policy": "training histories only; no validation histories used to generate examples",
              "budget": "same game count and optimizer steps; token counts differ",
              "original_training_tokens": sum(len(g["input_ids"]) for g in games),
              "curriculum_training_tokens": sum(len(replacements.get(i, g)["input_ids"]) for i, g in enumerate(games))}
    (args.output / "stats.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
