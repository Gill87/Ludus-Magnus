"""Independently replay and check every prepared game; never modify the data."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import chess

from ludus_magnus.tokenizer import BOS, IGNORE, VOCAB


def check_game(game):
    """Derive expected labels from legal board replay, not make_example()."""
    ids, targets = game["input_ids"], game["targets"]
    if len(ids) < 2 or len(ids) != len(targets) or ids[0] != BOS:
        raise ValueError("Invalid lengths or missing BOS")
    if any(type(i) is not int or not 0 <= i < len(VOCAB) for i in ids):
        raise ValueError("Invalid input token ID")
    if any(type(t) is not int for t in targets):
        raise ValueError("Non-integer target")
    result = game["result"]
    if result not in ("1-0", "0-1"):
        raise ValueError("Not a decisive game")
    winner = chess.WHITE if result == "1-0" else chess.BLACK
    board = chess.Board()
    moves = []
    supervised = 0
    for position, token_id in enumerate(ids[1:]):
        # At output position i, the input prefix ends just BEFORE move i.
        move = chess.Move.from_uci(VOCAB[token_id])
        if move not in board.legal_moves:
            raise ValueError(f"Illegal recorded move at ply {position + 1}: {move}")
        expected = token_id if board.turn == winner else IGNORE
        if targets[position] != expected:
            raise ValueError(f"Target alignment/winner mask mismatch at position {position}")
        supervised += expected != IGNORE
        moves.append(move.uci())
        board.push(move)
    if targets[-1] != IGNORE:
        raise ValueError("Final position must have an ignored EOS target")
    digest = hashlib.sha256(" ".join(moves).encode()).hexdigest()
    if game["game_id"] != digest:
        raise ValueError("Game ID does not match independently reconstructed moves")
    # Resignation/time losses need not have a terminal board; terminal outcomes,
    # when determined by automatic rules, should still agree with the PGN result.
    outcome = board.outcome()
    return tuple(ids[1:]), supervised, {
        "result": result, "moves": len(moves), "source": game.get("source"),
        "terminal_result_mismatch": bool(outcome and outcome.result() != result),
        "board_result": outcome.result() if outcome else None,
        "termination": outcome.termination.name if outcome else None,
    }


def audit_split(path):
    stats = Counter()
    sequences, sources = set(), set()
    errors = []
    result_mismatches = []
    with path.open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, 1):
            if not line.strip():
                continue
            stats["records"] += 1
            try:
                game = json.loads(line)
                sequence, count, info = check_game(game)
                stats["winner_targets"] += count
                stats["moves"] += info["moves"]
                stats["over_context_512"] += len(sequence) + 1 > 512
                stats["terminal_result_mismatches"] += info["terminal_result_mismatch"]
                if info["terminal_result_mismatch"] and len(result_mismatches) < 10:
                    result_mismatches.append({
                        "line": line_number, "game_id": game["game_id"],
                        "source": info["source"], "recorded_result": info["result"],
                        "board_result": info["board_result"], "termination": info["termination"],
                    })
                stats[info["result"]] += 1
                stats["duplicate_sequences"] += sequence in sequences
                sequences.add(sequence)
                url = info["source"]
                if isinstance(url, str) and url.startswith("https://lichess.org/"):
                    sources.add(url)
            except (ValueError, KeyError, TypeError, IndexError) as error:
                stats["invalid_records"] += 1
                if len(errors) < 10:
                    errors.append({"line": line_number, "error": str(error)})
    return dict(stats), sequences, sources, errors, result_mismatches


def audit_dataset(directory, baseline):
    train, train_sequences, train_sources, train_errors, train_mismatches = audit_split(directory / "train.jsonl")
    val, val_sequences, val_sources, val_errors, val_mismatches = audit_split(directory / "validation.jsonl")
    sequence_overlap = len(train_sequences & val_sequences)
    source_overlap = len(train_sources & val_sources)
    unchanged = (directory / "validation.jsonl").read_bytes() == (baseline / "validation.jsonl").read_bytes()
    # Shared opening histories are expected in random game-level splits.
    prefixes = {length: {s[:length] for s in train_sequences if len(s) >= length}
                for length in (10, 20, 40)}
    shared_openings = {
        str(length): sum(len(s) >= length and s[:length] in histories for s in val_sequences)
        for length, histories in prefixes.items()
    }
    passed = (
        train.get("records", 0) > 0 and val.get("records", 0) > 0
        and not any(stats.get(key, 0) for stats in (train, val)
                    for key in ("invalid_records", "duplicate_sequences", "terminal_result_mismatches"))
        and not sequence_overlap and not source_overlap and unchanged
    )
    return {
        "data": str(directory), "passed": passed,
        "training": train, "validation": val,
        "identical_full_sequences_across_splits": sequence_overlap,
        "identical_lichess_source_urls_across_splits": source_overlap,
        "validation_byte_identical_to_baseline": unchanged,
        "validation_games_with_training_prefix_by_plies": shared_openings,
        "error_examples": {"training": train_errors, "validation": val_errors},
        "terminal_result_mismatch_examples": {"training": train_mismatches, "validation": val_mismatches},
        "scope": [
            "Checks every saved input, target, and recorded move; not model playing strength.",
            "Shared openings are not full-game duplicates; validation is not opening-disjoint.",
            "Prepared records lack GM title tags and original PGN text: cannot independently reverify source titles or extraction against raw PGN.",
            "Identical source URLs and move sequences are checked; differently recorded versions of the same real-world game may escape detection.",
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/prepared_extended_2023_2026"))
    parser.add_argument("--baseline", type=Path, default=Path("data/prepared_2024_2025"))
    parser.add_argument("--report", type=Path, help="optional new JSON report")
    args = parser.parse_args()
    report = audit_dataset(args.data, args.baseline)
    text = json.dumps(report, indent=2) + "\n"
    print(text, flush=True)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        with args.report.open("x", encoding="utf-8") as output:
            output.write(text)
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
