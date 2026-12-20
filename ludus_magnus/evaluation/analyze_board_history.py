"""Measure board readout accuracy alongside legality by history length."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

import chess
import torch
from torch.utils.data import DataLoader

from ludus_magnus.evaluation.analyze_illegal_moves import ply_bucket
from ludus_magnus.board_tracking import board_target
from ludus_magnus.play import load_model
from ludus_magnus.tokenizer import IGNORE, VOCAB
from ludus_magnus.training.train import load_games, tensor_batch


def add_position(counts, predicted, target, legal, exact_move):
    same = [a == b for a, b in zip(predicted, target)]
    occupied = [piece != 0 for piece in target]
    exact = all(same)
    counts["positions"] += 1
    counts["legal"] += int(legal)
    counts["correct_moves"] += int(exact_move)
    counts["squares_correct"] += sum(same)
    counts["occupied_total"] += sum(occupied)
    counts["occupied_correct"] += sum(s and o for s, o in zip(same, occupied))
    counts["exact_boards"] += exact
    condition = "board_exact" if exact else "board_inexact"
    counts[condition + "_positions"] += 1
    counts[condition + "_legal"] += int(legal)
    outcome = "legal_move" if legal else "illegal_move"
    counts[outcome + "_positions"] += 1
    counts[outcome + "_square_errors"] += 64 - sum(same)


def summarize(counts):
    n = counts["positions"]
    return {
        **counts,
        "square_accuracy": counts["squares_correct"] / (64 * n),
        "occupied_square_accuracy": counts["occupied_correct"] / max(counts["occupied_total"], 1),
        "exact_board_accuracy": counts["exact_boards"] / n,
        "raw_legality": counts["legal"] / n,
        "exact_move_accuracy": counts["correct_moves"] / n,
        "mean_wrong_squares": 64 - counts["squares_correct"] / n,
        "legality_when_board_exact": (
            counts["board_exact_legal"] / counts["board_exact_positions"]
            if counts["board_exact_positions"] else None),
        "legality_when_board_inexact": (
            counts["board_inexact_legal"] / counts["board_inexact_positions"]
            if counts["board_inexact_positions"] else None),
        "mean_wrong_squares_on_legal_move": (
            counts["legal_move_square_errors"] / counts["legal_move_positions"]
            if counts["legal_move_positions"] else None),
        "mean_wrong_squares_on_illegal_move": (
            counts["illegal_move_square_errors"] / counts["illegal_move_positions"]
            if counts["illegal_move_positions"] else None),
    }


@torch.inference_mode()
def analyze(model, games, batch_size, device):
    if not hasattr(model, "board_heads"):
        raise ValueError("Checkpoint has no board readouts")
    model.eval()
    overall = Counter()
    by_ply = defaultdict(Counter)
    by_check = defaultdict(Counter)
    by_material = defaultdict(Counter)
    for batch in DataLoader(games, batch_size=batch_size, collate_fn=tensor_batch):
        scores, hidden = model(batch["input_ids"].to(device),
                               batch["attention_mask"].to(device), return_hidden=True)
        winners = batch["targets"] != IGNORE
        boards = model.board_heads["pieces"](hidden[winners.to(device)]).reshape(-1, 64, 13).argmax(-1).cpu().tolist()
        predictions = scores.argmax(-1).cpu().tolist()
        row = 0
        for index, (ids, targets) in enumerate(zip(
            batch["input_ids"].tolist(), batch["targets"].tolist()
        )):
            board = chess.Board()
            for position, (token, target) in enumerate(zip(ids, targets)):
                if not batch["attention_mask"][index, position]:
                    break
                if position:
                    board.push_uci(VOCAB[token])
                if target == IGNORE:
                    continue
                predicted_board = boards[row]
                row += 1
                true_board = list(board_target(board)[:64])
                move_id = predictions[index][position]
                legal = VOCAB[move_id] in {m.uci() for m in board.legal_moves}
                material = len(board.piece_map())
                for counts in (
                    overall, by_ply[ply_bucket(position + 1)],
                    by_check["in_check" if board.is_check() else "not_in_check"],
                    by_material["01-10" if material <= 10 else "11-20" if material <= 20 else "21-32"],
                ):
                    add_position(counts, predicted_board, true_board, legal, move_id == target)
        assert row == len(boards)
    return {
        "overall": summarize(overall),
        "by_ply": {k: summarize(v) for k, v in sorted(by_ply.items())},
        "by_check_status": {k: summarize(v) for k, v in by_check.items()},
        "by_piece_count": {k: summarize(v) for k, v in sorted(by_material.items())},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=4)
    args = parser.parse_args()
    if args.output.exists() or args.batch_size < 1:
        parser.error("Choose new output and positive batch size")
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model = load_model(args.checkpoint).to(device)
    games = load_games(args.data, model.max_length)
    result = analyze(model, games, args.batch_size, device)
    result.update({
        "checkpoint": str(args.checkpoint), "games": len(games),
        "validation_sha256": hashlib.sha256(args.data.read_bytes()).hexdigest(),
        "scope": "same original winner-target benchmark, no filtering or board input",
        "caveat": "Existing auxiliary readouts were not trained in recent runs. Correlation does not prove lost internal knowledge or a causal effect of length.",
    })
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as output:
        json.dump(result, output, indent=2)
        output.write("\n")
    print(json.dumps(result, indent=2), flush=True)
    print(f"Report saved: {args.output}", flush=True)


if __name__ == "__main__":
    main()
