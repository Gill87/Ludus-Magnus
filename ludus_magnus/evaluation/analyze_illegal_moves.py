"""Diagnose unfiltered top-move errors on the original winner-only benchmark."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

import chess
import torch
from torch.utils.data import DataLoader

from ludus_magnus.play import load_model
from ludus_magnus.tokenizer import IGNORE, TOKEN_TO_ID, VOCAB
from ludus_magnus.training.train import load_games, tensor_batch


def classify(board, token):
    """Exclusive diagnostic categories, with structural errors taking priority."""
    try:
        move = chess.Move.from_uci(token)
    except ValueError:
        return "invalid_or_special_token"
    if board.is_legal(move):
        return "legal"
    piece = board.piece_at(move.from_square)
    if piece is None:
        return "empty_source_square"
    if piece.color != board.turn:
        return "opponent_piece"
    destination = board.piece_at(move.to_square)
    if destination is not None and destination.color == piece.color:
        return "friendly_destination"
    if piece.piece_type == chess.KING and abs(move.to_square - move.from_square) == 2:
        return "castling_rule"
    last_rank = chess.square_rank(move.to_square) in (0, 7)
    if move.promotion and (piece.piece_type != chess.PAWN or not last_rank):
        return "invalid_promotion"
    if piece.piece_type == chess.PAWN and last_rank and not move.promotion:
        return "missing_promotion"
    if board.is_pseudo_legal(move):
        if piece.piece_type == chess.KING:
            return "king_moves_into_check"
        return "fails_to_escape_check" if board.is_check() else "exposes_own_king"
    df = abs(chess.square_file(move.to_square) - chess.square_file(move.from_square))
    dr = abs(chess.square_rank(move.to_square) - chess.square_rank(move.from_square))
    aligned = (
        (piece.piece_type in (chess.ROOK, chess.QUEEN) and (df == 0 or dr == 0))
        or (piece.piece_type in (chess.BISHOP, chess.QUEEN) and df == dr)
    )
    if aligned and chess.between(move.from_square, move.to_square) & board.occupied:
        return "blocked_sliding_path"
    if piece.piece_type == chess.PAWN:
        if df == 1 and dr == 1 and destination is None:
            return "pawn_diagonal_to_empty_no_valid_en_passant"
        if df == 0 and (destination is not None or
                        (dr == 2 and chess.between(move.from_square, move.to_square) & board.occupied)):
            return "blocked_pawn_push"
        return "other_pawn_rule"
    return "invalid_piece_geometry"


def ply_bucket(ply):
    for end in (20, 40, 60, 80, 100, 150):
        if ply <= end:
            start = {20: 1, 40: 21, 60: 41, 80: 61, 100: 81, 150: 101}[end]
            return f"{start:03d}-{end:03d}"
    return "151+"


@torch.inference_mode()
def analyze(model, games, batch_size, device):
    model.eval()
    counts = Counter()
    categories = Counter()
    buckets = defaultdict(Counter)
    check_buckets = defaultdict(Counter)
    examples = defaultdict(list)
    legal_mass_sum = 0.0
    illegal_mass_sum = 0.0
    gap_sum = 0.0
    for batch in DataLoader(games, batch_size=batch_size, collate_fn=tensor_batch):
        scores = model(batch["input_ids"].to(device), batch["attention_mask"].to(device)).cpu()
        predictions = scores.argmax(-1)
        normalizers = scores.logsumexp(-1)
        for index, (ids, targets, mask) in enumerate(zip(
            batch["input_ids"].tolist(), batch["targets"].tolist(), batch["attention_mask"].tolist()
        )):
            board = chess.Board()
            for position, (token, target, valid) in enumerate(zip(ids, targets, mask)):
                if not valid:
                    break
                if position:
                    board.push_uci(VOCAB[token])
                if target == IGNORE:
                    continue
                legal = [TOKEN_TO_ID[m.uci()] for m in board.legal_moves]
                prediction = int(predictions[index, position])
                is_legal = prediction in legal
                logits = scores[index, position]
                mass = float((logits[legal].logsumexp(0) - normalizers[index, position]).exp())
                legal_mass_sum += mass
                counts["positions"] += 1
                counts["legal"] += is_legal
                counts["correct"] += prediction == target
                bucket = ply_bucket(position + 1)
                check = "in_check" if board.is_check() else "not_in_check"
                for container, key in ((buckets, bucket), (check_buckets, check)):
                    container[key]["positions"] += 1
                    container[key]["illegal"] += not is_legal
                if is_legal:
                    continue
                counts["illegal"] += 1
                illegal_mass_sum += mass
                gap = float(logits[prediction] - logits[legal].max())
                gap_sum += gap
                counts["illegal_with_legal_mass_above_90pct"] += mass > .9
                counts["illegal_with_logit_gap_below_0_5"] += gap < .5
                category = classify(board, VOCAB[prediction])
                assert category != "legal"
                categories[category] += 1
                buckets[bucket][category] += 1
                if len(examples[category]) < 3:
                    examples[category].append({
                        "game_index": counts["positions"], "ply": position + 1,
                        "fen": board.fen(en_passant="fen"),
                        "prediction": VOCAB[prediction], "recorded_move": VOCAB[target],
                        "in_check": board.is_check(), "legal_probability_mass": mass,
                        "illegal_over_best_legal_logit_gap": gap,
                        "recent_history": [VOCAB[t] for t in ids[max(1, position - 9):position + 1]],
                    })
    assert sum(categories.values()) == counts["illegal"]
    return {
        **counts, "raw_legality": counts["legal"] / counts["positions"],
        "exact_move_accuracy": counts["correct"] / counts["positions"],
        "mean_legal_probability_mass": legal_mass_sum / counts["positions"],
        "mean_legal_mass_on_illegal_top_predictions": illegal_mass_sum / max(counts["illegal"], 1),
        "mean_illegal_over_best_legal_logit_gap": gap_sum / max(counts["illegal"], 1),
        "error_categories": dict(categories.most_common()),
        "by_ply": dict(sorted(buckets.items())),
        "by_check_status": dict(check_buckets),
        "examples": dict(examples),
        "category_note": "Exclusive structural-first diagnostics; one prediction may violate multiple rules. Ply is half-move number.",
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
        "checkpoint": str(args.checkpoint), "data": str(args.data), "games": len(games),
        "validation_sha256": hashlib.sha256(args.data.read_bytes()).hexdigest(),
        "scope": "original winner-target benchmark; no filtering",
    })
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as output:
        json.dump(result, output, indent=2)
        output.write("\n")
    print(json.dumps({k: v for k, v in result.items() if k != "examples"}, indent=2), flush=True)
    print(f"Full report and example positions: {args.output}", flush=True)


if __name__ == "__main__":
    main()
