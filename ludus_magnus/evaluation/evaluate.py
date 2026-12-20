"""Measure unfiltered next-move predictions on held-out winner moves."""

import argparse
from pathlib import Path

import chess
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from ludus_magnus.play import load_model
from ludus_magnus.tokenizer import IGNORE, VOCAB
from ludus_magnus.training.train import load_games, tensor_batch


@torch.inference_mode()
def evaluate(model, games, batch_size, device):
    loader = DataLoader(games, batch_size=batch_size, shuffle=False, collate_fn=tensor_batch)
    total, legal_count, correct, loss_sum = 0, 0, 0, 0.0
    buckets = {"opening (plies 1–20)": [0, 0], "later (ply 21+)": [0, 0]}
    model.eval()
    for batch in loader:
        inputs = batch["input_ids"].to(device)
        targets = batch["targets"].to(device)
        scores = model(inputs, batch["attention_mask"].to(device))
        loss_sum += F.cross_entropy(
            scores.reshape(-1, len(VOCAB)), targets.reshape(-1),
            ignore_index=IGNORE, reduction="sum"
        ).item()
        predictions = scores.argmax(dim=-1).cpu().tolist()
        for ids, labels, mask, predicted in zip(
            batch["input_ids"].tolist(), batch["targets"].tolist(),
            batch["attention_mask"].tolist(), predictions
        ):
            board = chess.Board()
            for position, (token, target, valid, prediction) in enumerate(zip(ids, labels, mask, predicted)):
                if not valid:
                    break
                if position:
                    board.push_uci(VOCAB[token])
                if target == IGNORE:
                    continue
                legal_uci = {move.uci() for move in board.legal_moves}
                legal = VOCAB[prediction] in legal_uci
                total += 1
                legal_count += legal
                correct += prediction == target
                bucket = buckets["opening (plies 1–20)" if position < 20 else "later (ply 21+)"]
                bucket[0] += int(legal)
                bucket[1] += 1
    if not total:
        raise ValueError("No supervised winner moves found")
    return {"positions": total, "validation_loss": loss_sum / total,
            "legal": legal_count, "correct": correct, "buckets": buckets}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/first-run.pt"))
    parser.add_argument("--data", type=Path, default=Path("data/prepared_2024_2025/validation.jsonl"))
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--device", choices=("auto", "cpu", "mps"), default="auto")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    if args.device == "mps" and not torch.backends.mps.is_available():
        parser.error("MPS is unavailable")
    device = ("mps" if torch.backends.mps.is_available() else "cpu") if args.device == "auto" else args.device
    model = load_model(args.checkpoint).to(device)
    games = load_games(args.data, model.max_length)
    print(f"Evaluating {len(games)} games on {device}...", flush=True)
    result = evaluate(model, games, args.batch_size, device)
    total = result["positions"]
    print(f"Winner-move positions: {total:,}")
    print(f"Validation loss: {result['validation_loss']:.4f}")
    print(f"Raw top prediction legal: {result['legal']:,}/{total:,} ({result['legal']/total:.2%})")
    print(f"Exact recorded move: {result['correct']:,}/{total:,} ({result['correct']/total:.2%})")
    for name, (legal, count) in result["buckets"].items():
        if count:
            print(f"  {name}: {legal:,}/{count:,} legal ({legal/count:.2%})")


if __name__ == "__main__":
    main()
