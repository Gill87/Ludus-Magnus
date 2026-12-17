"""Train Ludus Magnus on prepared, winner-only next-move targets."""

import argparse
import json
from pathlib import Path
import random

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from model import ChessTransformer
from prepare_data import collate
from tokenizer import IGNORE, VOCAB


def load_games(path, max_length):
    with path.open(encoding="utf-8") as source:
        games = [json.loads(line) for line in source if line.strip()]
    kept = [game for game in games if len(game["input_ids"]) <= max_length]
    print(f"{path}: {len(kept)} games; skipped {len(games) - len(kept)} longer than {max_length}")
    if not kept:
        raise ValueError(f"No usable games in {path}")
    return kept


def tensor_batch(examples):
    return {key: torch.tensor(value, dtype=torch.long) for key, value in collate(examples).items()}


def batch_loss(model, batch, device):
    inputs = batch["input_ids"].to(device)
    targets = batch["targets"].to(device)
    mask = batch["attention_mask"].to(device)
    scores = model(inputs, mask)
    return F.cross_entropy(scores.reshape(-1, len(VOCAB)), targets.reshape(-1), ignore_index=IGNORE)


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    total_loss, total_targets = 0.0, 0
    for batch in loader:
        count = int((batch["targets"] != IGNORE).sum())
        if count:
            total_loss += batch_loss(model, batch, device).item() * count
            total_targets += count
    if not total_targets:
        raise ValueError("Validation data has no winner targets")
    return total_loss / total_targets


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/prepared_2024_2025"))
    parser.add_argument("--output", type=Path, default=Path("checkpoints/ludus.pt"))
    parser.add_argument("--device", choices=("auto", "cpu", "mps"), default="auto")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=0.0003)
    parser.add_argument("--dimension", type=int, default=128)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--max-steps", type=int, default=0, help="stop after this many updates; 0 means no limit")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.dimension, args.layers, args.max_length) < 1 or args.learning_rate <= 0 or args.max_steps < 0:
        parser.error("Sizes and learning rate must be positive; max-steps must be non-negative")
    if args.output.exists():
        parser.error(f"Checkpoint already exists: {args.output}")
    if args.device == "mps" and not torch.backends.mps.is_available():
        parser.error("MPS is unavailable")

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = "mps" if args.device == "auto" and torch.backends.mps.is_available() else ("cpu" if args.device == "auto" else args.device)
    train = load_games(args.data / "train.jsonl", args.max_length)
    validation = load_games(args.data / "validation.jsonl", args.max_length)
    train_loader = DataLoader(train, batch_size=args.batch_size, shuffle=True, collate_fn=tensor_batch)
    val_loader = DataLoader(validation, batch_size=args.batch_size, collate_fn=tensor_batch)
    model = ChessTransformer(args.dimension, args.layers, args.max_length).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    print(f"Device: {device}; parameters: {sum(p.numel() for p in model.parameters()):,}", flush=True)

    steps = 0
    for epoch in range(args.epochs):
        model.train()
        for batch in train_loader:
            optimizer.zero_grad(set_to_none=True)
            loss = batch_loss(model, batch, device)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            steps += 1
            if steps == 1 or steps % 25 == 0:
                print(f"epoch {epoch + 1} step {steps} train loss {loss.item():.4f}", flush=True)
            if args.max_steps and steps >= args.max_steps:
                break
        val_loss = evaluate(model, val_loader, device)
        print(f"epoch {epoch + 1}: validation loss {val_loss:.4f}", flush=True)
        if args.max_steps and steps >= args.max_steps:
            break

    args.output.parent.mkdir(parents=True, exist_ok=True)
    # Save configuration and vocabulary along with parameters for reproducible loading.
    with args.output.open("xb") as checkpoint:
        torch.save({"model": model.state_dict(), "config": {
            "dimension": args.dimension, "layers": args.layers, "max_length": args.max_length,
            "dropout": 0.1}, "vocab": VOCAB, "steps": steps}, checkpoint)
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
