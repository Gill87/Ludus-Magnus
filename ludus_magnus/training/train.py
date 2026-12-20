"""Train Ludus Magnus on prepared, winner-only next-move targets."""

import argparse
import json
from pathlib import Path
import random

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from ludus_magnus.model import ChessTransformer
from ludus_magnus.data.prepare_data import collate
from ludus_magnus.tokenizer import IGNORE, VOCAB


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


def load_training_checkpoint(path, device, learning_rate, allow_fresh_optimizer=False):
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    if tuple(checkpoint["vocab"]) != VOCAB:
        raise ValueError("Checkpoint vocabulary does not match this tokenizer")
    model = ChessTransformer(**checkpoint["config"]).to(device)
    model.load_state_dict(checkpoint["model"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    if "optimizer" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer"])
        print("Restored AdamW state and learning rate from checkpoint.", flush=True)
    elif not allow_fresh_optimizer:
        raise ValueError("Checkpoint has no optimizer state; use --allow-fresh-optimizer to start AdamW anew")
    else:
        print("WARNING: checkpoint has no optimizer state; starting AdamW fresh.", flush=True)
    return model, optimizer, checkpoint


def save_training_checkpoint(path, model, optimizer, config, steps, completed_epochs, metadata):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as output:
        torch.save({
            "model": model.state_dict(), "optimizer": optimizer.state_dict(),
            "config": config, "vocab": VOCAB, "steps": steps,
            "completed_epochs": completed_epochs, "metadata": metadata,
            "torch_rng_state": torch.get_rng_state(),
        }, output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/prepared_clean_2023_2026"))
    parser.add_argument("--output", type=Path, default=Path("checkpoints/ludus.pt"))
    parser.add_argument("--resume", type=Path, help="load model and optimizer from a checkpoint")
    parser.add_argument("--allow-fresh-optimizer", action="store_true",
                        help="allow resuming a legacy checkpoint without AdamW state")
    parser.add_argument("--device", choices=("auto", "cpu", "mps"), default="auto")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=0.0003)
    parser.add_argument("--override-learning-rate", type=float,
                        help="explicitly replace resumed optimizer learning rate without clearing its state")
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
    if args.override_learning_rate is not None and args.override_learning_rate <= 0:
        parser.error("--override-learning-rate must be positive")
    if args.device == "mps" and not torch.backends.mps.is_available():
        parser.error("MPS is unavailable")

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = "mps" if args.device == "auto" and torch.backends.mps.is_available() else ("cpu" if args.device == "auto" else args.device)
    if args.resume:
        model, optimizer, previous = load_training_checkpoint(
            args.resume, device, args.learning_rate, args.allow_fresh_optimizer)
        config = previous["config"]
        steps = previous.get("steps", 0)
        completed_epochs = previous.get("completed_epochs")
    else:
        config = {"dimension": args.dimension, "layers": args.layers,
                  "max_length": args.max_length, "dropout": 0.1}
        model = ChessTransformer(**config).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
        steps, completed_epochs = 0, 0
    if args.override_learning_rate is not None:
        for group in optimizer.param_groups:
            group["lr"] = args.override_learning_rate
        print(f"Learning rate explicitly set to {args.override_learning_rate}; AdamW state retained.", flush=True)
    train = load_games(args.data / "train.jsonl", config["max_length"])
    validation = load_games(args.data / "validation.jsonl", config["max_length"])
    train_loader = DataLoader(train, batch_size=args.batch_size, shuffle=True, collate_fn=tensor_batch)
    val_loader = DataLoader(validation, batch_size=args.batch_size, collate_fn=tensor_batch)
    print(f"Device: {device}; parameters: {sum(p.numel() for p in model.parameters()):,}", flush=True)

    session_steps = 0
    for epoch in range(args.epochs):
        model.train()
        train_loss_sum, train_target_count = 0.0, 0
        for batch in train_loader:
            optimizer.zero_grad(set_to_none=True)
            loss = batch_loss(model, batch, device)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            count = int((batch["targets"] != IGNORE).sum())
            train_loss_sum += loss.item() * count
            train_target_count += count
            steps += 1
            session_steps += 1
            if session_steps == 1 or session_steps % 25 == 0:
                print(f"epoch {epoch + 1} session step {session_steps} total step {steps} train loss {loss.item():.4f}", flush=True)
            if args.max_steps and session_steps >= args.max_steps:
                break
        val_loss = evaluate(model, val_loader, device)
        train_loss = train_loss_sum / train_target_count
        print(f"epoch {epoch + 1}: average training loss {train_loss:.4f}", flush=True)
        print(f"epoch {epoch + 1}: validation loss {val_loss:.4f}", flush=True)
        full_epoch = not args.max_steps or session_steps < args.max_steps or session_steps % len(train_loader) == 0
        if full_epoch and completed_epochs is not None:
            completed_epochs += 1
        path = args.output if args.epochs == 1 else args.output.with_name(
            f"{args.output.stem}-epoch-{epoch + 1}{args.output.suffix}")
        save_training_checkpoint(path, model, optimizer, config, steps, completed_epochs, {
            "data": str(args.data), "seed": args.seed, "batch_size": args.batch_size,
            "validation_loss": val_loss, "full_epoch": full_epoch,
            "training_loss": train_loss,
            "learning_rate": optimizer.param_groups[0]["lr"],
            "resumed_from": str(args.resume) if args.resume else None,
            "optimizer_restarted": bool(args.resume and "optimizer" not in previous),
        })
        print(f"Saved {path}", flush=True)
        if args.max_steps and session_steps >= args.max_steps:
            break


if __name__ == "__main__":
    main()
