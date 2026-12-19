"""Train bounded single-epoch runs, evaluating and stopping on a plateau."""

import argparse
import json
from pathlib import Path
import subprocess
import sys

import torch

from evaluate import evaluate
from play import load_model
from train import load_games


def improving(previous, current, min_loss_drop=0.01):
    """Require better held-out loss and non-decreasing unfiltered legality."""
    return (
        previous["validation_loss"] - current["validation_loss"] >= min_loss_drop
        and current["legal"] / current["positions"] >= previous["legal"] / previous["positions"]
    )


def measure(checkpoint, games, device):
    model = load_model(checkpoint).to(device)
    return evaluate(model, games, 4, device)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", type=Path, default=Path("checkpoints/clean-next-epoch-1.pt"))
    parser.add_argument("--data", type=Path, default=Path("data/prepared_clean_2023_2026"))
    parser.add_argument("--output", type=Path, default=Path("checkpoints/continued"))
    parser.add_argument("--max-epochs", type=int, default=5)
    args = parser.parse_args()
    if args.max_epochs < 1:
        parser.error("--max-epochs must be positive")
    if args.output.exists():
        parser.error("Choose a new output directory; existing runs are never overwritten")
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    initial = load_model(args.resume)
    games = load_games(args.data / "validation.jsonl", initial.max_length)
    del initial
    args.output.mkdir(parents=True)
    print("Measuring starting checkpoint...", flush=True)
    previous = measure(args.resume, games, device)
    best = args.resume
    report = {"data": str(args.data), "starting_checkpoint": str(args.resume),
              "baseline": previous, "epochs": [], "best_checkpoint": str(best),
              "rule": "Validation loss drops >= 0.01 and raw legality does not decline.",
              "max_epochs": args.max_epochs}

    def save_report():
        temporary = args.output / "progress.json.tmp"
        temporary.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        temporary.replace(args.output / "progress.json")

    save_report()
    for epoch in range(1, args.max_epochs + 1):
        checkpoint = args.output / f"epoch-{epoch}.pt"
        print(f"\nStarting additional epoch {epoch}/{args.max_epochs} from {best}", flush=True)
        subprocess.run([
            sys.executable, str(Path(__file__).with_name("train.py")),
            "--data", str(args.data), "--resume", str(best), "--epochs", "1",
            "--device", device, "--output", str(checkpoint),
        ], check=True)
        current = measure(checkpoint, games, device)
        accepted = improving(previous, current)
        report["epochs"].append({"epoch": epoch, "checkpoint": str(checkpoint),
                                 "metrics": current, "improved": accepted})
        print(f"Epoch {epoch}: loss {current['validation_loss']:.4f}, "
              f"raw legality {current['legal']/current['positions']:.2%}, "
              f"exact move {current['correct']/current['positions']:.2%}, "
              f"continue criterion met: {accepted}", flush=True)
        if accepted:
            best = checkpoint
            previous = current
            report["best_checkpoint"] = str(best)
        else:
            report["stopped_reason"] = "Improvement criterion not met; no further epoch started."
        save_report()
        if not accepted:
            break
    else:
        report["stopped_reason"] = "Reached requested epoch cap."
        save_report()
    print(f"Finished. Selected checkpoint: {best}; report: {args.output / 'progress.json'}", flush=True)


if __name__ == "__main__":
    main()
