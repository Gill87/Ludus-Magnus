"""Train bounded single-epoch runs, evaluating and stopping on a plateau."""

import argparse
import json
from pathlib import Path
import subprocess
import sys

import torch

from ludus_magnus.evaluation.evaluate import evaluate
from ludus_magnus.play import load_model
from ludus_magnus.training.train import load_games


def improving(previous, current, min_loss_drop=0.01):
    """Require better held-out loss and non-decreasing unfiltered legality."""
    return (
        previous["validation_loss"] - current["validation_loss"] >= min_loss_drop
        and current["legal"] / current["positions"] >= previous["legal"] / previous["positions"]
    )


def goal_reached(metrics):
    return (metrics["positions"] > 0
            and metrics["legal"] / metrics["positions"] >= 0.95
            and metrics["correct"] / metrics["positions"] >= 0.80)


def measure(checkpoint, games, device):
    model = load_model(checkpoint).to(device)
    return evaluate(model, games, 4, device)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", type=Path, default=Path("checkpoints/clean-next-epoch-1.pt"))
    parser.add_argument("--data", type=Path, default=Path("data/prepared_clean_2023_2026"))
    parser.add_argument("--output", type=Path, default=Path("checkpoints/continued"))
    parser.add_argument("--max-epochs", type=int, default=5)
    parser.add_argument("--learning-rate", type=float, help="override resumed learning rate, retaining AdamW state")
    args = parser.parse_args()
    if args.max_epochs < 1:
        parser.error("--max-epochs must be positive")
    if args.learning_rate is not None and args.learning_rate <= 0:
        parser.error("--learning-rate must be positive")
    if args.output.exists():
        parser.error("Choose a new output directory; existing runs are never overwritten")
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    initial = load_model(args.resume)
    parameter_count = sum(p.numel() for p in initial.parameters())
    if parameter_count >= 1_000_000_000:
        print(f"Stopped: parameter limit reached ({parameter_count:,}).", flush=True)
        return
    games = load_games(args.data / "validation.jsonl", initial.max_length)
    del initial
    args.output.mkdir(parents=True)
    print("Measuring starting checkpoint...", flush=True)
    previous = measure(args.resume, games, device)
    best = args.resume
    report = {"data": str(args.data), "starting_checkpoint": str(args.resume),
              "baseline": previous, "epochs": [], "best_checkpoint": str(best),
              "rule": "Validation loss drops >= 0.01 and raw legality does not decline.",
              "max_epochs": args.max_epochs, "parameters": parameter_count,
              "goal": {"raw_legality": 0.95, "exact_move_accuracy": 0.80}}

    def save_report():
        temporary = args.output / "progress.json.tmp"
        temporary.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        temporary.replace(args.output / "progress.json")

    save_report()
    if goal_reached(previous):
        report["stopped_reason"] = "Measured targets reached."
        save_report()
        return
    for epoch in range(1, args.max_epochs + 1):
        checkpoint = args.output / f"epoch-{epoch}.pt"
        print(f"\nStarting additional epoch {epoch}/{args.max_epochs} from {best}", flush=True)
        command = [
            sys.executable, "-m", "ludus_magnus.training.train",
            "--data", str(args.data), "--resume", str(best), "--epochs", "1",
            "--device", device, "--output", str(checkpoint),
            "--seed", str(42 + int(torch.load(
                best, map_location="cpu", weights_only=True)["steps"])),
        ]
        if args.learning_rate is not None:
            command.extend(["--override-learning-rate", str(args.learning_rate)])
        subprocess.run(command, check=True)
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
        if goal_reached(current):
            report["stopped_reason"] = "Measured targets reached."
            report["best_checkpoint"] = str(checkpoint)
            save_report()
            print(f"Measured targets reached: {checkpoint}", flush=True)
            break
        if not accepted:
            break
    else:
        report["stopped_reason"] = "Reached requested epoch cap."
        save_report()
    print(f"Finished. Selected checkpoint: {best}; report: {args.output / 'progress.json'}", flush=True)


if __name__ == "__main__":
    main()
