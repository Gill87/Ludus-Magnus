"""Matched-budget one/four-head continuation; final epoch is primary endpoint."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys


def summarize(report):
    metrics = report["epochs"][-1]["validation_metrics"]
    return {
        "raw_legality": metrics["legal"] / metrics["positions"],
        "exact_move_accuracy": metrics["correct"] / metrics["positions"],
        "gm_validation_loss": metrics["validation_loss"],
        "board": report["epochs"][-1]["board_validation"],
        "baseline": report["baseline"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=5)
    args = parser.parse_args()
    if args.output.exists() or args.epochs < 1:
        parser.error("Choose new output and positive epoch count")
    args.output.mkdir(parents=True)
    source_hash = hashlib.sha256(args.resume.read_bytes()).hexdigest()
    plan = {
        "starting_checkpoint": str(args.resume.resolve()), "checkpoint_sha256": source_hash,
        "heads": [1, 4], "epochs_per_arm": args.epochs,
        "primary_endpoint": "Final epoch, same full original held-out winner positions; no filtering",
        "controls": "Identical starting tensors/AdamW state, data order, LR, batch size and three loss weights",
        "limitation": "Single matched-seed continuation experiment; not architecture-from-scratch comparison",
    }
    (args.output / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    reports = {}
    # Sequential GPU runs avoid resource contention.
    for heads in (1, 4):
        if hashlib.sha256(args.resume.read_bytes()).hexdigest() != source_hash:
            raise ValueError("Starting checkpoint changed")
        output = args.output / f"heads-{heads}"
        print(f"Starting matched {heads}-head arm", flush=True)
        subprocess.run([
            sys.executable, "-u", str(Path(__file__).with_name("train_joint.py")),
            "--resume", str(args.resume), "--data", str(args.data),
            "--output", str(output), "--epochs", str(args.epochs),
            "--attention-heads", str(heads), "--batch-size", "4",
            "--legality-weight", "1", "--board-weight", "1",
        ], check=True)
        reports[heads] = json.loads((output / "progress.json").read_text())
    a, b = reports[1], reports[4]
    for key in ("parameters", "training_sha256", "validation_sha256", "learning_rate",
                "batch_size", "legality_weight", "board_weight"):
        if a[key] != b[key]:
            raise ValueError(f"Unmatched experiment: {key}")
    for arm in (a, b):
        if len(arm["epochs"]) != args.epochs:
            raise ValueError("Unequal budget: early stop; do not claim matched final results")
    if [e["batch_order_sha256"] for e in a["epochs"]] != [e["batch_order_sha256"] for e in b["epochs"]]:
        raise ValueError("Batch order differs")
    summary = {"plan": plan, "controls_verified": True,
               "one_head": summarize(a), "four_heads": summarize(b)}
    summary["four_minus_one_percentage_points"] = {
        key: 100 * (summary["four_heads"][key] - summary["one_head"][key])
        for key in ("raw_legality", "exact_move_accuracy")
    }
    (args.output / "comparison.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
