"""One frozen-readout epoch followed by two shared joint-training epochs."""

import argparse
import json
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output directory")
    args.output.mkdir(parents=True)
    plan = {
        "resume": str(args.resume), "data": str(args.data),
        "input": "move history only", "board_targets": "both players before recorded moves",
        "changed_square_weight": 2.0,
        "stages": [
            {"name": "readouts_only", "epochs": 1, "freeze_transformer_and_move_head": True},
            {"name": "joint", "epochs": 2, "gm_weight": .25, "legality_weight": 1., "board_weight": 1.},
        ],
        "primary_evaluation": "unchanged original winner-position benchmark and board accuracy by ply",
    }
    (args.output / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    checkpoint = args.resume
    for stage in plan["stages"]:
        output = args.output / stage["name"]
        command = [
            sys.executable, "-u", str(Path(__file__).with_name("train_joint.py")),
            "--resume", str(checkpoint), "--data", str(args.data), "--output", str(output),
            "--epochs", str(stage["epochs"]), "--legality-both-sides",
            "--board-both-sides", "--board-changed-weight", "2",
            "--board-weight", "1", "--legality-weight", "1",
            "--gm-weight", ".25", "--history-analysis",
        ]
        if stage["name"] == "readouts_only":
            command.append("--readouts-only")
        print(f"Starting {stage['name']}: {command}", flush=True)
        subprocess.run(command, check=True)
        report = json.loads((output / "progress.json").read_text())
        checkpoint = Path(report["epochs"][-1]["checkpoint"])
        if stage["name"] == "readouts_only" and not report["epochs"][-1]["frozen_parameters_verified"]:
            raise AssertionError("Frozen phase did not verify unchanged parameters")
    print(f"Board plan completed. Final checkpoint: {checkpoint}", flush=True)


if __name__ == "__main__":
    main()
