"""Create a 20K engine-teacher pilot, train three epochs, then test move quality/play."""

import argparse
import json
from pathlib import Path
import subprocess
import sys

from ludus_magnus.experiments.run_legality_overnight import run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", type=Path, required=True)
    parser.add_argument("--source-data", type=Path, required=True)
    parser.add_argument("--teacher-data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--engine", default="/opt/homebrew/bin/stockfish")
    parser.add_argument("--positions", type=int, default=20000)
    parser.add_argument("--holdout", type=int, default=500)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--nodes", type=int, default=50000)
    parser.add_argument("--match-games-per-level", type=int, default=20)
    parser.add_argument("--match-levels", type=int, default=5)
    args = parser.parse_args()
    if args.output.exists() or min(args.positions, args.holdout, args.epochs, args.nodes) < 1:
        parser.error("Choose new output and positive counts")
    args.output.mkdir(parents=True)
    plan = {
        "resume": str(args.resume), "positions": args.positions, "held_out_teacher_positions": args.holdout,
        "epochs": args.epochs, "nodes_per_teacher_position": args.nodes, "multipv": 5,
        "loss_weights": {"teacher_best_move": 1, "teacher_soft_distribution": .5,
                         "legality": 1, "board": 1, "illegal_top_score": .25},
        "architecture": "unchanged history-only, six layers, one attention head per layer",
        "target_policy": "Stockfish labels replace human imitation targets at selected positions",
        "evaluations": "original GM benchmark, 500 teacher positions, paired move-quality probe and raw/filtered games",
    }
    (args.output / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    run("ludus_magnus.data.prepare_stockfish_teacher", "--data", args.source_data, "--output", args.teacher_data,
        "--positions", args.positions, "--holdout", args.holdout, "--engine", args.engine, "--nodes", args.nodes)
    from ludus_magnus.history_legality import label_game
    training = [json.loads(line) for line in (args.teacher_data / "train.jsonl").read_text().splitlines()]
    holdout = [json.loads(line) for line in (args.teacher_data / "teacher_validation.jsonl").read_text().splitlines()]
    assert len(training) == args.positions and len(holdout) == args.holdout
    assert not ({g["source_game_id"] for g in training} & {g["source_game_id"] for g in holdout})
    assert not ({g["teacher"]["state_key"] for g in training} & {g["teacher"]["state_key"] for g in holdout})
    for game in training + holdout:
        label_game(game, track_board=True, legality_both_sides=True, board_both_sides=True)
        assert sum(target != -100 for target in game["targets"]) == 1
        assert abs(sum(game["teacher"]["probabilities"]) - 1) < 1e-6
    print(f"PASS: audited {len(training):,} training and {len(holdout):,} disjoint teacher examples", flush=True)
    del training, holdout
    run("ludus_magnus.training.train_joint", "--resume", args.resume, "--data", args.teacher_data,
        "--output", args.output / "training", "--epochs", args.epochs,
        "--gm-weight", 1, "--teacher-weight", .5, "--teacher-validation", args.teacher_data / "teacher_validation.jsonl",
        "--legality-weight", 1, "--ranking-weight", .25, "--ranking-margin", .5,
        "--board-weight", 1, "--board-changed-weight", 2,
        "--legality-both-sides", "--board-both-sides", "--history-analysis")
    report = json.loads((args.output / "training/progress.json").read_text())
    checkpoint = report["epochs"][-1]["checkpoint"]
    run("ludus_magnus.evaluation.evaluate_teacher_quality", "--before", args.resume, "--after", checkpoint,
        "--positions", args.teacher_data / "teacher_validation.jsonl",
        "--engine", args.engine, "--nodes", args.nodes, "--output", args.output / "teacher-quality.json")
    run("ludus_magnus.evaluation.estimate_strength", "--checkpoint", checkpoint, "--engine", args.engine,
        "--output", args.output / "matches", "--games-per-level", args.match_games_per_level,
        "--levels", args.match_levels, "--move-time", .1, "--max-plies", 400)
    quality = json.loads((args.output / "teacher-quality.json").read_text())
    matches = json.loads((args.output / "matches/results.json").read_text())
    summary = {
        "checkpoint": checkpoint, "plan": plan,
        "original_gm_before": report["baseline"], "original_gm_after": report["epochs"][-1]["validation_metrics"],
        "teacher_agreement_before": report["teacher_baseline"],
        "teacher_agreement_after": report["epochs"][-1]["teacher_validation"],
        "quality": {name: {k: v for k, v in data.items() if k != "examples"} for name, data in quality["models"].items()},
        "matches": matches["modes"], "rating_caveat": matches["plan"]["warning"],
    }
    (args.output / "RESULTS.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
