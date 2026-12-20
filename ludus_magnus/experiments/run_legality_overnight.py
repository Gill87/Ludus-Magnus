"""Four matched-update-budget arms plus refreshed errors and training exercises."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys


def run(module, *arguments):
    subprocess.run([sys.executable, "-u", "-m", module,
                    *map(str, arguments)], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--exercise-data", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--king-safety", action="store_true",
                        help="two arms, both with ranking: regular versus king-safety exercises")
    args = parser.parse_args()
    if args.output.exists() or args.epochs < 1:
        parser.error("Choose a new output directory and positive epochs")
    args.output.mkdir(parents=True)
    source_hash = hashlib.sha256(args.resume.read_bytes()).hexdigest()
    plan = {
        "checkpoint": str(args.resume), "checkpoint_sha256": source_hash,
        "epochs_per_arm": args.epochs, "batch_size": 4, "ranking_weight": .25,
        "ranking_margin": .5, "gm_weight": .25, "legality_weight": 1.,
        "board_weight": 1., "exercise_fraction": .1,
        "arms": ["control", "king_safety"] if args.king_safety else ["control", "ranking", "exercises", "combined"],
        "focus": "king_safety" if args.king_safety else "general",
        "comparison": "same initial tensors/AdamW, LR, game count, batch order and optimizer updates",
        "limitation": "single seed; curriculum changes token counts and target distribution; not equal FLOPs",
        "evaluation": "unfiltered original benchmark, check status, history length, and new online holdout",
    }
    (args.output / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    run("ludus_magnus.evaluation.analyze_illegal_moves", "--checkpoint", args.resume,
        "--data", args.data / "validation.jsonl", "--output", args.output / "starting-errors.json")
    run("ludus_magnus.data.prepare_legality_exercises", "--data", args.data, "--output", args.exercise_data,
        "--focus", plan["focus"])
    # Full replay/label audit of generated branches, including no invented
    # imitation labels after branching and preservation of validation bytes.
    from ludus_magnus.history_legality import label_game
    import chess
    from ludus_magnus.tokenizer import VOCAB
    audit_count = 0
    with (args.exercise_data / "train.jsonl").open() as source:
        for line in source:
            game = json.loads(line)
            if not game.get("synthetic"):
                continue
            assert all(t == -100 for t in game["targets"][game["prefix_plies"]:])
            label_game(game, track_board=True, legality_both_sides=True, board_both_sides=True)
            if args.king_safety:
                board = chess.Board()
                labels = {entry["ply"]: entry for entry in game["king_safety_negatives"]}
                for ply, token in enumerate(game["input_ids"]):
                    if ply:
                        board.push_uci(VOCAB[token])
                    if ply not in labels:
                        continue
                    for category, moves in labels[ply].items():
                        if category == "ply":
                            continue
                        for uci in moves:
                            candidate = chess.Move.from_uci(uci)
                            assert board.is_pseudo_legal(candidate) and not board.is_legal(candidate)
                            assert board.is_into_check(candidate)
            audit_count += 1
    for filename in ("validation.jsonl", "new_validation.jsonl"):
        assert (args.data / filename).read_bytes() == (args.exercise_data / filename).read_bytes()
    print(f"PASS: replayed {audit_count:,} generated exercises; held-out files unchanged", flush=True)
    reports = {}
    errors = {}
    for name in plan["arms"]:
        if hashlib.sha256(args.resume.read_bytes()).hexdigest() != source_hash:
            raise AssertionError("Starting checkpoint changed")
        data = args.exercise_data if name in ("exercises", "combined", "king_safety") else args.data
        output = args.output / name
        rank = .25 if args.king_safety or name in ("ranking", "combined") else 0
        print(f"Starting arm {name}", flush=True)
        run("ludus_magnus.training.train_joint", "--resume", args.resume, "--data", data, "--output", output,
            "--epochs", args.epochs, "--batch-size", 4,
            "--legality-both-sides", "--board-both-sides", "--board-changed-weight", 2,
            "--gm-weight", .25, "--legality-weight", 1, "--board-weight", 1,
            "--ranking-weight", rank, "--ranking-margin", .5, "--history-analysis")
        report = json.loads((output / "progress.json").read_text())
        if len(report["epochs"]) != args.epochs:
            raise AssertionError("Arm did not complete matched budget")
        reports[name] = report
        checkpoint = report["epochs"][-1]["checkpoint"]
        run("ludus_magnus.evaluation.analyze_illegal_moves", "--checkpoint", checkpoint,
            "--data", args.data / "validation.jsonl", "--output", output / "errors.json")
        run("ludus_magnus.evaluation.analyze_illegal_moves", "--checkpoint", checkpoint,
            "--data", args.data / "new_validation.jsonl", "--output", output / "online-holdout.json")
        errors[name] = json.loads((output / "errors.json").read_text())
        # Incremental progress survives an interrupted later arm.
        (args.output / "completed_arms.json").write_text(json.dumps({
            name: {"checkpoint": value["epochs"][-1]["checkpoint"],
                   "metrics": value["epochs"][-1]["validation_metrics"]}
            for name, value in reports.items()}, indent=2) + "\n")
    control = reports["control"]
    expected_order = [e["batch_order_sha256"] for e in control["epochs"]]
    for name, report in reports.items():
        for key in ("parameters", "learning_rate", "batch_size", "epoch_budget",
                    "training_games", "validation_sha256", "gm_weight",
                    "legality_weight", "board_weight"):
            assert control[key] == report[key], (name, key)
        assert [e["batch_order_sha256"] for e in report["epochs"]] == expected_order
        assert report["baseline"] == control["baseline"]
    summary = {"plan": plan, "controls_verified": True, "exercises_audited": audit_count, "arms": {}}
    lines = [
        "# King-safety comparison" if args.king_safety else "# Overnight legality experiment",
        "",
        "Final-epoch results; unfiltered original winner-position benchmark.",
        "",
        "| Arm | Raw legality | In-check legality | GM exact | Whole board | Online legality |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, report in reports.items():
        epoch = report["epochs"][-1]
        metrics = errors[name]
        online = json.loads((args.output / name / "online-holdout.json").read_text())
        check = metrics["by_check_status"].get("in_check", {"positions": 0, "illegal": 0})
        values = {
            "raw_legality": metrics["raw_legality"],
            "in_check_legality": 1 - check["illegal"] / check["positions"] if check["positions"] else None,
            "gm_exact": metrics["exact_move_accuracy"],
            "whole_board": epoch["board_validation"]["exact_board_accuracy"],
            "online_legality": online["raw_legality"],
            "by_ply": metrics["by_ply"], "errors": metrics["error_categories"],
            "checkpoint": epoch["checkpoint"],
        }
        summary["arms"][name] = values
        check_text = f"{values['in_check_legality']:.2%}" if values["in_check_legality"] is not None else "N/A"
        lines.append(f"| {name} | {values['raw_legality']:.2%} | {check_text} | "
                     f"{values['gm_exact']:.2%} | {values['whole_board']:.2%} | {values['online_legality']:.2%} |")
    lines += [
        "", "## Legality by history length (plies = half-moves)", "",
        "| Plies | " + " | ".join(plan["arms"]) + " |",
        "|---|" + "---:|" * len(plan["arms"]),
    ]
    for bucket in errors["control"]["by_ply"]:
        values = [errors[name]["by_ply"][bucket] for name in plan["arms"]]
        lines.append("| " + bucket + " | " + " | ".join(
            f"{1-v['illegal']/v['positions']:.2%}" for v in values) + " |")
    lines += ["", "Controls verified: identical initial checkpoint, LR, game count, update budget and shuffle order.",
              "Curriculum arms replace 10% of games with training-only branches; token/FLOP budgets differ.",
              "Single-seed development experiment on a repeatedly used benchmark; not proof of universal legality.",
              "No checkpoints overwritten. Detailed errors and original/new holdout results are in each arm directory."]
    (args.output / "comparison.json").write_text(json.dumps(summary, indent=2) + "\n")
    (args.output / "RESULTS.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
