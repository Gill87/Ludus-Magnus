"""Continue the original history-only model with GM and illegal-mass losses."""

import argparse
import hashlib
import json
from pathlib import Path
import random

import torch
from torch.utils.data import DataLoader

from ludus_magnus.training.continue_training import goal_reached
from ludus_magnus.board_tracking import board_loss, evaluate_board
from ludus_magnus.evaluation.evaluate import evaluate
from ludus_magnus.history_legality import joint_batch, joint_loss, label_game, top_score_penalty, teacher_loss
from ludus_magnus.training.train import load_games, load_training_checkpoint, save_training_checkpoint


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--legality-weight", type=float, default=1.0)
    parser.add_argument("--legality-both-sides", action="store_true",
                        help="legal probability-mass supervision for both sides; imitation remains winner-only")
    parser.add_argument("--board-weight", type=float, default=0.0,
                        help="enable auxiliary board reconstruction; board never becomes input")
    parser.add_argument("--gm-weight", type=float, default=1.0)
    parser.add_argument("--ranking-weight", type=float, default=0.0)
    parser.add_argument("--ranking-margin", type=float, default=0.5)
    parser.add_argument("--teacher-weight", type=float, default=0.0)
    parser.add_argument("--teacher-validation", type=Path)
    parser.add_argument("--board-both-sides", action="store_true")
    parser.add_argument("--board-changed-weight", type=float, default=1.0)
    parser.add_argument("--readouts-only", action="store_true",
                        help="freeze shared layers and move output, updating only auxiliary board readouts")
    parser.add_argument("--history-analysis", action="store_true",
                        help="evaluate board reconstruction and legality by history length each epoch")
    parser.add_argument("--attention-heads", type=int, help="reinterpret existing Q/K/V weights with this many heads")
    parser.add_argument("--device", choices=("auto", "cpu", "mps"), default="auto")
    args = parser.parse_args()
    if (args.output.exists() or min(args.epochs, args.batch_size) < 1
            or args.legality_weight <= 0 or args.board_weight < 0
            or args.gm_weight < 0 or args.board_changed_weight < 1
            or args.ranking_weight < 0 or args.ranking_margin < 0 or args.teacher_weight < 0):
        parser.error("Choose new output, positive epochs/batch size/legality weight")
    if args.readouts_only and args.board_weight <= 0:
        parser.error("--readouts-only requires positive --board-weight")
    if args.device == "mps" and not torch.backends.mps.is_available():
        parser.error("MPS unavailable")
    device = ("mps" if torch.backends.mps.is_available() else "cpu") if args.device == "auto" else args.device
    model, optimizer, source = load_training_checkpoint(args.resume, device, 0.0001)
    config = dict(source["config"])
    if args.attention_heads is not None:
        for block in model.blocks:
            block.attention.set_heads(args.attention_heads)
        config["heads"] = args.attention_heads
    tracking = args.board_weight > 0
    if tracking and not hasattr(model, "board_heads"):
        if len(optimizer.param_groups) != 1:
            raise ValueError("Adding board readouts currently requires one optimizer group")
        torch.manual_seed(314)
        model.enable_board_tracking()
        # Extend the existing group, retaining *all* old AdamW moments/steps.
        # New parameters acquire optimizer state on their first update.
        optimizer.param_groups[0]["params"].extend(model.board_heads.parameters())
        config["board_tracking"] = True
    count = sum(p.numel() for p in model.parameters())
    if count >= 1_000_000_000:
        print(f"STOP: parameter limit reached ({count:,})", flush=True)
        return
    if args.readouts_only:
        model.requires_grad_(False)
        model.board_heads.requires_grad_(True)
    train = load_games(args.data / "train.jsonl", model.max_length)
    validation = load_games(args.data / "validation.jsonl", model.max_length)
    teacher_validation = load_games(args.teacher_validation, model.max_length) if args.teacher_validation else None
    if args.teacher_weight and any("teacher" not in game for game in train):
        raise ValueError("Teacher loss requires teacher annotations on every training example")
    train_ids, validation_ids = ({g["game_id"] for g in split} for split in (train, validation))
    if train_ids & validation_ids:
        raise ValueError("Game overlap across training/validation")
    print(f"Generating legality labels; both sides: {args.legality_both_sides}; "
          f"board reconstruction: {tracking}; input remains move history.", flush=True)
    labeled = []
    for i, game in enumerate(train, 1):
        labeled.append(label_game(game, track_board=tracking,
                                  legality_both_sides=args.legality_both_sides,
                                  board_both_sides=args.board_both_sides))
        if i % 5000 == 0:
            print(f"Labeled {i}/{len(train)} games", flush=True)
    board_validation = [label_game(game, track_board=True) for game in validation] if tracking else None
    args.output.mkdir(parents=True)
    report = {
        "format": "history-joint-v1", "starting_checkpoint": str(args.resume),
        "data": str(args.data), "parameters": count,
        "move_architecture_unchanged": config.get("heads", 1) == source["config"].get("heads", 1),
        "board_weight": args.board_weight, "auxiliary_board_readouts": tracking,
        "gm_weight": args.gm_weight, "readouts_only": args.readouts_only,
        "ranking_weight": args.ranking_weight, "ranking_margin": args.ranking_margin,
        "teacher_weight": args.teacher_weight, "teacher_validation": str(args.teacher_validation),
        "board_both_sides": args.board_both_sides, "board_changed_weight": args.board_changed_weight,
        "attention_heads": config.get("heads", 1),
        "batch_size": args.batch_size, "epoch_budget": args.epochs,
        "training_sha256": hashlib.sha256((args.data / "train.jsonl").read_bytes()).hexdigest(),
        "optimizer_state_restored": True, "legality_weight": args.legality_weight,
        "legality_scope": "both players, before recorded moves" if args.legality_both_sides else "winner-target positions",
        "loss": "GM cross entropy + weight * negative log total legal probability mass",
        "input": "original move history only", "legal_move_filtering": False,
        "imitation_target_type": "Stockfish preferred move" if args.teacher_weight else "recorded winner move",
        "validation_sha256": hashlib.sha256((args.data / "validation.jsonl").read_bytes()).hexdigest(),
        "training_games": len(train), "validation_games": len(validation),
        "labeled_winner_positions": sum(sum(t != -100 for t in g["targets"]) for g in train),
        "labeled_legality_positions": sum(sum(bool(ids) for ids in g["legal_ids"]) for g in labeled),
        "learning_rate": optimizer.param_groups[0]["lr"],
        "baseline": evaluate(model, validation, args.batch_size, device),
        "epochs": [],
    }
    if tracking:
        report["board_baseline"] = evaluate_board(model, board_validation, args.batch_size, device)
    if args.history_analysis:
        from ludus_magnus.evaluation.analyze_board_history import analyze
        report["history_baseline"] = analyze(model, validation, args.batch_size, device)
    if teacher_validation:
        report["teacher_baseline"] = evaluate(model, teacher_validation, args.batch_size, device)

    def save_report():
        temp = args.output / "progress.json.tmp"
        temp.write_text(json.dumps(report, indent=2) + "\n")
        temp.replace(args.output / "progress.json")

    save_report()
    print(f"Device: {device}; parameters: {count:,}; restored optimizer entries: {len(optimizer.state)}", flush=True)
    print(f"Full original validation baseline: {json.dumps(report['baseline'])}", flush=True)
    if tracking:
        print(f"Board readout baseline: {json.dumps(report['board_baseline'])}", flush=True)
    if goal_reached(report["baseline"]):
        report["stopped_reason"] = "Targets already reached"
        save_report()
        return
    steps = source["steps"]
    completed = source.get("completed_epochs")
    for epoch in range(1, args.epochs + 1):
        seed = 42 + steps
        random.seed(seed)
        torch.manual_seed(seed)
        # Shuffle independent of dropout RNG: matched head comparisons must
        # see exactly the same batches even though attention shapes differ.
        order = torch.randperm(len(labeled), generator=torch.Generator().manual_seed(seed)).tolist()
        order_hash = hashlib.sha256(json.dumps(order).encode()).hexdigest()
        loader = DataLoader(labeled, batch_size=args.batch_size, sampler=order, collate_fn=joint_batch)
        # A frozen probe must see deterministic, dropout-free representations.
        model.eval() if args.readouts_only else model.train()
        totals = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        targets_seen = 0
        legality_seen = 0
        boards_seen = 0
        for batch_index, batch in enumerate(loader, 1):
            batch = {key: value.to(device) for key, value in batch.items()}
            optimizer.zero_grad(set_to_none=True)
            if tracking:
                scores, hidden = model(batch["input_ids"], batch["attention_mask"], return_hidden=True)
            else:
                scores = model(batch["input_ids"], batch["attention_mask"])
            losses = joint_loss(scores, batch["targets"], batch["legal_ids"],
                                 batch["legal_mask"], args.legality_weight,
                                 batch["legality_positions"])
            auxiliary = (board_loss(model, hidden[batch["board_positions"]], batch["board_targets"],
                                    batch["board_changed"], args.board_changed_weight)
                          if tracking else scores.new_zeros(()))
            ranking = (top_score_penalty(scores[batch["legality_positions"]],
                                         batch["legal_ids"], batch["legal_mask"], args.ranking_margin)
                       if args.ranking_weight else scores.new_zeros(()))
            distillation = (teacher_loss(scores, batch["teacher_positions"], batch["teacher_ids"],
                                        batch["teacher_probabilities"])
                            if args.teacher_weight else scores.new_zeros(()))
            total = (args.board_weight * auxiliary if args.readouts_only else
                     args.gm_weight * losses[1] + args.legality_weight * losses[2]
                     + args.board_weight * auxiliary + args.ranking_weight * ranking
                     + args.teacher_weight * distillation)
            total.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1)
            optimizer.step()
            steps += 1
            n = int((batch["targets"] != -100).sum())
            legal_n = batch["legal_ids"].size(0)
            targets_seen += n
            legality_seen += legal_n
            board_n = batch["board_targets"].size(0) if tracking else n
            boards_seen += board_n
            for i, loss in enumerate((total, losses[1], losses[2], auxiliary, ranking, distillation)):
                totals[i] += loss.item() * (legal_n if i in (2, 4) else board_n if i == 3 else n)
            if batch_index == 1 or batch_index % 250 == 0:
                print(f"epoch {epoch}/{args.epochs} step {batch_index}/{len(loader)} "
                      f"move CE {losses[1].item():.4f} legality penalty {losses[2].item():.4f} "
                      f"board loss {auxiliary.item():.4f} ranking {ranking.item():.4f} "
                      f"teacher {distillation.item():.4f}", flush=True)
        metrics = evaluate(model, validation, args.batch_size, device)
        board_metrics = evaluate_board(model, board_validation, args.batch_size, device) if tracking else None
        history_metrics = analyze(model, validation, args.batch_size, device) if args.history_analysis else None
        if args.readouts_only:
            for name, value in model.state_dict().items():
                if not name.startswith("board_heads."):
                    torch.testing.assert_close(value, source["model"][name], rtol=0, atol=0)
            if any(metrics[key] != report["baseline"][key] for key in ("positions", "legal", "correct")):
                raise AssertionError("Frozen probe changed the move benchmark")
        if completed is not None:
            completed += 1
        path = args.output / f"epoch-{epoch}.pt"
        metadata = {
            "data": str(args.data), "full_epoch": True, "seed": seed,
            "batch_order_sha256": order_hash,
            "resumed_from": str(args.resume), "optimizer_restarted": False,
            "legality_weight": args.legality_weight, "validation_metrics": metrics,
            "legality_both_sides": args.legality_both_sides,
            "validation_loss": metrics["validation_loss"],
            "training_joint_loss": totals[0] / targets_seen,
            "training_gm_loss": totals[1] / targets_seen,
            "training_legality_penalty": totals[2] / legality_seen,
            "board_weight": args.board_weight, "training_board_loss": totals[3] / boards_seen,
            "gm_weight": args.gm_weight, "readouts_only": args.readouts_only,
            "ranking_weight": args.ranking_weight, "ranking_margin": args.ranking_margin,
            "teacher_weight": args.teacher_weight, "training_teacher_loss": totals[5] / targets_seen,
            "teacher_validation": evaluate(model, teacher_validation, args.batch_size, device) if teacher_validation else None,
            "training_ranking_loss": totals[4] / legality_seen,
            "frozen_parameters_verified": args.readouts_only,
            "board_both_sides": args.board_both_sides, "board_changed_weight": args.board_changed_weight,
            "board_validation": board_metrics,
            "history_validation": history_metrics,
        }
        save_training_checkpoint(path, model, optimizer, config, steps, completed, metadata)
        report["epochs"].append({"epoch": epoch, "checkpoint": str(path), **metadata})
        save_report()
        print(f"epoch {epoch}: raw legality {metrics['legal']/metrics['positions']:.2%}, "
              f"exact move {metrics['correct']/metrics['positions']:.2%}, "
              f"GM validation loss {metrics['validation_loss']:.4f}; saved {path}", flush=True)
        if tracking:
            print(f"epoch {epoch} board reconstruction: {json.dumps(board_metrics)}", flush=True)
        if goal_reached(metrics):
            report["stopped_reason"] = "Both targets reached on full original validation"
            save_report()
            break
    else:
        report["stopped_reason"] = "Finished requested epoch budget; assess metrics before further training"
        save_report()
    print(f"Finished. Evidence: {args.output / 'progress.json'}", flush=True)


if __name__ == "__main__":
    main()
