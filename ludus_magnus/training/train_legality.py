"""Pretrain board legality, then fine-tune GM move prediction with legality retained."""

import argparse
import json
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from ludus_magnus.board_legality import BoardLegalityModel, balanced_legality_loss, tensor_batch
from ludus_magnus.tokenizer import VOCAB


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    total = tp = fp = fn = tn = legal_top = move_legal = exact = 0
    loss = 0.0
    for tokens, labels, targets in loader:
        tokens, labels, targets = tokens.to(device), labels.to(device), targets.to(device)
        logits, moves = model(tokens)
        predicted, truth = logits >= 0, labels.bool()
        tp += int((predicted & truth).sum())
        fp += int((predicted & ~truth).sum())
        fn += int((~predicted & truth).sum())
        tn += int((~predicted & ~truth).sum())
        legal_top += int(labels.gather(1, logits.argmax(1)[:, None]).sum())
        move_legal += int(labels.gather(1, moves.argmax(1)[:, None]).sum())
        exact += int((moves.argmax(1) == targets).sum())
        loss += balanced_legality_loss(logits, labels).item() * len(tokens)
        total += len(tokens)
    return {
        "positions": total, "balanced_legality_loss": loss / total,
        "legal_precision": tp / max(tp + fp, 1),
        "legal_recall": tp / max(tp + fn, 1),
        "illegal_recall": tn / max(tn + fp, 1),
        "legality_head_top_move_legal": legal_top / total,
        "gm_head_raw_legality": move_legal / total,
        "gm_head_exact_move_accuracy": exact / total,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--initialize-from", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--legality-epochs", type=int, default=5)
    parser.add_argument("--gm-epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=0.0001)
    args = parser.parse_args()
    if args.output.exists() or min(args.legality_epochs, args.batch_size) < 1 or args.gm_epochs < 0 or args.learning_rate <= 0:
        parser.error("Choose new output, positive sizes/rate, nonnegative GM epochs")
    torch.manual_seed(314)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    source = torch.load(args.initialize_from, map_location="cpu", weights_only=True)
    if tuple(source["vocab"]) != VOCAB:
        raise ValueError("Vocabulary mismatch")
    model = BoardLegalityModel(source["config"])
    model.trunk.load_state_dict(source["model"])
    count = sum(p.numel() for p in model.parameters())
    if count >= 1_000_000_000:
        print(f"STOP: parameter limit {count:,}", flush=True)
        return
    model.to(device)
    # New task/input representation: explicitly start a fresh optimizer.
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    loaders = {}
    for split in ("train", "validation"):
        rows = [json.loads(line) for line in (args.data / f"{split}.jsonl").read_text().splitlines()]
        if not rows:
            raise ValueError(f"Empty {split}")
        loaders[split] = DataLoader(rows, batch_size=args.batch_size,
                                    shuffle=split == "train", collate_fn=tensor_batch)
    args.output.mkdir(parents=True)
    report = {"parameters": count, "device": device, "initialized_from": str(args.initialize_from),
              "data": str(args.data), "optimizer": "fresh AdamW for new board task",
              "evaluation": "sampled board positions; not comparable to full history-only holdout",
              "baseline": evaluate(model, loaders["validation"], device), "epochs": []}

    def save_report():
        temp = args.output / "progress.json.tmp"
        temp.write_text(json.dumps(report, indent=2) + "\n")
        temp.replace(args.output / "progress.json")

    save_report()
    print(f"Device: {device}; parameters: {count:,}; baseline: {report['baseline']}", flush=True)
    for epoch in range(1, args.legality_epochs + args.gm_epochs + 1):
        phase = "legality" if epoch <= args.legality_epochs else "gm_plus_legality"
        model.train()
        total_loss = total = 0
        for step, (tokens, labels, targets) in enumerate(loaders["train"], 1):
            tokens, labels, targets = tokens.to(device), labels.to(device), targets.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits, moves = model(tokens)
            loss = balanced_legality_loss(logits, labels)
            if phase == "gm_plus_legality":
                loss = loss + F.cross_entropy(moves, targets)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1)
            optimizer.step()
            total_loss += loss.item() * len(tokens)
            total += len(tokens)
            if step == 1 or step % 100 == 0:
                print(f"epoch {epoch} {phase} step {step}/{len(loaders['train'])} loss {loss.item():.4f}", flush=True)
        metrics = evaluate(model, loaders["validation"], device)
        path = args.output / f"epoch-{epoch}.pt"
        with path.open("xb") as output:
            torch.save({"format": "board-legality-v1", "model": model.state_dict(),
                        "config": source["config"], "vocab": VOCAB,
                        "optimizer": optimizer.state_dict(), "epoch": epoch,
                        "phase": phase, "metrics": metrics}, output)
        report["epochs"].append({"epoch": epoch, "phase": phase, "checkpoint": str(path),
                                 "training_loss": total_loss / total, "metrics": metrics})
        save_report()
        print(f"epoch {epoch} {phase}: {json.dumps(metrics)}; saved {path}", flush=True)
        if metrics["gm_head_raw_legality"] >= .95 and metrics["gm_head_exact_move_accuracy"] >= .8:
            report["stopped_reason"] = "Targets reached on sampled validation; full validation required"
            save_report()
            break
    print(f"Finished; evidence: {args.output / 'progress.json'}", flush=True)


if __name__ == "__main__":
    main()
