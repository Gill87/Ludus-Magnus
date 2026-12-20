"""Fixed-position before/after teacher agreement and filtered move-quality probes."""

import argparse
import json
from pathlib import Path
import statistics

import chess
import chess.engine
import torch

from ludus_magnus.evaluation.estimate_strength import choose_move
from ludus_magnus.play import load_model
from ludus_magnus.tokenizer import VOCAB


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--before", type=Path, required=True)
    parser.add_argument("--after", type=Path, required=True)
    parser.add_argument("--positions", type=Path, required=True)
    parser.add_argument("--engine", default="/opt/homebrew/bin/stockfish")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--nodes", type=int, default=50000)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose new output")
    rows = [json.loads(line) for line in args.positions.read_text().splitlines()]
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    results = {"note": "Centipawn regret is a limited-search proxy, not a proven move value. Filtered choice quality and unfiltered legality reported separately.", "models": {}}
    with chess.engine.SimpleEngine.popen_uci(args.engine) as engine:
        engine.configure({"Threads": 1, "Hash": 64, "UCI_LimitStrength": False, "Skill Level": 20})
        for name, path in (("before", args.before), ("after", args.after)):
            model = load_model(path).to(device)
            records = []
            for index, row in enumerate(rows):
                teacher = row["teacher"]
                board = chess.Board()
                for token in row["input_ids"][1:teacher["position"] + 1]:
                    board.push_uci(VOCAB[token])
                assert board.fen(en_passant="fen") == teacher["fen"]
                move, raw, raw_illegal = choose_move(model, board, "filtered", device)
                engine.configure({"Clear Hash": None})
                info = engine.analyse(board, chess.engine.Limit(nodes=args.nodes), root_moves=[move])
                cp = info["score"].pov(board.turn).score(mate_score=10000)
                regret = max(0, teacher["centipawns"][0] - cp)
                records.append({
                    "game_id": row["game_id"], "raw_prediction": raw,
                    "raw_legal": not raw_illegal,
                    "raw_matches_teacher_best": raw == VOCAB[teacher["move_ids"][0]],
                    "filtered_move": move.uci(), "filtered_regret_cp": regret,
                    "teacher_reference_cp": teacher["centipawns"][0], "candidate_cp": cp,
                })
                if (index + 1) % 100 == 0:
                    print(f"Quality probe {name}: {index+1}/{len(rows)}", flush=True)
            n = len(records)
            results["models"][name] = {
                "checkpoint": str(path), "positions": n,
                "raw_legality": sum(r["raw_legal"] for r in records) / n,
                "teacher_top1_accuracy": sum(r["raw_matches_teacher_best"] for r in records) / n,
                "filtered_mean_regret_cp": statistics.mean(r["filtered_regret_cp"] for r in records),
                "filtered_median_regret_cp": statistics.median(r["filtered_regret_cp"] for r in records),
                "filtered_blunder_proxy_rate_200cp": sum(r["filtered_regret_cp"] >= 200 for r in records) / n,
                "examples": records,
            }
            del model
            if device == "mps":
                torch.mps.empty_cache()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as output:
        json.dump(results, output, indent=2)
        output.write("\n")
    print(json.dumps({name: {k: v for k, v in data.items() if k != "examples"}
                      for name, data in results["models"].items()}, indent=2), flush=True)


if __name__ == "__main__":
    main()
