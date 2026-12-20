"""Local raw/filtered matches against Stockfish's approximate UCI_Elo anchors."""

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import shutil
import time

import chess
import chess.engine
import chess.pgn
import torch

from ludus_magnus.play import load_model
from ludus_magnus.tokenizer import BOS, TOKEN_TO_ID, VOCAB


OPENINGS = [
    [],
    ["e2e4", "e7e5", "g1f3", "b8c6"],
    ["e2e4", "c7c5", "g1f3", "d7d6"],
    ["e2e4", "e7e6", "d2d4", "d7d5"],
    ["e2e4", "c7c6", "d2d4", "d7d5"],
    ["d2d4", "d7d5", "c2c4", "e7e6"],
    ["d2d4", "g8f6", "c2c4", "g7g6"],
    ["c2c4", "e7e5", "b1c3", "g8f6"],
    ["g1f3", "d7d5", "g2g3", "g8f6"],
    ["d2d4", "f7f5", "g2g3", "g8f6"],
]


@torch.inference_mode()
def choose_move(model, board, mode, device):
    ids = [BOS] + [TOKEN_TO_ID[m.uci()] for m in board.move_stack]
    if len(ids) > model.max_length:
        raise ValueError("History exceeds model context")
    scores = model(torch.tensor([ids], device=device))[0, -1]
    raw_id = int(scores.argmax())
    raw_token = VOCAB[raw_id]
    legal = {m.uci(): m for m in board.legal_moves}
    if mode == "raw":
        return legal.get(raw_token), raw_token, raw_token not in legal
    if mode != "filtered":
        raise ValueError("Unknown playing mode")
    ids = torch.tensor([TOKEN_TO_ID[uci] for uci in legal], device=device)
    selected = int(ids[scores[ids].argmax()])
    return legal[VOCAB[selected]], raw_token, raw_token not in legal


def expected_score(rating, anchors):
    return sum(1 / (1 + 10 ** max(-20, min(20, (anchor - rating) / 400)))
               for anchor in anchors) / len(anchors)


def rating_for_score(score, anchors):
    if score <= 0 or score >= 1:
        return None
    lo, hi = min(anchors) - 10000., max(anchors) + 10000.
    for _ in range(100):
        mid = (lo + hi) / 2
        if expected_score(mid, anchors) < score:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def performance(games):
    anchors = [g["opponent_configured_elo"] for g in games]
    n = len(games)
    points = sum(g["model_points"] for g in games)
    score = points / n
    # Approximate Wilson score interval; fractional draw scores and mixed
    # opponents mean this is descriptive, not an official rating confidence.
    z = 1.96
    center = (score + z * z / (2 * n)) / (1 + z * z / n)
    radius = z * math.sqrt(score * (1 - score) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    lower, upper = max(0., center - radius), min(1., center + radius)
    if points == 0:
        lower = 0.
        upper = 1 - .05 ** (1 / n)
    elif points == n:
        lower = .05 ** (1 / n)
        upper = 1.
    return {
        "games": n, "wins": sum(g["model_points"] == 1 for g in games),
        "draws": sum(g["model_points"] == .5 for g in games),
        "losses": sum(g["model_points"] == 0 for g in games),
        "points": points, "score": score,
        "rough_performance_rating": rating_for_score(score, anchors),
        "rough_rating_interval": [rating_for_score(lower, anchors), rating_for_score(upper, anchors)],
        "interval_note": "Approximate score-based uncertainty; excludes unknown Stockfish calibration error. All-zero/all-one scores use a one-sided bound.",
        "terminations": dict(Counter(g["termination"] for g in games)),
        "raw_illegal_model_turns": sum(g["raw_illegal_turns"] for g in games),
        "model_turns": sum(g["model_turns"] for g in games),
        "by_configured_opponent_elo": {
            str(anchor): {
                "games": sum(g["opponent_configured_elo"] == anchor for g in games),
                "points": sum(g["model_points"] for g in games if g["opponent_configured_elo"] == anchor),
            } for anchor in sorted(set(anchors))
        },
    }


def play_game(model, engine, opening, model_color, mode, anchor, move_time, max_plies, device, game_id):
    board = chess.Board()
    for token in opening:
        board.push_uci(token)
    raw_illegal = model_turns = 0
    forfeit = None
    score = None
    start = time.monotonic()
    while not board.is_game_over(claim_draw=True) and len(board.move_stack) < max_plies:
        if board.turn == model_color:
            model_turns += 1
            move, raw_token, illegal = choose_move(model, board, mode, device)
            raw_illegal += illegal
            if move is None:
                forfeit = {"move": raw_token, "fen": board.fen(), "ply": len(board.move_stack) + 1}
                score = 0.
                break
        else:
            move = engine.play(board, chess.engine.Limit(time=move_time), game=game_id).move
            if move is None or not board.is_legal(move):
                raise RuntimeError("Opponent engine returned an invalid move; match aborted")
        board.push(move)
    if forfeit:
        termination = "model_illegal_move_forfeit"
    else:
        outcome = board.outcome(claim_draw=True)
        if outcome:
            termination = outcome.termination.name.lower()
            score = .5 if outcome.winner is None else float(outcome.winner == model_color)
        else:
            termination = "ply_limit_draw"
            score = .5
    result = ("1/2-1/2" if score == .5 else
              "1-0" if (score == 1) == (model_color == chess.WHITE) else "0-1")
    record = {
        "mode": mode, "opponent_configured_elo": anchor,
        "model_color": "white" if model_color else "black",
        "opening": opening, "model_points": score, "result": result,
        "termination": termination, "forfeit": forfeit,
        "model_turns": model_turns, "raw_illegal_turns": raw_illegal,
        "plies": len(board.move_stack), "seconds": time.monotonic() - start,
        "moves": [m.uci() for m in board.move_stack],
    }
    pgn = chess.pgn.Game.from_board(board)
    pgn.headers["Event"] = "Local model strength estimate"
    pgn.headers["White"] = "Model-" + mode if model_color else "Stockfish"
    pgn.headers["Black"] = "Stockfish" if model_color else "Model-" + mode
    pgn.headers["Result"] = result
    pgn.headers["Termination"] = termination
    if forfeit:
        pgn.end().comment = "Model forfeited for illegal prediction: " + forfeit["move"]
    return record, str(pgn)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--engine", default="stockfish")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--games-per-level", type=int, default=20)
    parser.add_argument("--levels", type=int, default=5)
    parser.add_argument("--move-time", type=float, default=.1)
    parser.add_argument("--max-plies", type=int, default=400)
    args = parser.parse_args()
    if (args.output.exists() or args.games_per_level < 2 or args.games_per_level % 2
            or args.levels < 1 or args.move_time <= 0 or args.max_plies < 20):
        parser.error("New output, even games >=2, positive levels/time and max-plies >=20 required")
    engine_path = shutil.which(args.engine)
    if not engine_path:
        raise ValueError(f"Engine executable not found: {args.engine}")
    model = load_model(args.checkpoint)
    if args.max_plies >= model.max_length:
        raise ValueError("Game cap must fit whole history without truncation")
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model.to(device)
    args.output.mkdir(parents=True)
    all_games = []
    with chess.engine.SimpleEngine.popen_uci(engine_path) as engine:
        if "UCI_LimitStrength" not in engine.options or "UCI_Elo" not in engine.options:
            raise ValueError("Engine must support UCI_LimitStrength and UCI_Elo")
        option = engine.options["UCI_Elo"]
        levels = sorted({min(option.max, option.min + 200 * i) for i in range(args.levels)})
        engine.configure({"Threads": 1, "Hash": 16, "UCI_LimitStrength": True})
        plan = {
            "checkpoint": str(args.checkpoint), "checkpoint_sha256": hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
            "engine": engine.id, "engine_path": engine_path, "configured_elo_levels": levels,
            "games_per_mode": len(levels) * args.games_per_level, "engine_seconds_per_move": args.move_time,
            "model_policy": "deterministic argmax; no search", "device": device,
            "max_plies": args.max_plies, "draw_claims": "claim threefold/50-move draw whenever available",
            "cap_note": "Games reaching the ply limit are adjudicated draws; inspect this count because it can inflate estimated strength.",
            "opening_policy": "paired colors, same opening suite in both modes; repeated across anchor levels",
            "warning": "UCI_Elo values are configured anchors, not verified opponent ratings at this time control. No official Elo claim.",
        }
        (args.output / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
        print(json.dumps(plan, indent=2), flush=True)
        with (args.output / "games.jsonl").open("x") as results, (args.output / "games.pgn").open("x") as pgn_file:
            for anchor in levels:
                engine.configure({"UCI_Elo": anchor})
                for pair in range(args.games_per_level // 2):
                    opening = OPENINGS[pair % len(OPENINGS)]
                    for color in (chess.WHITE, chess.BLACK):
                        for mode in ("raw", "filtered"):
                            game_id = object()  # ucinewgame clears search state between games
                            record, pgn = play_game(model, engine, opening, color, mode, anchor,
                                                    args.move_time, args.max_plies, device, game_id)
                            all_games.append(record)
                            results.write(json.dumps(record) + "\n")
                            results.flush()
                            pgn_file.write(pgn + "\n\n")
                            pgn_file.flush()
                            summary = {
                                "plan": plan, "finished_games": len(all_games),
                                "modes": {m: performance([g for g in all_games if g["mode"] == m])
                                          for m in ("raw", "filtered") if any(g["mode"] == m for g in all_games)},
                            }
                            temporary = args.output / "progress.json.tmp"
                            temporary.write_text(json.dumps(summary, indent=2) + "\n")
                            temporary.replace(args.output / "progress.json")
                            print(f"game {len(all_games)}/{2*plan['games_per_mode']} {mode} vs {anchor}, "
                                  f"model {record['model_color']}: {record['result']} ({record['termination']})", flush=True)
    (args.output / "results.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary["modes"], indent=2), flush=True)


if __name__ == "__main__":
    main()
