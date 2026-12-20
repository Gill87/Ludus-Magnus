"""Resumable Lichess GM/IM-winner corpus, with separate holdouts and provenance."""

import argparse
from collections import Counter
import datetime
import hashlib
import json
from pathlib import Path
import shutil
import sqlite3
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

import chess.pgn

from ludus_magnus.data.prepare_data import make_example, result_matches_board


def validate_collection_settings(previous, current):
    """Allow changing only the requested count when reusing a collection."""
    if {k: v for k, v in previous.items() if k != "target"} != {
        k: v for k, v in current.items() if k != "target"
    }:
        raise ValueError("Collection settings differ; choose a new directory")


def request(url):
    # Sequential requests; back off on 429 rather than creating more traffic.
    for attempt in range(6):
        try:
            return urllib.request.urlopen(urllib.request.Request(url, headers={
                "User-Agent": "LudusMagnus-research/1.0",
            }), timeout=180)
        except urllib.error.HTTPError as error:
            if error.code not in (429, 500, 502, 503, 504) or attempt == 5:
                raise
            time.sleep(max(60, int(error.headers.get("Retry-After", "60"))) * (attempt + 1))


def eligible_example(game, source, max_length=512):
    headers = game.headers
    result = headers.get("Result")
    if result not in ("1-0", "0-1"):
        return None, "non_decisive"
    winner = "White" if result == "1-0" else "Black"
    if headers.get(winner + "Title") not in ("GM", "IM"):
        return None, "winner_not_gm_im"
    if game.errors or headers.get("FEN") or headers.get("Variant", "Standard") not in ("Standard", "Chess"):
        return None, "unsupported_or_parse_error"
    moves = [move.uci() for move in game.mainline_moves()]
    if not moves or len(moves) + 1 > max_length:
        return None, "empty_or_over_context"
    if not result_matches_board(game.end().board(), result):
        return None, "result_conflict"
    key = hashlib.sha256(" ".join(moves).encode()).hexdigest()
    return {
        "game_id": key, "lichess_game_id": headers.get("GameId"),
        "white": headers.get("White"), "black": headers.get("Black"),
        "white_title": headers.get("WhiteTitle"), "black_title": headers.get("BlackTitle"),
        "result": result, "winner_title": headers[winner + "Title"],
        "source": headers.get("Site"), "export_url": source,
        "utc_date": headers.get("UTCDate"), "time_control": headers.get("TimeControl"),
        **make_example(moves, result),
    }, None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--base-data", type=Path, required=True)
    parser.add_argument("--target", type=int, default=1_000_000)
    parser.add_argument("--page-size", type=int, default=10_000)
    parser.add_argument("--resume-model", type=Path,
                        help="after completing corpus, continue winner-only training for one epoch")
    parser.add_argument("--training-output", type=Path)
    parser.add_argument("--legality-weight", type=float, default=0.0,
                        help="positive: queue joint winner imitation plus legality penalty")
    args = parser.parse_args()
    if min(args.target, args.page_size) < 1 or args.legality_weight < 0 or bool(args.resume_model) != bool(args.training_output):
        parser.error("Positive sizes and both training arguments required")
    args.output.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(args.output / "collection.sqlite")
    db.execute("CREATE TABLE IF NOT EXISTS games (id TEXT PRIMARY KEY, result TEXT, split TEXT, row TEXT)")
    db.execute("CREATE TABLE IF NOT EXISTS pages (user TEXT, until_ms INTEGER, next_ms INTEGER, raw TEXT, PRIMARY KEY(user, until_ms))")
    original = args.base_data / "validation.jsonl"
    original_hash = hashlib.sha256(original.read_bytes()).hexdigest()
    settings = {"target": args.target, "page_size": args.page_size,
                "original_validation_sha256": original_hash,
                "prior_training_sha256": hashlib.sha256((args.base_data / "train.jsonl").read_bytes()).hexdigest(),
                "title_policy": "winning player must carry GM or IM PGN title; opponent unrestricted",
                "speed_policy": "rated standard bullet/blitz/rapid/classical; no ultrabullet or variants"}
    manifest = args.output / "collection_plan.json"
    if manifest.exists():
        previous = json.loads(manifest.read_text())
        validate_collection_settings(previous, settings)
        if previous["target"] != settings["target"]:
            print(f"Collection target changed: {previous['target']:,} -> {settings['target']:,}; reusing collected games", flush=True)
    manifest.write_text(json.dumps(settings, indent=2) + "\n")
    for line in original.read_text().splitlines():
        row = json.loads(line)
        db.execute("INSERT OR IGNORE INTO games VALUES (?, ?, 'original_holdout', NULL)",
                   (row["game_id"], row["result"]))
    with (args.base_data / "train.jsonl").open() as source:
        for line in source:
            row = json.loads(line)
            db.execute("INSERT OR IGNORE INTO games VALUES (?, ?, 'prior_training', NULL)",
                       (row["game_id"], row["result"]))
    db.commit()
    players_file = args.output / "players.json"
    if players_file.exists():
        players = json.loads(players_file.read_text())
    else:
        players = {}
        for speed in ("blitz", "rapid", "classical", "bullet"):
            with request(f"https://lichess.org/api/player/top/200/{speed}") as response:
                for user in json.load(response)["users"]:
                    if user.get("title") in ("GM", "IM"):
                        players[user["id"]] = user["title"]
        players_file.write_text(json.dumps(players, indent=2) + "\n")
    if not players:
        raise ValueError("No GM/IM accounts discovered")
    print(f"Discovered {len(players)} GM/IM accounts from public leaderboards", flush=True)
    raw_dir = args.output / "exports"
    raw_dir.mkdir(exist_ok=True)
    excluded = Counter()

    def count():
        return db.execute("SELECT count(*) FROM games WHERE split='train'").fetchone()[0]

    until_by_user = {}
    for user in players:
        previous = db.execute("SELECT min(next_ms) FROM pages WHERE user=?", (user,)).fetchone()[0]
        until_by_user[user] = previous if previous is not None else 0
    while count() < args.target:
        progressed = False
        for user in sorted(players):
            if count() >= args.target:
                break
            until = until_by_user[user]
            if until == -1:
                continue
            params = {"max": args.page_size, "rated": "true",
                      "perfType": "bullet,blitz,rapid,classical", "clocks": "false",
                      "evals": "false", "opening": "false", "sort": "dateDesc",
                      "ongoing": "false", "finished": "true"}
            if until:
                params["until"] = until
            url = f"https://lichess.org/api/games/user/{urllib.parse.quote(user)}?{urllib.parse.urlencode(params)}"
            raw = raw_dir / f"{user}-{until}.pgn"
            if not raw.exists():
                temporary = raw.with_suffix(".pgn.partial")
                print(f"Downloading {user}, cutoff {until}; accepted training games {count():,}", flush=True)
                with request(url) as response, temporary.open("wb") as out:
                    shutil.copyfileobj(response, out)
                temporary.replace(raw)
            read = accepted = 0
            oldest = None
            with raw.open() as source:
                while game := chess.pgn.read_game(source):
                    read += 1
                    date, clock = game.headers.get("UTCDate"), game.headers.get("UTCTime")
                    if not date or not clock:
                        raise ValueError("Export lacks pagination timestamps")
                    stamp = int(datetime.datetime.strptime(date + " " + clock, "%Y.%m.%d %H:%M:%S")
                                .replace(tzinfo=datetime.timezone.utc).timestamp() * 1000)
                    oldest = stamp if oldest is None else min(stamp, oldest)
                    row, reason = eligible_example(game, url)
                    if reason:
                        excluded[reason] += 1
                        continue
                    existing = db.execute("SELECT result, split FROM games WHERE id=?", (row["game_id"],)).fetchone()
                    if existing:
                        if existing[0] != row["result"]:
                            # Short resigned games can have identical moves but
                            # opposite winners. Exclude both from the new corpus.
                            # Never modify the prior training/validation files.
                            if existing[1] in ("train", "new_holdout"):
                                db.execute("UPDATE games SET split='conflicted', row=NULL WHERE id=?",
                                           (row["game_id"],))
                            excluded["conflicting_duplicate_excluded"] += 1
                        excluded["duplicate_or_prior_dataset"] += 1
                        continue
                    split = "new_holdout" if int(row["game_id"][:8], 16) % 100 == 0 else "train"
                    db.execute("INSERT INTO games VALUES (?, ?, ?, ?)",
                               (row["game_id"], row["result"], split, json.dumps(row, separators=(",", ":"))))
                    accepted += split == "train"
                    if read % 1000 == 0:
                        db.commit()
            next_ms = -1 if read < args.page_size else oldest - 1
            if read >= args.page_size and oldest is None:
                raise ValueError("Missing pagination bound")
            db.execute("INSERT OR REPLACE INTO pages VALUES (?, ?, ?, ?)", (user, until, next_ms, str(raw)))
            db.commit()
            until_by_user[user] = next_ms
            progressed |= read > 0
            stats = {**settings, "training_games": count(),
                     "new_holdout_games": db.execute("SELECT count(*) FROM games WHERE split='new_holdout'").fetchone()[0],
                     "excluded_this_execution": dict(excluded), "complete": count() >= args.target}
            (args.output / "collection_progress.json").write_text(json.dumps(stats, indent=2) + "\n")
            print(f"{user}: read {read:,}, added {accepted:,}; training total {count():,}", flush=True)
        if not progressed:
            raise RuntimeError("Available account histories exhausted before target; corpus preserved")
    # Stable hash ordering interleaves account exports without loading 1M games into RAM.
    for split, filename in (("train", "train.jsonl"), ("new_holdout", "new_validation.jsonl")):
        path = args.output / filename
        with path.with_suffix(".jsonl.tmp").open("w") as output:
            for (row,) in db.execute("SELECT row FROM games WHERE split=? ORDER BY id", (split,)):
                output.write(row + "\n")
        path.with_suffix(".jsonl.tmp").replace(path)
    shutil.copyfile(original, args.output / "validation.jsonl")
    assert hashlib.sha256((args.output / "validation.jsonl").read_bytes()).hexdigest() == original_hash
    print(f"COMPLETE: {count():,} training games; original and new validation kept separate", flush=True)
    if args.resume_model:
        import torch
        from ludus_magnus.evaluation.evaluate import evaluate
        from ludus_magnus.training.train import load_games
        from ludus_magnus.play import load_model
        model = load_model(args.resume_model)
        if any(block.attention.heads != 1 for block in model.blocks):
            raise ValueError("Requested starting checkpoint is not one-head")
        if sum(p.numel() for p in model.parameters()) >= 1_000_000_000:
            raise ValueError("Parameter stop limit reached")
        if args.training_output.exists():
            raise ValueError("Training output exists; refusing to overwrite")
        args.training_output.parent.mkdir(parents=True, exist_ok=True)
        device = "mps" if torch.backends.mps.is_available() else "cpu"
        model.to(device)
        baseline = {
            name: evaluate(model, load_games(args.output / f"{name}.jsonl", model.max_length), 4, device)
            for name in ("validation", "new_validation")
        }
        from ludus_magnus.board_tracking import evaluate_board
        from ludus_magnus.history_legality import label_game
        board_validation = [label_game(game, track_board=True) for game in
                            load_games(args.output / "validation.jsonl", model.max_length)]
        baseline["board_tracking_original_holdout"] = evaluate_board(model, board_validation, 4, device)
        (args.training_output.parent / f"{args.training_output.stem}-baseline.json").write_text(json.dumps(baseline, indent=2) + "\n")
        del model
        if device == "mps":
            torch.mps.empty_cache()
        training_checkpoint = args.training_output
        if args.legality_weight:
            joint_directory = args.training_output.parent / "joint"
            command = [
                sys.executable, "-u", "-m", "ludus_magnus.training.train_joint",
                "--resume", str(args.resume_model), "--data", str(args.output),
                "--epochs", "1", "--output", str(joint_directory),
                "--legality-weight", str(args.legality_weight), "--board-weight", "0",
            ]
            training_checkpoint = joint_directory / "epoch-1.pt"
        else:
            command = [
                sys.executable, "-u", "-m", "ludus_magnus.training.train",
                "--resume", str(args.resume_model), "--data", str(args.output),
                "--epochs", "1", "--output", str(args.training_output),
            ]
        (args.training_output.parent / "training_plan.json").write_text(json.dumps({
            "command": command, "checkpoint": str(training_checkpoint),
            "legality_weight": args.legality_weight, "board_weight": 0,
            "imitation_targets": "winning GM/IM moves only",
            "legality_scope": "winner-target positions only",
        }, indent=2) + "\n")
        subprocess.run(command, check=True)
        # Record both full original benchmark and fresh online-game holdout.
        model = load_model(training_checkpoint)
        device = "mps" if torch.backends.mps.is_available() else "cpu"
        model.to(device)
        metrics = {}
        for name in ("validation", "new_validation"):
            metrics[name] = evaluate(model, load_games(args.output / f"{name}.jsonl", model.max_length), 4, device)
        metrics["board_tracking_original_holdout"] = evaluate_board(model, board_validation, 4, device)
        (args.training_output.parent / f"{args.training_output.stem}-evaluation.json").write_text(json.dumps(metrics, indent=2) + "\n")
        print(json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
