"""Fetch a small, high-rated sample from the Lichess masters explorer."""

import argparse
import io
import json
from pathlib import Path
from urllib.request import Request, urlopen

import chess.pgn

BASE = "https://explorer.lichess.ovh/masters"


def fetch(url):
    request = Request(url, headers={"User-Agent": "LudusMagnusChessLearning/0.1"})
    with urlopen(request, timeout=30) as response:
        return response.read().decode("utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parents[2] / "data" / "masters_sample.pgn")
    parser.add_argument("--min-rating", type=int, default=2700)
    args = parser.parse_args()

    if args.output.exists():
        parser.error(f"{args.output} already exists; choose a different output path")

    listing = json.loads(fetch(f"{BASE}?topGames=15&moves=0"))
    selected = [
        game for game in listing["topGames"]
        if game["white"].get("rating", 0) >= args.min_rating
        and game["black"].get("rating", 0) >= args.min_rating
    ]
    records = []
    seen = set()
    for item in selected:
        game_id = item["id"]
        if game_id in seen:
            continue
        text = fetch(f"{BASE}/pgn/{game_id}")
        game = chess.pgn.read_game(io.StringIO(text))
        if not game or game.errors or game.headers.get("LichessId") != game_id:
            raise ValueError(f"Invalid PGN returned for {game_id}")
        if game.headers.get("FEN") or not list(game.mainline_moves()):
            raise ValueError(f"Unsupported or empty game {game_id}")
        seen.add(game_id)
        records.append(text.strip())

    if not records:
        raise ValueError("No games matched the rating threshold")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as output:
        output.write("\n\n".join(records) + "\n")
    print(f"Saved {len(records)} unique games to {args.output}")


if __name__ == "__main__":
    main()
