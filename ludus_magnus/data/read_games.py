"""Read PGN games and display examples for a next-move predictor."""

import argparse
from pathlib import Path

import chess.pgn


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pgn", nargs="?", type=Path,
                        default=Path(__file__).resolve().parents[2] / "data" / "games.pgn")
    parser.add_argument("--examples", type=int, default=5,
                        help="number of examples to show per game (default: 5)")
    args = parser.parse_args()
    if args.examples < 0:
        parser.error("--examples must be non-negative")

    game_count = 0
    move_count = 0
    with args.pgn.open(encoding="utf-8") as pgn:
        while game := chess.pgn.read_game(pgn):
            if game.errors:
                raise ValueError(f"PGN error in game {game_count + 1}: {game.errors}")
            if game.headers.get("Variant", "Standard") not in ("Standard", "Chess"):
                raise ValueError("Only standard chess games are supported")
            if game.headers.get("FEN"):
                raise ValueError("Games with custom starting positions are not supported")

            game_count += 1
            moves = [move.uci() for move in game.mainline_moves()]
            move_count += len(moves)
            print(f"\nGame {game_count}: {game.headers['White']} vs {game.headers['Black']}")
            print(f"Result: {game.headers['Result']} | Individual moves: {len(moves)}")
            print("UCI:", " ".join(moves))
            print("Next-move examples:")
            for i, target in enumerate(moves[:args.examples]):
                history = " ".join(["<BOS>", *moves[:i]])
                print(f"  Input: {history:<35} Target: {target}")

    print(f"\nTotal: {game_count} games, {move_count} individual moves.")
    if not game_count:
        raise ValueError("No games found in PGN file")


if __name__ == "__main__":
    main()
