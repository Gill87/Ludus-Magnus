# Ludus Magnus

A learning project to build a chess-playing language model from scratch.

## First data pipeline

This first step reads real games and shows how to turn their moves into
next-move prediction examples. It does not train a model yet.

The two sample games are Carlsen–Nakamura and Nakamura–Carlsen, sourced from
the Lichess masters database:

- https://explorer.lichess.ovh/masters/pgn/dfYKaW8J
- https://explorer.lichess.ovh/masters/pgn/bjSF8DMw

## Run

From this folder, create a virtual environment and install the dependency:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python read_games.py
```

Try `python read_games.py --examples 10` to see more examples, or provide
another PGN file: `python read_games.py path/to/games.pgn`.

Each example consists of moves so far (starting with `<BOS>`) and the next
move as the target. UCI moves alternate between players. The parser rejects
games with parsing errors, variants, or custom starting positions.

Two games are only enough to test the pipeline. A real training set needs many
more games, with whole games held out for validation.
