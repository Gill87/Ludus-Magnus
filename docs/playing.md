# Play the restored model with legal output

From the repository root:

```sh
python -m ludus_magnus.play
```

Open http://127.0.0.1:8765. You play White; the model plays Black.
The default checkpoint is the unchanged restored model:

`checkpoints/king_safety_comparison_v1/king_safety/epoch-2.pt`

SHA256: `db6b039dca9ba88cd1851a8f0e96253e203317a855e79548b328c64079c4c938`

Weights and datasets remain local; they are not downloaded from GitHub.
Use `--checkpoint /path/to/checkpoint.pt` or `--port 8766` as needed.

## Rules-only legality layer

`ludus_magnus.legality.select_legal_move` asks python-chess for all legal moves
and returns the one with the model's highest score. It handles checks,
castling rights, en passant, and promotions. Ties use token-ID order.
It never mutates the logits or weights. If no legal move exists it returns
`None`; malformed or non-finite legal scores raise an error instead of
returning an invalid move. The server stops on game-over/context-limit errors.

This layer performs no strategic search or Stockfish evaluation. It guarantees
legal selections when a prediction succeeds, not strong play or learned
100% raw legality. The model still reads only the move history; board state
is used by the external filter, not fed into the network.

The UI displays the playing policy, unfiltered top-five probabilities, and
any rejected raw prediction together with its replacement. API predictions
include `raw_move`, `raw_legal`, `filtered`, and the selected `move`.
Probabilities cover the full vocabulary, not just legal moves.

## Raw diagnostic mode

```sh
python -m ludus_magnus.play --raw
```

This disables the filter and stops the game if the raw prediction is illegal.
`--legal-filter` remains accepted explicitly, but filtering is already the
default. Existing raw benchmark evaluation is unchanged; filtered game legality
must never be reported as the model's learned/raw legality.
