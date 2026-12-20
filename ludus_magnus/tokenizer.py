"""A fixed, deterministic vocabulary for standard UCI moves."""

import chess

SPECIAL = ("<PAD>", "<BOS>", "<EOS>")
SQUARES = tuple(chess.SQUARE_NAMES)
MOVES = tuple(a + b for a in SQUARES for b in SQUARES if a != b)
PROMOTIONS = tuple(
    f"{chess.square_name(chess.square(f, rank))}{chess.square_name(chess.square(t, dest))}{piece}"
    for rank, dest in ((6, 7), (1, 0))
    for f in range(8) for t in range(8) if abs(f - t) <= 1
    for piece in "qrbn"
)
VOCAB = SPECIAL + MOVES + PROMOTIONS
TOKEN_TO_ID = {token: index for index, token in enumerate(VOCAB)}
PAD, BOS, EOS = (TOKEN_TO_ID[token] for token in SPECIAL)
IGNORE = -100


def encode(tokens):
    return [TOKEN_TO_ID[token] for token in tokens]


def decode(ids):
    if any(not isinstance(i, int) or i < 0 or i >= len(VOCAB) for i in ids):
        raise ValueError("Invalid token ID")
    return [VOCAB[i] for i in ids]
