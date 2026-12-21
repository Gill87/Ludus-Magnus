"""Deterministic rules-only output filtering; no search or weight updates."""

import torch

from ludus_magnus.tokenizer import TOKEN_TO_ID, VOCAB


@torch.inference_mode()
def select_legal_move(logits, board):
    """Return the highest-scoring legal move, or None when none exists.

    Token-ID order breaks ties deterministically, matching raw argmax.
    The original logits are never modified. Invalid legal scores fail closed.
    """
    if logits.ndim != 1 or logits.numel() != len(VOCAB):
        raise ValueError("Expected one score per vocabulary token")
    moves = {TOKEN_TO_ID[move.uci()]: move for move in board.legal_moves}
    if not moves:
        return None
    ids = torch.tensor(sorted(moves), dtype=torch.long, device=logits.device)
    legal_scores = logits[ids]
    if not torch.isfinite(legal_scores).all():
        raise ValueError("Model returned non-finite legal-move scores")
    return moves[int(ids[legal_scores.argmax()])]
