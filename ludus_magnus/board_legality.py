"""Board adapter and exhaustive legal-move supervision for the existing trunk."""

import chess
import torch
from torch import nn
from torch.nn import functional as F

from ludus_magnus.model import ChessTransformer
from ludus_magnus.tokenizer import TOKEN_TO_ID, VOCAB


def board_tokens(board):
    # Squares are always a1..h8, independent of side to move.
    squares = [
        0 if (piece := board.piece_at(square)) is None
        else piece.piece_type + (0 if piece.color == chess.WHITE else 6)
        for square in chess.SQUARES
    ]
    rights = sum(
        int(allowed) << bit for bit, allowed in enumerate((
            board.has_kingside_castling_rights(chess.WHITE),
            board.has_queenside_castling_rights(chess.WHITE),
            board.has_kingside_castling_rights(chess.BLACK),
            board.has_queenside_castling_rights(chess.BLACK),
        ))
    )
    return squares + [
        13 + int(board.turn), 15 + rights,
        31 + (board.ep_square if board.ep_square is not None else 64), 96,
    ]


def legal_ids(board):
    return [TOKEN_TO_ID[move.uci()] for move in board.legal_moves]


class BoardLegalityModel(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.trunk = ChessTransformer(**config)
        self.board_embedding = nn.Embedding(97, config["dimension"])
        self.legality_head = nn.Linear(config["dimension"], len(VOCAB))

    def forward(self, tokens):
        positions = torch.arange(tokens.size(1), device=tokens.device)
        x = self.board_embedding(tokens) + self.trunk.position_embedding(positions)
        mask = torch.ones_like(tokens, dtype=torch.bool)
        for block in self.trunk.blocks:
            x = block(x, mask)
        summary = self.trunk.final_norm(x[:, -1])
        return self.legality_head(summary), self.trunk.move_scores(summary)


def balanced_legality_loss(logits, labels):
    # Equal weight to positive and negative sets *per position*. Predicting
    # "illegal" for everything must not yield a deceptively small loss.
    losses = F.binary_cross_entropy_with_logits(logits, labels, reduction="none")
    positive = (losses * labels).sum(1) / labels.sum(1).clamp_min(1)
    negative = (losses * (1 - labels)).sum(1) / (1 - labels).sum(1)
    return ((positive + negative) / 2).mean()


def tensor_batch(rows):
    labels = torch.zeros(len(rows), len(VOCAB))
    for index, row in enumerate(rows):
        labels[index, row["legal_ids"]] = 1
    return (
        torch.tensor([row["tokens"] for row in rows]),
        labels,
        torch.tensor([row["target"] for row in rows]),
    )
