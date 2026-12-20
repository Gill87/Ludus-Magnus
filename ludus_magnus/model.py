"""A small decoder-only chess transformer with configurable attention heads."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from ludus_magnus.tokenizer import VOCAB


class CausalAttention(nn.Module):
    def __init__(self, dimension, dropout, heads=1):
        super().__init__()
        self.query = nn.Linear(dimension, dimension, bias=False)
        self.key = nn.Linear(dimension, dimension, bias=False)
        self.value = nn.Linear(dimension, dimension, bias=False)
        self.output = nn.Linear(dimension, dimension)
        self.dropout = nn.Dropout(dropout)
        self.set_heads(heads)

    def set_heads(self, heads):
        if heads < 1 or self.query.out_features % heads:
            raise ValueError("Heads must be positive and divide the model dimension")
        self.heads = heads
        self.scale = math.sqrt(self.query.out_features // heads)

    def forward(self, x, attention_mask):
        length = x.size(1)
        q, k, v = self.query(x), self.key(x), self.value(x)
        if self.heads != 1:
            batch, _, dimension = x.shape
            q, k, v = (
                t.reshape(batch, length, self.heads, dimension // self.heads).transpose(1, 2)
                for t in (q, k, v)
            )
        scores = q @ k.transpose(-2, -1) / self.scale
        future = torch.ones(length, length, device=x.device, dtype=torch.bool).triu(1)
        scores = scores.masked_fill(future, float("-inf"))
        # Mask padded keys as well as future positions.
        key_mask = attention_mask[:, None, :].bool()
        if self.heads != 1:
            key_mask = key_mask[:, None]
        scores = scores.masked_fill(~key_mask, float("-inf"))
        weights = self.dropout(F.softmax(scores, dim=-1))
        attended = weights @ v
        if self.heads != 1:
            attended = attended.transpose(1, 2).contiguous().reshape(batch, length, dimension)
        return self.output(attended)


class TransformerBlock(nn.Module):
    def __init__(self, dimension, dropout, heads=1):
        super().__init__()
        self.attention_norm = nn.LayerNorm(dimension)
        self.attention = CausalAttention(dimension, dropout, heads)
        self.feedforward_norm = nn.LayerNorm(dimension)
        self.feedforward = nn.Sequential(
            nn.Linear(dimension, 4 * dimension),
            nn.GELU(),
            nn.Linear(4 * dimension, dimension),
            nn.Dropout(dropout),
        )

    def forward(self, x, attention_mask):
        x = x + self.attention(self.attention_norm(x), attention_mask)
        return x + self.feedforward(self.feedforward_norm(x))


class ChessTransformer(nn.Module):
    def __init__(self, dimension=128, layers=2, max_length=512, dropout=0.1,
                 board_tracking=False, heads=1):
        super().__init__()
        self.max_length = max_length
        self.token_embedding = nn.Embedding(len(VOCAB), dimension)
        self.position_embedding = nn.Embedding(max_length, dimension)
        self.blocks = nn.ModuleList(TransformerBlock(dimension, dropout, heads) for _ in range(layers))
        self.final_norm = nn.LayerNorm(dimension)
        self.move_scores = nn.Linear(dimension, len(VOCAB))
        if board_tracking:
            self.enable_board_tracking()

    def enable_board_tracking(self):
        """Auxiliary readouts only; neither inputs nor move scores change."""
        if not hasattr(self, "board_heads"):
            dimension = self.token_embedding.embedding_dim
            self.board_heads = nn.ModuleDict({
                "pieces": nn.Linear(dimension, 64 * 13),
                "turn": nn.Linear(dimension, 2),
                "castling": nn.Linear(dimension, 4),
                "en_passant": nn.Linear(dimension, 65),
            }).to(self.token_embedding.weight.device)

    def hidden_states(self, input_ids, attention_mask=None):
        batch, length = input_ids.shape
        if length > self.max_length:
            raise ValueError(f"Sequence length {length} exceeds {self.max_length}")
        if attention_mask is None:
            attention_mask = torch.ones((batch, length), dtype=torch.bool, device=input_ids.device)
        positions = torch.arange(length, device=input_ids.device)
        x = self.token_embedding(input_ids) + self.position_embedding(positions)
        for block in self.blocks:
            x = block(x, attention_mask)
        return self.final_norm(x)

    def forward(self, input_ids, attention_mask=None, return_hidden=False):
        hidden = self.hidden_states(input_ids, attention_mask)
        scores = self.move_scores(hidden)
        return (scores, hidden) if return_hidden else scores
