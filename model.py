"""A small decoder-only chess transformer with one attention head per block."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from tokenizer import VOCAB


class CausalAttention(nn.Module):
    def __init__(self, dimension, dropout):
        super().__init__()
        self.query = nn.Linear(dimension, dimension, bias=False)
        self.key = nn.Linear(dimension, dimension, bias=False)
        self.value = nn.Linear(dimension, dimension, bias=False)
        self.output = nn.Linear(dimension, dimension)
        self.dropout = nn.Dropout(dropout)
        self.scale = math.sqrt(dimension)

    def forward(self, x, attention_mask):
        length = x.size(1)
        q, k, v = self.query(x), self.key(x), self.value(x)
        scores = q @ k.transpose(-2, -1) / self.scale
        future = torch.ones(length, length, device=x.device, dtype=torch.bool).triu(1)
        scores = scores.masked_fill(future, float("-inf"))
        # Mask padded keys as well as future positions.
        scores = scores.masked_fill(~attention_mask[:, None, :].bool(), float("-inf"))
        weights = self.dropout(F.softmax(scores, dim=-1))
        return self.output(weights @ v)


class TransformerBlock(nn.Module):
    def __init__(self, dimension, dropout):
        super().__init__()
        self.attention_norm = nn.LayerNorm(dimension)
        self.attention = CausalAttention(dimension, dropout)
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
    def __init__(self, dimension=128, layers=2, max_length=512, dropout=0.1):
        super().__init__()
        self.max_length = max_length
        self.token_embedding = nn.Embedding(len(VOCAB), dimension)
        self.position_embedding = nn.Embedding(max_length, dimension)
        self.blocks = nn.ModuleList(TransformerBlock(dimension, dropout) for _ in range(layers))
        self.final_norm = nn.LayerNorm(dimension)
        self.move_scores = nn.Linear(dimension, len(VOCAB))

    def forward(self, input_ids, attention_mask=None):
        batch, length = input_ids.shape
        if length > self.max_length:
            raise ValueError(f"Sequence length {length} exceeds {self.max_length}")
        if attention_mask is None:
            attention_mask = torch.ones((batch, length), dtype=torch.bool, device=input_ids.device)
        positions = torch.arange(length, device=input_ids.device)
        x = self.token_embedding(input_ids) + self.position_embedding(positions)
        for block in self.blocks:
            x = block(x, attention_mask)
        return self.move_scores(self.final_norm(x))
