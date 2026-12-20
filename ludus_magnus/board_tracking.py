"""Auxiliary board reconstruction from history, with no board input."""

import chess
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from ludus_magnus.tokenizer import IGNORE


def board_target(board):
    squares = [
        0 if (p := board.piece_at(sq)) is None else p.piece_type + (0 if p.color else 6)
        for sq in chess.SQUARES
    ]
    return bytes(squares + [
        int(board.turn),
        int(board.has_kingside_castling_rights(chess.WHITE)),
        int(board.has_queenside_castling_rights(chess.WHITE)),
        int(board.has_kingside_castling_rights(chess.BLACK)),
        int(board.has_queenside_castling_rights(chess.BLACK)),
        board.ep_square if board.ep_square is not None else 64,
    ])


def board_loss(model, hidden, targets, changed=None, changed_weight=1.0):
    heads = model.board_heads
    piece_scores = heads["pieces"](hidden).reshape(-1, 64, 13)
    losses = F.cross_entropy(piece_scores.transpose(1, 2), targets[:, :64], reduction="none")
    occupied = targets[:, :64] != 0
    weights = torch.ones_like(losses) if changed is None else 1 + changed.float() * (changed_weight - 1)
    # Balance occupied/empty squares so "everything is empty" cannot dominate.
    pieces = (
        (losses * occupied * weights).sum() / (occupied * weights).sum().clamp_min(1)
        + (losses * ~occupied * weights).sum() / (~occupied * weights).sum().clamp_min(1)
    ) / 2
    turn = F.cross_entropy(heads["turn"](hidden), targets[:, 64])
    castling = F.binary_cross_entropy_with_logits(
        heads["castling"](hidden), targets[:, 65:69].float())
    ep = F.cross_entropy(heads["en_passant"](hidden), targets[:, 69])
    return (pieces + turn + castling + ep) / 4


@torch.inference_mode()
def evaluate_board(model, games, batch_size, device):
    from ludus_magnus.history_legality import joint_batch

    model.eval()
    counts = {key: 0 for key in (
        "positions", "squares_correct", "occupied_correct", "occupied_total",
        "exact_boards", "turn_correct", "castling_exact", "ep_correct",
        "ep_present_correct", "ep_present_total",
    )}
    total_loss = 0.0
    for batch in DataLoader(games, batch_size=batch_size, collate_fn=joint_batch):
        targets = batch["board_targets"].to(device)
        hidden = model.hidden_states(batch["input_ids"].to(device),
                                     batch["attention_mask"].to(device))
        hidden = hidden[batch["board_positions"].to(device)]
        heads = model.board_heads
        pieces = heads["pieces"](hidden).reshape(-1, 64, 13).argmax(-1)
        same = pieces == targets[:, :64]
        occupied = targets[:, :64] != 0
        ep = heads["en_passant"](hidden).argmax(-1)
        present = targets[:, 69] != 64
        counts["positions"] += len(targets)
        counts["squares_correct"] += int(same.sum())
        counts["occupied_correct"] += int((same & occupied).sum())
        counts["occupied_total"] += int(occupied.sum())
        counts["exact_boards"] += int(same.all(1).sum())
        counts["turn_correct"] += int((heads["turn"](hidden).argmax(-1) == targets[:, 64]).sum())
        counts["castling_exact"] += int(((heads["castling"](hidden) >= 0)
                                        == targets[:, 65:69].bool()).all(1).sum())
        counts["ep_correct"] += int((ep == targets[:, 69]).sum())
        counts["ep_present_correct"] += int(((ep == targets[:, 69]) & present).sum())
        counts["ep_present_total"] += int(present.sum())
        total_loss += board_loss(model, hidden, targets).item() * len(targets)
    n = counts["positions"]
    return {
        **counts, "board_loss": total_loss / n,
        "square_accuracy": counts["squares_correct"] / (64 * n),
        "occupied_square_accuracy": counts["occupied_correct"] / max(counts["occupied_total"], 1),
        "exact_board_accuracy": counts["exact_boards"] / n,
        "turn_accuracy": counts["turn_correct"] / n,
        "castling_exact_accuracy": counts["castling_exact"] / n,
        "en_passant_accuracy": counts["ep_correct"] / n,
        "en_passant_present_accuracy": counts["ep_present_correct"] / max(counts["ep_present_total"], 1),
    }
