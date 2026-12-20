"""Legal probability-mass loss for the unchanged move-history transformer."""

import chess
import torch
from torch.nn import functional as F

from ludus_magnus.tokenizer import IGNORE, TOKEN_TO_ID, VOCAB
from ludus_magnus.training.train import tensor_batch


def label_game(game, track_board=False, legality_both_sides=False, board_both_sides=False):
    """Attach sparse legal IDs before every supervised winner move.

    Board state is used only by the labeler, never fed to the transformer.
    The move at input position i has already happened when target i is scored.
    """
    board = chess.Board()
    legal = []
    boards = []
    changed = []
    previous_squares = None
    if len(game["input_ids"]) != len(game["targets"]):
        raise ValueError("Input/target lengths differ")
    for position, (token, target) in enumerate(zip(game["input_ids"], game["targets"])):
        if position:
            move = chess.Move.from_uci(VOCAB[token])
            if move not in board.legal_moves:
                raise ValueError("Illegal history move")
            board.push(move)
        # Both-side labels cover positions before an actually recorded move.
        # Exclude the final input position (EOS target), even if legal moves
        # remain after resignation, as well as padding and terminal positions.
        supervise_legality = (position < len(game["input_ids"]) - 1
                              if legality_both_sides else target != IGNORE)
        ids = [TOKEN_TO_ID[move.uci()] for move in board.legal_moves] if supervise_legality else []
        if target != IGNORE and target not in ids:
            raise ValueError("Supervised GM target is not legal")
        legal.append(ids)
        if track_board:
            from ludus_magnus.board_tracking import board_target
            current = board_target(board)
            supervise_board = (position < len(game["input_ids"]) - 1
                               if board_both_sides else target != IGNORE)
            boards.append(current if supervise_board else None)
            changed.append(bytes(
                int(a != b) for a, b in zip(current[:64], previous_squares)
            ) if supervise_board and previous_squares is not None else bytes(64))
            previous_squares = current[:64]
    return {**game, "legal_ids": legal,
            **({"board_targets": boards, "board_changed": changed} if track_board else {})}


def joint_batch(games):
    batch = tensor_batch(games)
    # Row-major order at labeled legality positions (may include either side).
    rows = [
        ids for game in games for ids in game["legal_ids"] if ids
    ]
    if not rows or any(not ids for ids in rows):
        raise ValueError("Every supervised position needs legal moves")
    width = max(map(len, rows))
    batch["legal_ids"] = torch.tensor([ids + [0] * (width - len(ids)) for ids in rows])
    batch["legal_mask"] = torch.tensor(
        [[True] * len(ids) + [False] * (width - len(ids)) for ids in rows])
    length = batch["input_ids"].size(1)
    batch["legality_positions"] = torch.tensor([
        [bool(ids) for ids in game["legal_ids"]]
        + [False] * (length - len(game["legal_ids"])) for game in games
    ])
    if "board_targets" in games[0]:
        batch["board_targets"] = torch.tensor([
            list(board) for game in games
            for board in game["board_targets"] if board is not None
        ], dtype=torch.long)
        batch["board_positions"] = torch.tensor([
            [board is not None for board in game["board_targets"]]
            + [False] * (length - len(game["board_targets"])) for game in games
        ])
        batch["board_changed"] = torch.tensor([
            list(changes) for game in games
            for board, changes in zip(game["board_targets"], game["board_changed"])
            if board is not None
        ], dtype=torch.bool)
    if "teacher" in games[0]:
        width = max(len(g["teacher"]["move_ids"]) for g in games)
        batch["teacher_positions"] = torch.tensor([g["teacher"]["position"] for g in games])
        batch["teacher_ids"] = torch.tensor([
            g["teacher"]["move_ids"] + [0] * (width - len(g["teacher"]["move_ids"])) for g in games])
        batch["teacher_probabilities"] = torch.tensor([
            g["teacher"]["probabilities"] + [0.] * (width - len(g["teacher"]["move_ids"])) for g in games])
    return batch


def joint_loss(scores, targets, legal_ids, legal_mask, weight, legality_positions=None):
    """CE(target) + weight * -log(sum of probabilities of legal moves).

    Log-sum-exp keeps the penalty stable, even when legal mass is tiny.
    Special tokens and all illegal moves are in the denominator only.
    """
    winner = targets != IGNORE
    gm = F.cross_entropy(scores[winner], targets[winner])
    selected = scores[winner if legality_positions is None else legality_positions]
    legal_scores = selected.gather(1, legal_ids).masked_fill(~legal_mask, float("-inf"))
    penalty = (selected.logsumexp(1) - legal_scores.logsumexp(1)).mean()
    return gm + weight * penalty, gm, penalty


def top_score_penalty(scores, legal_ids, legal_mask, margin=0.5):
    """Hinge on the best illegal score versus the best legal score."""
    allowed = torch.zeros_like(scores, dtype=torch.bool)
    # Padding IDs must not accidentally turn special tokens into legal moves.
    rows = torch.arange(scores.size(0), device=scores.device)[:, None].expand_as(legal_ids)
    allowed[rows[legal_mask], legal_ids[legal_mask]] = True
    best_legal = scores.masked_fill(~allowed, -torch.inf).amax(1)
    best_illegal = scores.masked_fill(allowed, -torch.inf).amax(1)
    return F.relu(margin + best_illegal - best_legal).mean()


def teacher_loss(scores, positions, ids, probabilities):
    """Cross entropy against a sparse teacher distribution over full vocabulary."""
    selected = scores[torch.arange(scores.size(0), device=scores.device), positions]
    return -(selected.log_softmax(-1).gather(1, ids) * probabilities).sum(1).mean()
