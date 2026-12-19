# Prepared-data pipeline audit

Dataset: `data/prepared_extended_2023_2026`.
Reference validation: `data/prepared_2024_2025/validation.jsonl`.
Detailed results: [pipeline-audit-detailed.json](pipeline-audit-detailed.json).

## Findings

- Replayed every recorded move in 25,136 training and 1,419 validation games:
  2,511,381 legal moves total.
- Independently checked all input/target positions against the replayed board's
  side to move. Winner targets are the next move, not the current input token;
  opponent and final EOS target positions are ignored. No mismatches.
- Counted 1,194,673 training and 67,662 validation winner targets.
- No duplicate full move sequences within or across splits.
- No identical Lichess source URLs across splits.
- Validation file is byte-for-byte unchanged from the original holdout.
- No games exceed the 512-position context.
- Three training records have final automatic board outcomes inconsistent with
  the recorded result. One is explicitly Armageddon, where draw odds can
  explain a decisive match result despite a drawn board. The others end in
  stalemate (recorded White win) and Black checkmate (recorded White win).
  These require source review or exclusion for standard decisive-game training;
  the audit flags them rather than silently changing data.
- No such terminal-result conflicts were found in validation.

## Computation checks

The expanded test suite passes 23 tests, including:

- Whole-sequence logits match separate prefix-only inference.
- Changing future tokens cannot affect earlier predictions.
- Padding and masked padding contents do not affect real-token predictions.
- Loss equals cross-entropy computed only on winner targets.
- Ignored output positions receive exactly zero direct loss gradient.
  Opponent tokens can still receive gradients indirectly as useful input context.
- The evaluator checks legality against the board before the target move, for
  both winner colors, including castling.
- Corrupted targets, winner masks, hashes, and illegal move sequences are caught.

## Limitations

This audit is not a clean bill of health for source metadata or playing strength.
Prepared records do not retain GM title tags or raw PGNs, so the title filter
and extraction cannot be independently reverified from these files alone.
The audit checks legal replay throughout but terminal-outcome/result consistency
only at the final board.

The split is game-disjoint, not opening-disjoint: 1,076 validation games share
their first 10 plies with some training game, 148 share the first 20, and one
shares the first 40. That is expected from random game-level splitting but means
opening predictions are not all novel. Different recordings of the same
real-world game with different URLs/move lengths may also escape deduplication.

No datasets, checkpoint weights, or training behavior were changed by this audit.

## Follow-up cleanup

The three flagged records were subsequently excluded into a new dataset at
`data/prepared_clean_2023_2026`; the original dataset remains intact. There
are now 25,133 training games and 1,194,458 winner-move targets. The original
validation file remains byte-identical. The full replay and split audit now
passes: [cleaned audit report](pipeline-audit-clean.json).

PGN ingestion now rejects final board/result conflicts and preserves source
GM title tags in newly prepared records. Existing checkpoints have not changed.
