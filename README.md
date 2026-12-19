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

## Small masters sample

`data/masters_sample.pgn` is a small sample fetched from the Lichess masters
opening explorer. Both players had ratings of at least 2700 according to the
explorer's listing. The explorer's top games are not a representative or
diverse training set, and may include fast time controls. Two games overlap
with `data/games.pgn`; deduplicate before combining them.

Inspect it with:

```sh
python read_games.py data/masters_sample.pgn --examples 2
```

To fetch a fresh small sample without overwriting existing files:

```sh
python fetch_masters.py --output data/new_sample.pgn
```

This requests at most 15 top games from the initial position; it is not a
bulk-download pipeline. Source: https://explorer.lichess.ovh/masters

## Winner-only GM training data

The current prepared sample comes from the
[January 2025 Lichess broadcast archive](https://database.lichess.org/broadcast/lichess_db_broadcast_2025-01.pgn.zst)
(Lichess database exports are CC0). This is a small sample, not a full training
corpus. Records are accepted only when both title tags are `GM`, the result is
decisive, the game is standard chess from the normal starting position, and
the PGN parses successfully. Games with identical full move sequences are
deduplicated, then whole games are shuffled with seed 42 and split 90/10.
The source may contain games with varying time controls and player strengths;
the title tags are taken from the source, not independently verified.

To reproduce (requires the `zstd` command):

```sh
curl -fL https://database.lichess.org/broadcast/lichess_db_broadcast_2025-01.pgn.zst -o /tmp/ludus-broadcast-2025-01.pgn.zst
zstd -dc /tmp/ludus-broadcast-2025-01.pgn.zst | python prepare_data.py --output data/prepared --source https://database.lichess.org/broadcast/lichess_db_broadcast_2025-01.pgn.zst
python -m unittest -v
```

Use a new output directory for another run; the script refuses to overwrite.
`train.jsonl`, `validation.jsonl`, and `stats.json` are generated locally and
ignored by Git. Every JSONL record contains a complete game's `input_ids` and
shifted `targets`. The losing player's moves remain in the input history but
their target positions are set to `-100`, as is the end marker. PyTorch cross
entropy can ignore `-100`, so only the winner's moves contribute to the loss.
The `collate` function pads batches and provides an attention mask; a future
model must apply the padding and causal masks and use the ignored targets.

`tokenizer.py` defines a fixed vocabulary (all distinct square pairs, standard
promotion moves, and special tokens). Some tokens do not represent possible
chess moves; legal move filtering is a separate concern. `<EOS>` marks game
boundaries in the full token sequence but is not supervised because it is not
a winner's move. Winner-only imitation does not mean every winner move was
strong, and the result of games ending by resignation or on time is not
necessarily determined by the last move.

## One-head transformer and training

`model.py` implements a decoder-only transformer. Each block contains one
causally masked attention head, a feed-forward network, layer normalization,
and residual connections. `train.py` loads prepared games, pads batches,
computes cross-entropy only on winner moves, backpropagates, and uses AdamW.

Install or update dependencies, then run the tests:

```sh
python -m pip install -r requirements.txt
python -m unittest -v
```

For a short training smoke test on the combined 2024–2025 dataset:

```sh
python train.py --data data/prepared_2024_2025 --max-steps 2 --output checkpoints/test.pt
```

The command evaluates the full validation set even when `--max-steps` is
small. To train for one complete epoch, omit `--max-steps` and select a new
checkpoint path. Device selection is automatic: Apple MPS if available,
otherwise CPU; override with `--device cpu` or `--device mps`. No checkpoint
is overwritten. Checkpoints are ignored by Git.

Every new checkpoint contains the model weights, AdamW state, step count,
configuration, validation loss, and run metadata. For multiple epochs, one
checkpoint is saved per epoch with a numbered filename. Resume an existing
checkpoint using `--resume`; its optimizer state and learning rate are restored.
The legacy first checkpoint lacks optimizer state, so continuing from it
requires `--allow-fresh-optimizer` and starts AdamW anew. `--epochs` counts
additional epochs in the new run. The saved metadata does not provide exact
mid-epoch continuation: random generator and data-loader position are not
fully restored, and partial runs resume at the beginning of a new pass.

For bounded continuation, one epoch at a time with evaluation and a stopping
criterion:

```sh
python continue_training.py --max-epochs 5 --output checkpoints/continued
```

This restores AdamW state, keeps each checkpoint, and writes `progress.json`.
It continues only if validation loss drops by at least 0.01 and raw top-move
legality does not decline. This is a conservative heuristic, not a statistical
overfitting test; repeated model selection on validation eventually calls for
an untouched test set. Training logs now include winner-target-weighted mean
training loss over the epoch (with dropout and parameters changing during the
pass), not a fixed-model, dropout-free train/validation gap estimate.

Continuation also stops if raw legality reaches 95% and exact recorded-move
accuracy reaches 80%, or before training a model with at least one billion
parameters. These are experimental goals, not expected or guaranteed results.
The shuffle/dropout seed for each new epoch is derived from the saved step
count, rather than repeating the same random sequence on every restart.

For an explicit learning-rate experiment while retaining AdamW moments, pass
`--learning-rate 0.0001` to `continue_training.py`, or
`--override-learning-rate 0.0001` directly to `train.py`. Otherwise resumed
training retains the checkpoint's learning rate.

For depth experiments, `expand_model.py --resume ... --layers 6 --output ...`
copies existing parameters and their AdamW states into a deeper model. New
blocks start as identity residual blocks (zero output projections); a test
checks that initial logits are unchanged and that the added blocks can learn.
New parameters acquire fresh optimizer state at their first update.

The context limit defaults to 512 tokens. Longer games are skipped and counted,
not silently truncated. Validation loss is averaged over winner-move targets.
EOS and the losing side's moves do not contribute to loss. The model is a
baseline, not yet a playable chess engine; it does not guarantee legal moves.

Measure unfiltered top-move legality and exact-move accuracy on held-out games:

```sh
python evaluate.py --checkpoint checkpoints/first-run.pt
```

Metrics cover winner-move target positions only. Exact-move accuracy measures
whether the model chose the recorded move, not whether it chose a good move;
multiple moves can be good. Opening and later legality are reported separately.

### Pipeline audit

```sh
python audit_data.py --data data/prepared_extended_2023_2026
```

This replays every game, checks winner-only target alignment and split overlap,
and compares validation bytes to the original holdout. It exits nonzero when
it finds data conflicts; it never modifies the dataset. The original audit
flagged three training-game result conflicts. See
[the audit findings](reports/pipeline-audit.md) for details and limitations.

Those three records have since been excluded in a new local dataset,
`data/prepared_clean_2023_2026`, now the default for `train.py`. It has 25,133
training games and 1,194,458 winner targets, with validation unchanged.
The [cleaned-data audit](reports/pipeline-audit-clean.json) passes. Reproduce
the cleanup without overwriting the original data:

```sh
python clean_data.py --source data/prepared_extended_2023_2026 --output data/prepared_clean_2023_2026
python audit_data.py --data data/prepared_clean_2023_2026
```

New PGN ingestion rejects final automatic board outcomes that contradict the
recorded result, and retains both source GM title tags for future inspection.
This guard still allows resignation/time wins on nonterminal boards. Existing
checkpoints were trained before cleanup and have not been retrained.

An additional 2,459 unique decisive GM-vs-GM games from the 2022 Lichess
broadcast archives are prepared locally in `data/prepared_clean_2022_2026`.
This expanded set has 27,592 training games and 1,308,101 winner targets.
The original validation file remains unchanged. Its
[full audit passes](reports/pipeline-audit-2022-2026.json). Select this dataset
explicitly with `--data`; existing training runs are not switched mid-run.

To extend a prepared training set while keeping the original validation games
unchanged, first prepare the additional archives separately, then run:

```sh
python extend_data.py --base data/prepared_2024_2025 --extra data/prepared_2026 --output data/prepared_extended
```

The extension combines both splits of the additional dataset into training,
excluding move-sequence duplicates of the existing training and validation
sets. The original validation file is copied unchanged. This preserves
comparability with the first checkpoint but does not evaluate generalization
to new 2026 games; retain a separate new holdout if that is needed.

## Play locally

After training a checkpoint, start the local board:

```sh
python play.py --checkpoint checkpoints/first-run.pt
```

Open http://127.0.0.1:8765. You play White by clicking a piece and then its
destination. The model plays Black using its highest-scoring token without
legal-move filtering, and the sidebar shows its raw predictions. If that token
is not a legal move (including a special token), the game stops and displays it.
Use `--port` if 8765 is in use; press Ctrl+C to stop. The checkpoint must
exist locally, since model files aren't stored in Git.
