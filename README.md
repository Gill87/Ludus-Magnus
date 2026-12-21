# Ludus Magnus

A learning project to build a chess-playing language model from scratch.

## Model summary

Ludus Magnus is a **small GPT-style chess transformer trained from scratch**
to predict the next move. It is not a general-purpose chatbot.

### Architecture and size

| Property | Selected model |
| --- | --- |
| Parameters | **2,451,834 (~2.45M)**, including auxiliary board outputs |
| Transformer layers | **6** |
| Attention heads | **1 per layer** |
| Hidden width | **128** |
| Feedforward width | **512**, with GELU activation |
| Context | **512 tokens**, including the start token |
| Vocabulary | **4,211 move/special tokens** |
| Tokenization | **One individual player's UCI move per token**, e.g. `e2e4` |

The model reads the complete move history and outputs a score for each token
in the vocabulary. Learned move and position embeddings feed six causal
transformer blocks with layer normalization and residual connections.
Longer-than-context histories are rejected, not silently truncated.

Auxiliary outputs reconstruct piece locations, side to move, castling rights,
and en passant. **Board state is a training target, never a network input**;
these readouts do not feed back into the move predictions.

### Training data and objectives

- Initially trained on decisive **GM-vs-GM games from Lichess broadcast archives**.
- Later continued using a corpus of approximately **100,000 Lichess games won
  by GM/IM players**, with opponents unrestricted. The historical local
  `prepared_gm_im_1m` directory name does not mean one million games were used.
- **Recorded-move imitation supervises only the winning player's moves.**
  A recorded winner move is not necessarily the uniquely best move.
- Legality and board-reconstruction supervision cover both players' turns.
- Training-only legal continuations add exercises emphasizing checks and king
  safety. Generated continuation moves are not treated as expert imitation.

Training uses PyTorch, AdamW, and backpropagation. The existing optimizer
state is retained across checkpoint continuation. The selected model is a
supervised-trained history model, not a self-play RL engine.

### Selected checkpoint

We kept the **restored, pre-Stockfish king-safety checkpoint**:

`checkpoints/king_safety_comparison_v1/king_safety/epoch-2.pt`

SHA256: `db6b039dca9ba88cd1851a8f0e96253e203317a855e79548b328c64079c4c938`

Its original weights and AdamW state remain local and unchanged. Subsequent
Stockfish-teacher, model-generated-error, and puzzle-training experiments were
saved separately; **their updates are not included in this selected model**.
The 20K Stockfish-teacher pilot was rejected after original-benchmark raw
legality fell to 88.40%.

### How it plays

```text
Move history -> transformer -> move scores
                                   |
                         Python legal-move filter
                                   |
                        Highest-scoring legal move
```

The playable bot uses python-chess to restrict selection to legal moves.
**No Stockfish strategy, explicit lookahead, or search is used during play.**
This external rules layer does not change model weights or make its raw
predictions 100% legal. Raw predictions and filter interventions remain
visible. See [playing instructions](docs/playing.md); `--raw` disables the
filter for diagnostics.

### Measured ability

| Measure | Restored model |
| --- | --- |
| Original benchmark raw legality | **94.39%** |
| Exact recorded winner-move accuracy | **21.27%** |
| Custom 100-position skills test, raw correct | **24/100** |
| Same skills test, filtered correct | **29/100** |

The original benchmark contains 67,662 winner-to-move positions from 1,419
games. The custom skills test has 20 questions each for mate-in-one, safe
captures of free queens/rooks, saving attacked pieces, forks/winning captures,
and escaping check. These are separate development diagnostics, not Elo
ratings. Exact recorded-move accuracy is not the same as move quality.
The model remains weak in full games and **has no verified Elo rating**.

See [experiment results and rollback details](reports/EXPERIMENTS.md).
Code, tests, and published lightweight reports are versioned; weights,
optimizer tensors, and prepared datasets stay local. Historical commands
below require those local artifacts and do not imply that experimental
checkpoints supersede the restored model.

## Repository layout

```text
ludus_magnus/
  model.py, tokenizer.py        Core history transformer and move vocabulary
  board_*.py, history_legality.py  Auxiliary supervision
  data/                        Collection, preparation, and audits
  training/                    Training, continuation, and model expansion
  evaluation/                  Diagnostics, teacher probes, and local matches
  experiments/                 Controlled experiment runners
  play.py                      Local browser-board server
tests/                         Unit and regression tests
web/                           Browser chessboard
reports/                       Experiment summaries and match records
data/                          Sample PGNs; prepared datasets stay local
checkpoints/                   Local-only weights and optimizer state
```

Run commands from the repository root using `python -m ludus_magnus.…`,
not the old top-level script paths. No package installation or `PYTHONPATH`
change is needed. Run all tests with `python -m unittest discover -v`.
Historical reports retain the command names and paths used when generated.
Reorganizing source files does not change checkpoint tensors or their format.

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
python -m ludus_magnus.data.read_games
```

Try `python -m ludus_magnus.data.read_games --examples 10` to see more examples,
or provide another PGN file:
`python -m ludus_magnus.data.read_games path/to/games.pgn`.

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
python -m ludus_magnus.data.read_games data/masters_sample.pgn --examples 2
```

To fetch a fresh small sample without overwriting existing files:

```sh
python -m ludus_magnus.data.fetch_masters --output data/new_sample.pgn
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
zstd -dc /tmp/ludus-broadcast-2025-01.pgn.zst | python -m ludus_magnus.data.prepare_data --output data/prepared --source https://database.lichess.org/broadcast/lichess_db_broadcast_2025-01.pgn.zst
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
python -m ludus_magnus.training.train --data data/prepared_2024_2025 --max-steps 2 --output checkpoints/test.pt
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
python -m ludus_magnus.training.continue_training --max-epochs 5 --output checkpoints/continued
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
python -m ludus_magnus.evaluation.evaluate --checkpoint checkpoints/first-run.pt
```

Metrics cover winner-move target positions only. Exact-move accuracy measures
whether the model chose the recorded move, not whether it chose a good move;
multiple moves can be good. Opening and later legality are reported separately.

### Pipeline audit

```sh
python -m ludus_magnus.data.audit_data --data data/prepared_extended_2023_2026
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
python -m ludus_magnus.data.clean_data --source data/prepared_extended_2023_2026 --output data/prepared_clean_2023_2026
python -m ludus_magnus.data.audit_data --data data/prepared_clean_2023_2026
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
python -m ludus_magnus.data.extend_data --base data/prepared_2024_2025 --extra data/prepared_2026 --output data/prepared_extended
```

The extension combines both splits of the additional dataset into training,
excluding move-sequence duplicates of the existing training and validation
sets. The original validation file is copied unchanged. This preserves
comparability with the first checkpoint but does not evaluate generalization
to new 2026 games; retain a separate new holdout if that is needed.

## Original model: joint GM and legality training

`train_joint.py` continues a normal history-only checkpoint, including its
AdamW state. The architecture, vocabulary, input history, and single move
output head are unchanged. Python-chess replays training games to label every
legal move at winner-target positions; board states are never model inputs.

The loss is GM cross entropy plus `--legality-weight` (default 1) times
`-log(sum of predicted probabilities of all legal moves)`. This encourages
less probability on all illegal moves, not just a sampled negative. It is
not a separate classifier or an extra attention layer. Losing-side positions,
EOS, and padding remain unsupervised, matching the original winner-only task.

```sh
python -m ludus_magnus.training.train_joint --resume /path/to/original/epoch-4.pt --data /path/to/prepared_clean_2022_2026 --output checkpoints/history_joint_v1 --epochs 5
```

Every epoch is evaluated on the **full original validation games** with the
existing unfiltered evaluator. Reports include a freshly measured starting
baseline, dataset hash, both training loss components, raw legality, and exact
recorded-move accuracy. Training stops on both targets or the requested epoch
budget, and refuses models at one billion parameters. No existing checkpoint
is overwritten. New checkpoints remain compatible with `play.py`,
`evaluate.py`, and normal history-only training.

### Auxiliary board tracking, still from move history

For legality supervision at **both players' turns**, pass
`--legality-both-sides` to `train_joint.py`. GM imitation targets remain
winner-only. The legality term averages over both sides separately from the
winner-only cross entropy; its weight remains 1.0 by default. Final EOS,
padding, and positions with no legal moves are excluded from legality loss.
The original GM benchmark remains unchanged (winner-target positions only).
Tests verify that loser positions receive legality gradients but no imitation
gradients. Checkpoint metadata records the supervision scope and label counts.

Pass `--board-weight 1.0` to `train_joint.py` to add board reconstruction:

```sh
python -m ludus_magnus.training.train_joint --resume checkpoints/history_joint_v2/epoch-5.pt --data /path/to/prepared_clean_2022_2026 --output checkpoints/history_board_tracking_v1 --epochs 5 --legality-weight 1.0 --board-weight 1.0
```

This keeps the original move-history inputs, six shared blocks, and move
output head. Auxiliary readouts predict each square's piece/empty label, turn,
four castling rights, and en passant square from the hidden representation
before each supervised winner move. Python-chess labels are **targets only**;
no board state or future moves are supplied as inputs. All three losses train
the shared layers together. Square loss balances occupied and empty squares;
the board loss averages piece, turn, castling, and en passant losses.

Existing AdamW state is retained; new readouts acquire fresh moments on their
first update. Checkpoints set `config.board_tracking=true` and remain usable
with the existing `evaluate.py` and `play.py` (auxiliary outputs are not used
to select or filter moves). Tests verify identical move logits immediately
after attaching readouts, gradients into shared layers, target alignment,
and optimizer/checkpoint round trips.

Every epoch reruns the unchanged full GM validation benchmark, plus board
reconstruction on those same winner positions. Reports distinguish overall
square accuracy, occupied-square accuracy, exact 64-square board accuracy,
turn, exact castling rights, and en passant (including a separate score when
an en passant square exists). High empty-square or side-to-move accuracy alone
is not evidence of reliable board tracking. Better reconstruction does not
guarantee improved next-move legality or recorded-move accuracy.

### Board readout diagnostic and targeted joint training

```sh
python -m ludus_magnus.experiments.run_board_tracking_plan --resume checkpoints/gm_im_100k_joint/both_sides_legality_v1/epoch-2.pt --data data/prepared_gm_im_1m --output checkpoints/board_tracking_plan_v1
```

Stage 1 updates only existing board readouts for one epoch, freezing the shared
transformer and move output. Dropout is disabled for this stage; non-board
weights and the move benchmark are verified unchanged after training. Existing
AdamW state is retained, including untouched state for frozen parameters.
Stage 2 trains all parameters for two epochs with GM weight 0.25, legality
weight 1.0, and board weight 1.0. Legality and board supervision cover both
players; recorded-move imitation remains winner-only.

Board targets are the state **after consuming the current input move**, not
after the move being predicted. EOS/padding are excluded. Occupied/empty square
losses are balanced; squares changed by the last move get 2x weight within
those losses (including captures, en passant, castling, and promotions).
No history is truncated or board given as input. Full-game training includes
all eligible later positions; report denominators expose their coverage.

Every epoch reruns the original GM benchmark and board reconstruction by
history length/check status. The frozen phase measures readout recovery, not
a universal test of all knowledge contained in hidden states. All checkpoints
are retained. These are bounded experiments, not a promise of 100% raw legality.

### Overnight legality ablation

```sh
python -m ludus_magnus.experiments.run_legality_overnight --resume checkpoints/board_tracking_plan_v2/joint/epoch-2.pt --data data/prepared_gm_im_1m --exercise-data data/prepared_legality_exercises_v1 --output checkpoints/legality_overnight_v1 --epochs 2
```

The runner refreshes illegal-move diagnostics and compares control, ranking,
exercise, and combined arms. All start from the same checkpoint/AdamW state,
run two epochs with the same sample count, shuffle indices, batch size, and
learning rate, and keep GM/legality/board weights 0.25/1/1. Ranking arms add
0.25 times `relu(0.5 + max_illegal_logit - max_legal_logit)` at both players'
turns. No inference masks are used.

Exercise arms replace 10% of full histories with legal training-only branches
from check or later-game positions. Branches favor checks and captures.
Recorded prefix winner moves retain imitation supervision; generated moves
receive only legality/board supervision, never invented expert targets.
All generated histories are replay-audited, and held-out bytes remain unchanged.

This matches **optimizer updates**, not token counts or FLOPs (curriculum
histories have different lengths). It is a single-seed development experiment,
not statistical proof or a guarantee of 100% raw legality.
Per-arm checkpoints, refreshed errors, history-length/check-status metrics,
and a separate online holdout are saved. `RESULTS.md` and `comparison.json`
contain final-epoch comparisons; `completed_arms.json` preserves partial results.

### King-safety exercises

```sh
python -m ludus_magnus.experiments.run_legality_overnight --king-safety --resume checkpoints/legality_overnight_v1/combined/epoch-2.pt --data data/prepared_gm_im_1m --exercise-data data/prepared_king_safety_v1 --output checkpoints/king_safety_comparison_v1 --epochs 2
```

Two arms start from the same checkpoint/AdamW state, with the same ranking,
board, legality and winner-imitation losses. The control uses regular games;
the experiment replaces 10% with training-only legal continuations emphasizing
checks. Legal check responses are sampled across king moves, captures, and
blocks. Generated histories include audited illegal candidate moves that have
valid piece geometry but move the king into check, fail to escape check, or
expose the king. These candidates are metadata for audit; actual supervision
continues to use complete legal-move sets, never illegal history inputs.
Generated moves are not labeled expert imitation targets.

Both arms receive two epochs with equal optimizer updates and shuffle order,
not exactly equal token/FLOP budgets. Original and online validation stay
separate and unchanged. `RESULTS.md` compares unfiltered overall/in-check
legality, history-length buckets, GM exact accuracy, and board reconstruction.

### Matched one-head / four-head continuation

```sh
python -m ludus_magnus.experiments.compare_attention_heads --resume checkpoints/history_board_tracking_v2/epoch-5.pt --data /path/to/prepared_clean_2022_2026 --output checkpoints/attention_heads_comparison_v1 --epochs 5
```

Both arms start from exactly the same checkpoint tensors and AdamW state.
The four-head arm splits existing Q/K/V projection channels into four groups
and scales each attention dot product by sqrt(32), instead of sqrt(128).
Output vectors are concatenated and use the existing output projection.
This changes behavior immediately but does not add parameters.

Each arm gets five epochs with the same learning rate, batch size, loss
weights, and epoch batch order. Shuffling uses a separate generator so
different attention dropout shapes cannot alter the data order. The runner
checks data/checkpoint hashes, parameter counts, and per-epoch order hashes.
It runs sequentially on the GPU and writes `comparison.json` at completion.

The primary comparison is final-epoch unfiltered GM legality and exact move
accuracy, not separately cherry-picked best epochs. Pre-training and board
reconstruction metrics are reported too. This is a single matched-seed
conversion/continuation experiment, not a comparison of architectures trained
from scratch or statistical proof of superiority. Old checkpoints default to
one head and retain their original attention calculation.

### Larger Lichess GM/IM-winner corpus

`fetch_titled_corpus.py` collects public Lichess player PGN exports sequentially
with HTTP-rate-limit backoff, resumable pages, and SQLite deduplication. It
discovers GM/IM accounts from standard-speed leaderboards (a biased account
sample, not all titled players). Only decisive standard games whose **winner**
has a GM or IM title tag are accepted; opponents need not be titled. Rated
bullet, blitz, rapid, and classical games are included, not ultrabullet.

```sh
python -m ludus_magnus.data.fetch_titled_corpus --output data/prepared_gm_im_1m --base-data /path/to/prepared_clean_2022_2026 --target 1000000 --resume-model checkpoints/attention_heads_comparison_v1/heads-1/epoch-5.pt --training-output checkpoints/gm_im_1m_winner_only/epoch-1.pt
```

It targets approximately one million new **training** games (finishes the
current export page), excludes all prior training/validation move histories,
rejects parser/result conflicts and over-context games, and reserves about
1% of new histories for `new_validation.jsonl`. Conflicting duplicate winners
are excluded from the new corpus. The original benchmark is copied byte-for-byte
to `validation.jsonl`. Title tags are source labels, not an independent
verification of playing strength.

After collection, the optional training command continues the selected
one-head checkpoint and optimizer for **one full winner-only imitation epoch**,
with no auxiliary legality or board losses. Auxiliary board readouts remain
present but are not trained. Before/after original and new-holdout benchmarks
and original-holdout board tracking are saved next to the new checkpoint.
Raw exports and collection metadata remain local; no dataset is uploaded.
Collection can take many hours; interrupted runs can reuse the same directory
and matching arguments. Inspect `collection_progress.json` for actual counts.

## Earlier board legality experiment (separate input experiment)

`prepare_legality.py` replays the existing GM training/validation games with
python-chess and samples up to eight winner-to-move positions per game.
Each position has 64 fixed-order square tokens (a1..h8), turn, castling rights,
en passant square, and a final query token. Every vocabulary move is labeled:
legal moves are positive, all remaining tokens are negative.
Validation board states take precedence; identical encoded states are excluded
from training, including transpositions. Game splits are never mixed.

```sh
python -m ludus_magnus.data.prepare_legality --source /path/to/prepared_clean_2022_2026 --output data/board_legality_v1
python -m ludus_magnus.training.train_legality --data data/board_legality_v1 --initialize-from /path/to/epoch-4.pt --output checkpoints/board_legality_v1 --legality-epochs 5 --gm-epochs 2
```

The experimental adapter copies the six-layer checkpoint's transformer and
move head, adds board embeddings and a separate legality head, and explicitly
starts fresh AdamW state for this new input/task. Original checkpoints remain
unchanged. Five legality epochs precede two GM imitation epochs that retain
the auxiliary legality loss. Positive and negative labels have equal aggregate
weight per position, preventing the mostly-illegal vocabulary from dominating.

Reports include legal precision/recall, illegal recall, legality-head top-move
legality, and the separate GM head's **unfiltered** legality/exact accuracy.
No legal-move filtering is used. Metrics are on sampled, state-deduplicated
board positions, not the original full history-only validation benchmark.
Full board-conditioned validation is needed before claiming the overall goals.
Checkpoints use a new `board-legality-v1` format and cannot be passed directly
to the existing history-only `play.py` or `continue_training.py`.
Learning legality does not guarantee perfect move generation or 80% imitation.

## Play locally

**Legal output is now the default for the playable bot.** Run
`python -m ludus_magnus.play` to use the restored checkpoint, or pass
`--checkpoint` for another local model. See [playing instructions](docs/playing.md)
for the rules-only legality layer and the explicit `--raw` diagnostic mode.


### Stockfish teacher pilot (20K positions, unchanged model)

```sh
python -m ludus_magnus.experiments.run_stockfish_pilot --resume checkpoints/king_safety_comparison_v1/king_safety/epoch-2.pt --source-data data/prepared_gm_im_1m --teacher-data data/prepared_stockfish_teacher_20k --output checkpoints/stockfish_teacher_20k_v1
```

The pilot labels one position from each of 20,000 distinct training games,
roughly balancing early/middle/later history lengths, with Stockfish 19 at
full strength, one thread, 50,000 nodes, MultiPV 5. Training positions exclude
every board state found in the original or online holdout histories. Another
500 positions from distinct online-holdout games are engine-labeled for
evaluation only. No board state becomes a model input.

Each example contains history plus an appended teacher-best move. The causal
prediction *before* that move cannot see it; that is the only imitation target.
Three resumed epochs update the existing model and optimizer with weights:
best-move CE 1, sparse soft-teacher CE 0.5, legality 1, board reconstruction 1,
and illegal-top-score ranking 0.25. Soft labels are a heuristic softmax over
top-five centipawn differences (temperature 150 cp), not calibrated win
probabilities. No new parameters, layers, or attention heads are added.

Original GM and held-out teacher agreement are evaluated each epoch. After
training, a fixed-position before/after probe measures raw legality, teacher
agreement, and engine-evaluated **filtered** move regret/blunder proxies.
Search budgets are limited and the regret metric is approximate. Finally,
the standard 100 raw/100 filtered local match suite runs. All artifacts,
including `RESULTS.json`, are under the specified output directory; original
checkpoints are untouched. Improvement is an experimental question, not a
guaranteed Elo gain.

### Local rough strength estimate

```sh
python -m ludus_magnus.evaluation.estimate_strength --checkpoint checkpoints/king_safety_comparison_v1/king_safety/epoch-2.pt --engine /opt/homebrew/bin/stockfish --output reports/strength_estimate_v1
```

Runs 100 raw and 100 filtered games against five Stockfish UCI_Elo settings
starting at the installed engine's supported minimum. Both modes use the same
ten-opening suite and paired colors at each level. Raw illegal predictions
forfeit; filtering chooses the highest-scoring legal move without search.
The model remains unchanged. Opponent limits: one CPU thread, 16 MB hash,
0.1 seconds/move. Games claim available repetition/50-move draws and cap at
400 plies; capped draws are reported and can inflate estimated strength.

`games.jsonl`, `games.pgn`, `progress.json`, and `results.json` retain individual
results, forfeits, mode-specific scores and rough performance ratings.
UCI_Elo is an approximate configured anchor, not an independently measured
rating at this time control. Intervals are approximate and do not account for
anchor calibration, repeated openings, or engine randomness. All-loss/all-win
results yield a bound, not a fabricated finite rating. These are not official
Lichess, Chess.com, or FIDE ratings. Smoke-test results on tiny samples or
short caps must not be used to claim playing strength.

After training a checkpoint, start the local board:

```sh
python -m ludus_magnus.play
```

Open http://127.0.0.1:8765. You play White by clicking a piece and then its
destination. The model plays Black using its highest-scoring **legal** move;
the sidebar still shows raw predictions and any filter intervention. This
rules-only layer adds no search or training. Use `--raw` to disable filtering
for diagnostics, or `--checkpoint` to select another local checkpoint.
Use `--port` if 8765 is in use; press Ctrl+C to stop. Weights must exist locally,
since model files aren't stored in Git.
