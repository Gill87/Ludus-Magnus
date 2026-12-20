# Experiment results and selected checkpoint

## Selected model

Use the unchanged pre-Stockfish checkpoint:

`checkpoints/king_safety_comparison_v1/king_safety/epoch-2.pt`

SHA256: `db6b039dca9ba88cd1851a8f0e96253e203317a855e79548b328c64079c4c938`

The checkpoint contains the original model weights and AdamW state. It is
local only; this repository does not contain downloadable model weights or
the prepared datasets. No further training was started after rollback.

## Stockfish teacher pilot: rejected

20,000 training positions from distinct training games, 500 held-out teacher
positions, Stockfish 19 MultiPV 5 at 50,000 nodes, three resumed SFT epochs.
Architecture and move-history-only inputs were unchanged.

| Metric | Before | After epoch 3 |
| --- | ---: | ---: |
| Original benchmark raw legality | 94.39% | 88.40% |
| Original benchmark exact recorded winner move | 21.27% | 17.45% |
| Teacher best-move agreement, 500 positions | 16.6% | 16.8% |
| Filtered 200cp blunder proxy, 500 positions | 37.2% | 37.8% |
| Filtered median regret | 82cp | 92cp |
| Filtered mean regret | 592.61cp | 560.46cp |
| Raw matches: wins / draws / losses | 0 / 0 / 100 | 0 / 0 / 100 |
| Raw illegal-move forfeits | 89 | 97 |
| Filtered matches: wins / draws / losses | 0 / 6 / 94 | 0 / 4 / 96 |

Mean regret improved slightly while median regret and the blunder proxy
worsened. Engine probes use limited search and a fixed numerical encoding
for mate scores, so these are approximate measures. The two-draw match
difference does not establish a statistically reliable playing-strength
decline. Raw legality deteriorated every epoch (90.76%, 89.50%, 88.40%).
Overall, this recipe showed no convincing improvement and is rejected.
That is not evidence that all Stockfish supervision or RL must fail.

Full pilot records: [results](experiments/stockfish_teacher_20k_v1/RESULTS.json),
[rollback](experiments/stockfish_teacher_20k_v1/ROLLBACK.md),
[epoch metrics](experiments/stockfish_teacher_20k_v1/training/progress.json),
[move-quality probe](experiments/stockfish_teacher_20k_v1/teacher-quality.json),
and [matches](experiments/stockfish_teacher_20k_v1/matches/results.json).

## Earlier experiments

Lightweight records copied from local checkpoint directories are under
`reports/experiments/`, preserving the experiment directory names and nested
structure. Paths inside those records refer to the original local artifacts.
These are historical snapshots, not a model registry or automatic selection.
Smoke-test records, where included, are plumbing checks, not strength evidence.

- [One-head/four-head comparison](experiments/attention_heads_comparison_v1/comparison.json):
  retained one attention head.
- [Overnight legality ablation](experiments/legality_overnight_v1/RESULTS.md):
  combined ranking/exercise arm reached 94.34% original-benchmark raw legality.
- [King-safety comparison](experiments/king_safety_comparison_v1/RESULTS.md):
  selected checkpoint reached 94.39% overall and 68.15% in-check raw legality.
- [Pre-pilot match results](strength_estimate_v1/results.json):
  raw and filtered play reported separately, with PGN and per-game records.

## Match interpretation

Both full suites used Stockfish 19 configured at 1320, 1520, 1720, 1920,
and 2120, 20 games per setting per mode, alternating colors with paired
openings. Stockfish used one thread, 16 MB hash, and 0.1 seconds per move.
The model used deterministic argmax, no search. Raw illegal predictions
forfeited; filtered mode selected the highest-scoring legal move.

Configured Stockfish Elo anchors at this time limit are not calibrated
platform or official ratings. Small samples, repeated openings, engine
randomness, and extrapolation below the weakest opponent limit strength
inferences. Legal filtering is an external rules constraint, never learned
raw legality.
