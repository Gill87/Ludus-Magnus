# King-safety comparison

Final-epoch results; unfiltered original winner-position benchmark.

| Arm | Raw legality | In-check legality | GM exact | Whole board | Online legality |
|---|---:|---:|---:|---:|---:|
| control | 94.39% | 67.64% | 21.34% | 13.90% | 94.98% |
| king_safety | 94.39% | 68.15% | 21.27% | 13.96% | 95.11% |

## Legality by history length (plies = half-moves)

| Plies | control | king_safety |
|---|---:|---:|
| 001-020 | 99.94% | 99.93% |
| 021-040 | 98.95% | 98.79% |
| 041-060 | 95.65% | 95.81% |
| 061-080 | 91.60% | 91.68% |
| 081-100 | 87.86% | 87.74% |
| 101-150 | 84.44% | 84.27% |
| 151+ | 79.35% | 80.65% |

Controls verified: identical initial checkpoint, LR, game count, update budget and shuffle order.
Curriculum arms replace 10% of games with training-only branches; token/FLOP budgets differ.
Single-seed development experiment on a repeatedly used benchmark; not proof of universal legality.
No checkpoints overwritten. Detailed errors and original/new holdout results are in each arm directory.
