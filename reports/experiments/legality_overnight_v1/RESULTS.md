# Overnight legality experiment

Final-epoch results; unfiltered original winner-position benchmark.

| Arm | Raw legality | In-check legality | GM exact | Whole board | Online legality |
|---|---:|---:|---:|---:|---:|
| control | 93.83% | 66.27% | 21.97% | 13.50% | 94.62% |
| ranking | 94.30% | 67.01% | 21.50% | 13.32% | 95.00% |
| exercises | 93.86% | 66.91% | 21.97% | 13.51% | 94.62% |
| combined | 94.34% | 68.02% | 21.49% | 13.35% | 95.04% |

## Legality by history length (plies = half-moves)

| Plies | Control | Ranking | Exercises | Combined |
|---|---:|---:|---:|---:|
| 001-020 | 99.92% | 99.93% | 99.91% | 99.93% |
| 021-040 | 98.61% | 98.86% | 98.64% | 98.81% |
| 041-060 | 95.19% | 95.71% | 95.28% | 96.03% |
| 061-080 | 90.71% | 91.49% | 90.74% | 91.37% |
| 081-100 | 86.65% | 87.65% | 86.82% | 87.74% |
| 101-150 | 83.15% | 83.95% | 82.87% | 83.77% |
| 151+ | 79.27% | 79.60% | 80.08% | 80.65% |

Controls verified: identical initial checkpoint, LR, game count, update budget and shuffle order.
Curriculum arms replace 10% of games with training-only branches; token/FLOP budgets differ.
Single-seed development experiment on a repeatedly used benchmark; not proof of universal legality.
No checkpoints overwritten. Detailed errors and original/new holdout results are in each arm directory.
