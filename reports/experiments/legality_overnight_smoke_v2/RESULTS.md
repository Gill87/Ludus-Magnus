# Overnight legality experiment

Final-epoch results; unfiltered original winner-position benchmark.

| Arm | Raw legality | In-check legality | GM exact | Whole board | Online legality |
|---|---:|---:|---:|---:|---:|
| control | 100.00% | N/A | 32.81% | 20.31% | 95.56% |
| ranking | 100.00% | N/A | 32.81% | 20.31% | 95.56% |
| exercises | 100.00% | N/A | 32.81% | 20.31% | 95.56% |
| combined | 100.00% | N/A | 32.81% | 20.31% | 95.56% |

## Legality by history length (plies = half-moves)

| Plies | Control | Ranking | Exercises | Combined |
|---|---:|---:|---:|---:|
| 001-020 | 100.00% | 100.00% | 100.00% | 100.00% |
| 021-040 | 100.00% | 100.00% | 100.00% | 100.00% |
| 041-060 | 100.00% | 100.00% | 100.00% | 100.00% |
| 061-080 | 100.00% | 100.00% | 100.00% | 100.00% |
| 081-100 | 100.00% | 100.00% | 100.00% | 100.00% |

Controls verified: identical initial checkpoint, LR, game count, update budget and shuffle order.
Curriculum arms replace 10% of games with training-only branches; token/FLOP budgets differ.
Single-seed development experiment on a repeatedly used benchmark; not proof of universal legality.
No checkpoints overwritten. Detailed errors and original/new holdout results are in each arm directory.
