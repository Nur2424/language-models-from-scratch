# Recipe and capacity study: Stage 3 specification (capacity × regularisation)

Status: approved.

**Questions (RQ3):**
- With the learning rate and dropout retuned at each size, how does inner-val NLL change with the parameter count?
- At about 475k parameters, does depth or width matter more?

Everything runs on the search view, with seeds 200 and 201. The share is 16 CPU-hours.

## 1. What carries over from Stage 2

- **Fixed for every size:**
  - AdamW, betas (0.9, 0.999);
  - warm-up and cosine decay;
  - batch 64;
  - clipping at 1.0;
  - weight decay 0;
  - 60 epochs.
- **Retuned at each size:** the learning rate and dropout. In Stage 2 these two interacted (dropout helped only at the higher rate), and both ended at the top of the values tried.

## 2. Two departures from the plan, for the budget (for your approval)

The plan's grid has 18 configurations per size: dropout {0.1, 0.2, 0.3} × weight decay {0.01, 0.1} × 3 learning rates. Per-size epoch pilots would come on top. With the measured epoch times, 60 epochs and dropout's extra cost (about 25%), that comes to about 30 CPU-hours, almost twice the share. I propose:

1. **Weight decay fixed at 0 instead of searched.** It made no difference anywhere in Block 2. That was measured at a low learning rate only, so one check arm at the end (§5) tests weight decay 0.1 on the final configuration. This halves the grid to 9 configurations per size.
2. **One epoch budget for all sizes, E = 60, instead of a pilot per size.** Per-size pilots would cost about 4–5 CPU-hours, a third of the share. Cosine decay with best-epoch selection makes the result less sensitive to E than a constant rate would be.

   The risk is that larger models would gain from longer training. This is stated as a limitation, and §5 includes an optional check.

## 3. Sizes and order

All sizes keep the head dimension at 14.

| Order | Shape | Heads | Parameters | Role |
|---:|---|---:|---:|---|
| 1 | 1 × 42 | 3 | 23,604 | Capacity ladder; also answers Stage 2's open edges |
| 2 | 2 × 70 | 5 | 122,570 | Capacity ladder |
| 3 | 4 × 98 | 7 | 470,498 | Capacity ladder, and the middle of the depth-against-width trio |
| 4 | 4 × 140 | 10 | 954,380 | Capacity ladder, **conditional** (§6) |
| 5 | 2 × 140 and 8 × 70 | 10 and 5 | 480,340 and 480,830 | Depth against width (§4) |

Each size is a separate stage file, run in this order. Each file is written after the previous size's result, so that the stopping rule can apply.

## 4. Grids

**Ladder sizes (1 × 42, 2 × 70, 4 × 98 and, if run, 4 × 140):**
- learning rate {1e-3, 2e-3, 4e-3} × dropout {0.1, 0.2, 0.3}: 9 arms;
- successive halving: rungs at 25%, 50% and 100% of 60 epochs (15, 30 and 60), keeping 3 arms and then 2.

The same learning-rate grid is used at every size: Stage 2's optimum, multiplied by ½, 1 and 2. No rule for scaling the rate with width is assumed.

The 1 × 42 grid contains Stage 2's winner (2e-3, dropout 0.1), in a new stage folder. It is trained again on purpose: with the same configuration and seeds it must reproduce Stage 2's records bit for bit. That gives a free determinism check across stages.

**Depth against width:**
- 2 × 140 and 8 × 70, each at 4 × 98's winning learning rate and dropout;
- 2 seeds, full 60 epochs, no grid.

**Limitation.** These settings were tuned for 4 × 98, which may favour it. The comparison therefore gives depth and width the settings of the middle shape, and is reported as that.

## 5. Checks

- **Edge extension, at most one per ladder size.** If a size's winner has its learning rate at an edge (1e-3 or 4e-3) or its dropout at an edge (0.1 or 0.3), one arm beyond that edge is added: the learning rate halved or doubled, or the dropout at 0.0 or 0.4. It runs with 2 seeds for the full 60 epochs. If both are at an edge, the learning-rate edge is extended.
- **Weight decay.** The final ladder winner with weight decay 0.1: 2 seeds, full run.
- **Optional, only if budget remains after everything else:** the final ladder winner with E = 90, 2 seeds. It tests whether 60 epochs held the largest model back.

## 6. Stopping rules

- **Before 4 × 140:** it runs only if 4 × 98 beats 2 × 70 by more than 0.01 on inner-val. If the curve is already flat, the 1M size adds cost without information.
- **The plan's capacity rule:** if the best size beats Stage 2's result (2.0163) by less than 0.01, the report says capacity does not help at this data size.
- **Budget:** if the ledger shows that the next stage file would exceed the share, the order of §3 decides what is dropped first. That is 4 × 140, then the optional check, then the depth-against-width pair. A transfer from the reserve needs your decision and a recorded reason.

## 7. Selection rule

The rule is Stage 2's, with one change declared now, before any Stage 3 run. In Stage 2, near ties went to the smallest learning rate, which pushed the choice to the edge of a flat region. In Stage 3, within the margin max(0.002, SE):
1. lower dropout is preferred;
2. then the learning rate closest to the grid centre (2e-3) on a log scale;
3. then the lower rate.

The successive-halving rungs rank by mean score alone, as the runner already does.

## 8. Outputs

`stage3.py` provides:
- **`select <stage>`:** the rule of §7;
- **`capacity`:** for each size, the parameters, the best inner-val NLL (mean and per seed), the train NLL at the best epoch, the gap, CPU-hours, and the winning learning rate and dropout;
- **`summary`.**

A Stage 3 note in the study README covers:
- the capacity curve against the reference lines: SGD baseline 2.039, Kneser-Ney order 5 2.021 and Stage 2 2.016;
- the depth-against-width result;
- the checks;
- the predictions: the best size is between 100k and 1M parameters, and the total gain over the baseline is 0.03–0.08.

## 9. Cost

Estimated from the Stage 0 epoch times, 60 epochs and dropout's extra cost. Successive halving costs about 8 full-run equivalents per size.

| Part | CPU-hours (about) |
|---|---:|
| 1 × 42 grid | 0.5 |
| 2 × 70 grid | 1.3 |
| 4 × 98 grid | 3.5 |
| 4 × 140 grid (conditional) | 4.7 |
| Depth against width (2 × 2 runs) | 1.8 |
| Edge extensions (up to 4 × 2 runs) | ≤ 1.5 |
| Weight-decay check | 0.9 |
| **Total without the optional check** | **≈ 14.2 of 16** |

Without 4 × 140, about 9.5. The ledger is checked before each stage file.
