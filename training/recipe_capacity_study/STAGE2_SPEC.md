# Recipe and capacity study: Stage 2 specification (recipe at the baseline's size)

Status: approved.

**Question (RQ2):** at the baseline's size, 1 × 42 with 3 heads and 23,604 parameters, how much does a modern training recipe gain by itself?

Everything runs on the search view: trained on train-inner and selected on inner-val. Seeds are 200 and 201. The share is 3.0 CPU-hours, and the plan below is expected to use about 1.8.

## 1. Epoch budget (pilot, plan D10)

- **Arm:** AdamW at 3e-3 (the geometric centre of Block 1's learning-rate grid), constant rate, dropout 0.1, weight decay 0.01, clipping at 1.0, batch 32. It runs up to E_max = 80 epochs (Stage 0 cap for 1 × 42).
- **Rule:**
  1. Take m̄(e), the mean over the 2 seeds of the inner-val NLL at epoch e, and let e_min be the epoch where m̄ is lowest.
  2. Let SE be the standard error over seeds at e_min (for 2 seeds, half their absolute difference).
  3. E is the earliest epoch with m̄(e) ≤ m̄(e_min) + ε, where ε = max(0.001, SE).
- **Two outcomes are flagged for your review before Block 1 runs:**
  - ε came from the SE rather than the 0.001 floor, as in the Transformer study;
  - E = 80, so the pilot was still improving at the cap.
- **Use:** E is the epoch budget, and with it the cosine length, of every Stage 2 arm with batch 32.
- **Cost:** 2 runs of up to 80 epochs, about 0.1 CPU-hours.

## 2. Blocks

Every block keeps clipping at 1.0 and records the share of clipped steps.

**Block 1: optimiser, learning rate and schedule.**
- AdamW at {1e-3, 2e-3, 4e-3, 8e-3}, each with a constant rate and with warm-up plus cosine decay (`warmup_cosine`: 2% warm-up, decay to 10%). That is 8 arms.
- Dropout 0 and weight decay 0, so the recipe is isolated from regularisation.
- **The reference:** plain SGD at 0.1, the published protocol. It is not run again: Stage 1d's 100% runs are exactly this arm on the same data and seeds, with E = 48 by the Transformer study's own rule. It is compared as it stands.
- **If the best learning rate is at the edge of the grid** (1e-3 or 8e-3), one more value beyond that edge is added (5e-4 or 1.6e-2) before Block 2. This is recorded as an extension, not as a new block.

**Block 2: regularisation,** at Block 1's learning rate and schedule.
- Weight decay {0, 0.01, 0.1} × dropout {0, 0.1, 0.2}: 9 arms.
- One of them repeats Block 1's winner and is not trained again.

**Block 3: batch size.**
- Batch 64, with the learning rate at 0.5×, 1× and 2× Block 2's winner: 3 arms.
- Each runs the same E epochs, so it makes half the updates.

**Interaction check.**
- Learning rate {0.5×, 1×, 2×} × dropout {one step below, the winner's, one step above} around the overall winner: up to 9 arms, fewer where they repeat earlier ones.
- The dropout steps are 0.1 apart and bounded at 0.

**Embedding decay check.** The final winner with `decay_embedding: false`: 1 arm.

## 3. Selection rule (the same in every block)

1. Each run contributes its best inner-val NLL.
2. An arm's score is the mean over its 2 seeds. A failed run makes its arm's score +∞.
3. The arm with the lowest score wins. Within max(0.002, SE of the winner) of it, the simpler arm is preferred, in this order:
   - the constant schedule over warm-up and cosine;
   - lower dropout;
   - lower weight decay;
   - batch 32;
   - the smaller learning rate.

A block's stage file is written only after the previous block's result is known. Every file states which earlier winner it builds on.

## 4. Outputs

`training/recipe_capacity_study/stage2.py` provides three commands:
- **`budget`:** E from the pilot, with the curve and ε;
- **`select <stage>`:** the ranking and the winner under §3;
- **`summary`:** every block in order.

A Stage 2 note in the study README records:
- the recipe chosen;
- its inner-val NLL against the SGD reference (2.039) and Kneser-Ney order 5 (2.021);
- what each block contributed.

These are descriptive with 2 seeds; claims are made only in Stage 6.

**Prediction (from the plan):** the recipe gains 0.005–0.02 at this size.

## 5. Cost

| Part | Arms × seeds | CPU-hours (about) |
|---|---|---:|
| Pilot | 1 × 2, ≤ 80 epochs | 0.1 |
| Block 1 | 8 × 2 | 0.45 |
| Block 2 | 8 × 2 | 0.45 |
| Block 3 | 3 × 2 | 0.1 |
| Interaction check | ≤ 9 × 2 | 0.5 |
| Embedding decay | 1 × 2 | 0.05 |
| **Total** | | **≈ 1.7 of 3.0** |

These assume E ≈ 40 at 2.5 s per epoch. After the pilot, the estimate is repeated with the measured E before Block 1 runs.
