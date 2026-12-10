# Recipe and capacity study: Stage 7 specification (attribution, loss breakdowns, samples)

Status: approved.

**Questions:**
- How much of F2's gain over B does each part contribute: the recipe, the size, the architecture and EMA?
- Where in a name does F2's gain land (RQ7)?
- What do the models generate?

Everything here is exploratory. The confirmatory claims are Stage 6's. The test split is not read again.

## 1. Attribution (dev, seeds 0–2)

F2 differs from B in four parts:
1. **Recipe:** AdamW, warm-up and cosine, batch 64, dropout 0.1, clipping, instead of plain SGD 0.1, constant rate, batch 32, 48 epochs.
2. **Size:** 8 × 70 with its regularisation (weight decay 0.1), instead of 1 × 42.
3. **Architecture:** RMSNorm, SwiGLU and rotary positions.
4. **EMA:** evaluation with the averaged weights.

Every point is a configuration trained on the full training split and scored on dev, as in Stage 6. Seeds 0–2 are used for every point, so all points pair by seed with B, F1 and F2.

**Forward path, adding one part at a time:**

| Step | Configuration | Source |
|---|---|---|
| 0 | B | published, seeds 0–2 |
| 1 | + recipe: F1 (1 × 42, raw weights) | Stage 6, seeds 0–2 |
| 2 | + size: 8 × 70, LayerNorm, GELU, learned positions, weight decay 0.1, raw weights | **new arm A1** |
| 3 | + architecture: F2's raw weights | Stage 6, seeds 0–2 |
| 4 | + EMA: F2 | Stage 6, seeds 0–2 |

**Reverse path, removing one part at a time from F2:**

| Removed | Configuration | Source |
|---|---|---|
| EMA | F2's raw weights | Stage 6 |
| architecture | A1 with EMA weights | **A1** (the same runs) |
| size | 1 × 42 with the architecture, the Stage 2 recipe and EMA | **new arm A2** |
| recipe | 8 × 70 with the architecture, the baseline's recipe (SGD 0.1, constant, batch 32, no clipping, dropout 0, weight decay 0, 48 epochs) and EMA | **new arm A3** |

**What is reported:** each step's dev NLL and the paired difference by seed (mean and SE over 3 seeds), on both paths. Where a part's contribution differs between the two paths by more than 0.01, the README explains the interaction it points to, for example EMA mattering at 8 × 70 and not at 1 × 42.

**A3 may not train well:** plain SGD at a constant 0.1 has not been tried on 8 × 70. If its runs diverge (the ln V rule), that is the result for that step: the recipe is needed to train this model at all. They are not rerun with other settings.

**Why the two paths:** with interactions, the order of adding parts changes how much each part seems to contribute. Reporting both paths makes that visible, rather than hiding it in one order.

## 2. Loss breakdowns, F2 against B (RQ7)

**On dev, seeds 0–9:**
- **Method:** per target, the NLL difference F2 − B, averaged over the ten seeds.
- **Uncertainty:** mean with an SE clustered by name (the RNN study's `_clustered`) and the seed SE, as in the Transformer study's position analysis.
- **Three separate breakdowns:**
  - **By position** (the number of characters already read): 0–8 one by one, then 9 and more pooled.
  - **By name length:** 2–9 one by one, then 10 and more pooled.
  - **By context frequency:** how often the target's exact 8-position context (BOS included) occurs in the training windows. This uses the WaveNet study's `context_buckets.py` unchanged: unseen, then dev-defined terciles of the seen counts, with categories under 500 dev targets merged by its rules.

**On test, by name length only, descriptive:**
- computed from the per-name values Stage 6 already stored (`test_result.json`), with no new test access;
- seed means, without intervals.

Position and context frequency would need per-target test values, which Stage 6 did not store. Reading the test split a second time for them would break the rule that the test split is read once, so they are reported on dev only. This is a declared deviation from the plan, which asked for test values, descriptive.

## 3. Samples

For B, F1 and F2, the seed 0 checkpoints (F2 with EMA weights):
- **1,000 names each,** sampled at temperature 1 with a fixed generator seed;
- **the first 20** are shown in the README;
- **the novelty rate:** the share of the 1,000 that do not occur in the training split;
- **the share that occurs in dev or test,** reported as names a model "found" without having seen them, a rough check that its novel names are plausible.

## 4. Code

- **`stage7.py`** with these commands:
  - `attribution`: both paths from the run records and the new arms' records;
  - `breakdowns`: the three dev breakdowns and the test breakdown by length;
  - `samples`;
  - `summary`.
- **Stage file `stage7.yaml`:** the arms A1, A2 and A3; confirmation view, seeds 0–2, budget stage7.
- **Tests:**
  - A1 without EMA equals Stage 3's 8 × 70 configuration with weight decay 0.1 (`stage3_checks:ad77dd7328da`);
  - A2 differs from F1 only in the architecture;
  - A3 differs from F2 only in the recipe;
  - the breakdowns partition the targets, and their total equals the arms' dev NLL difference;
  - the test breakdown by length reproduces Stage 6's test means;
  - sampling is reproducible with its seed and gives valid names.

## 5. Cost

| Item | CPU-hours (about) |
|---|---:|
| A1: 3 runs at 8 × 70 (as F2, 0.55 each) | 1.7 |
| A3: 3 runs at 8 × 70, batch 32 for 48 epochs (more steps per epoch) | 2.0 |
| A2: 3 runs at 1 × 42 | 0.2 |
| Breakdowns (20 models on dev) and samples | 0.1 |
| **Total** | **about 4.0** |

The share is 0.5. I propose a **declared change:**
- Stage 6's share drops from 7.6 to its use, 5.89, which frees 1.71;
- Stage 7's share rises to 4.0: those 1.71 plus **1.79 from the reserve**.

That leaves about 10.4 CPU-hours of reserve, unused. The study's total would be about 33.5 of 45.

## 6. Outputs

A Stage 7 note in the study README:
- both attribution paths;
- the three breakdowns and the test lengths;
- the samples and the novelty rates.

Then the study's report and figures (the plan's deliverables), and the decision about publishing the results folder.
