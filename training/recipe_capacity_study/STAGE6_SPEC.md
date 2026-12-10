# Recipe and capacity study: Stage 6 specification (confirmation and final test)

Status: approved.

**Question:** do the recipe and the configuration found on the search view beat the published Transformer (GPT-2) on the test split, by more than the smallest effect of interest (0.01 nats)?

This stage leaves the search view. The finalists are retrained from scratch on the full training split with ten fresh seeds, chosen on dev, and evaluated on test once. Once approved, this document is the pre-registration: its SHA-256 is recorded before the first confirmation run, and every Stage 6 command refuses to run if the file has changed.

## 1. Arms

| Arm | What it is | Training |
|---|---|---|
| **B** | The published Transformer (GPT-2) checkpoints, seeds 0–9 (`results/experiments/transformer_study/final/gpt2_style/`) | none: the published checkpoints as they are |
| **F1** | Stage 2's recipe at the baseline's size: 1 × 42, 3 heads, 23,604 parameters; AdamW 2e-3, warm-up and cosine over 60 epochs, batch 64, dropout 0.1, weight decay 0, clipping at 1.0; raw weights | train, seeds 0–9; best dev epoch |
| **F2** | Stage 4's configuration: 8 × 70, 5 heads, RMSNorm, SwiGLU, rotary positions, 476,280 parameters; Stage 3's recipe with weight decay 0.1; evaluated with EMA weights (decay 0.999) | train, seeds 0–9; best dev epoch of the EMA weights |
| **E** | The ten F2 models averaged in probability | none beyond F2 |
| **KN** | Kneser-Ney order 5 (chosen on inner-val in Stage 1a), refitted on the full training split | counts only |

**F1 keeps raw weights,** as the plan defines it: F1 isolates the Stage 2 recipe, and EMA was found later, in Stage 4. Every F1 run also evaluates EMA weights, at no extra training cost. F1 with EMA is reported as a secondary result, so that Stage 7's attribution can separate the recipe from the averaging.

**Tokenization: characters.** No tokenizer qualified in Stage 5: every one was worse than characters in Step A, so Step B was not run. The plan's secondary comparison "tokenization finalist against F2" is therefore dropped, and the README says so.

## 2. Training details

- **Data:** the confirmation view: train (25,640 names) and dev (3,196). The test split is not loaded by any training command.
- **Seeds 0–9,** the same seed numbers as B's published runs (D6).
- **Epochs: E = 60 for both F1 and F2, a declared deviation from the plan.** The plan says "epoch budget by the e* rule". Every search stage, however, used a 60-epoch cosine as a fixed part of the recipe (D10). Stage 3's check showed that a shorter schedule (40 epochs) scores the same at 8 × 70. A new pilot on the full training split would change the recipe being confirmed and cost about 0.7 CPU-hours. The best dev epoch is kept, as in every stage.
- **Per-run cap:** the 30-minute cap is applied as an epoch cap, as in Stage 0: 66 epochs at 8 × 70 and 80 at 1 × 42. Both arms train for 60, within it.

## 3. Comparisons (pre-registered)

The metric is test NLL per character, including the end-of-name token (D9). Each arm's score is the mean over its ten seeds.

**Primary family, Holm-corrected (two comparisons):**
- **C1:** F2 − B;
- **C2:** F1 − B.

For each comparison:
1. Take the per-seed differences, paired by seed number.
2. Report the mean, its SE and a two-sided 95% t interval (9 degrees of freedom).
3. **The hypothesis "an improvement of more than 0.01":** a one-sided t test of H0: Δ ≥ −0.01, with Holm's correction at α = 0.025 over the two comparisons. Without the correction, this is the same as requiring the 95% interval to lie wholly below −0.01.

**The pairing:** F and B share a seed number, but no randomness: they use different code, initialisation and data order. So the pairing does not reduce the variance. The test is still valid, because each difference is a difference between two independent runs. This is stated with the result.

**Secondary, not corrected and descriptive:**
- **S1:** E against the mean of the single F2 models. The interval comes from 10,000 bootstrap resamples of test names, with a fixed seed.
- **S2:** KN against B and against F2, with the same bootstrap over test names, because KN has no seeds.
- **S3:** F1 with EMA weights against F1 with raw weights, paired by seed.
- **S4:** F2 against F1 (the gain from capacity and architecture together), paired by seed.
- **S5:** every arm on dev, reported before the test evaluation. Dev is slightly optimistic, because dev chose the epochs.

**B's test values are already published** (2.0439 ± 0.0014). The test pass evaluates B again. It also serves as a gate: every seed must reproduce its published value to within 1e-10, as in the Stage 1b gate, or the pass stops before writing any result.

## 4. Predictions (written before any run)

- **C1:** F2 beats B by 0.08–0.12; the hypothesis holds.
- **C2:** F1 beats B by 0.01–0.03; the hypothesis holds, narrowly. The search value (0.023) is somewhat optimistic, because the recipe was chosen on inner-val.
- **S1:** the ensemble gains 0.01–0.03 over a single F2 model. That is less than the 0.061 measured for B's ensemble, because EMA already averages along each run and larger models vary less between seeds.
- **S2:** KN beats B by 0.005–0.02 and is worse than F2 by 0.08–0.11.

## 5. Procedure and freeze

1. **Pre-registration:** this document is approved and its SHA-256 recorded in `results/experiments/recipe_capacity_study/stage6_final/preregistration.json`.
2. **Training:** F1 and F2 runs; KN refit.
3. **Dev report (S5).**
4. **Freeze:** `stage6 freeze` records the SHA-256 of:
   - every checkpoint used (B's, F1's best raw, F1's best EMA, F2's best EMA);
   - the KN counts;
   - the code files involved;
   - this document.
5. **Test:** `stage6 test` checks the freeze and the hash of this document. It evaluates every arm in one pass and writes `test_result.json` and an evaluation ledger, then refuses to run again. It is the first and only command in the study that loads the test split.

## 6. Code

- **`stage6.py`** with these commands:
  - `preregister`: records this document's hash;
  - `kneser_ney`: refits order 5 on train and saves the counts;
  - `dev`: the dev report (S5);
  - `freeze`;
  - `test`;
  - `summary`: C1–C2 with Holm, S1–S5, and the predictions against the results.
- **Stage file:** `stage6.yaml`, with the F2 and F1 arms; confirmation view, seeds 0–9, budget stage6. F2 is declared first, so F1's short runs fill the free workers.
- **Tests:**
  - Holm's procedure and the one-sided t test against hand calculations;
  - the bootstrap is reproducible with its seed;
  - the ensemble's NLL equals −log of the mean probability, computed by hand on a small model;
  - `test` refuses without a freeze, with a changed checkpoint or document, and a second time;
  - no training command can load the test split;
  - a failed B gate stops the pass before anything is written (a perturbed checkpoint is already refused by the freeze's hash).

## 7. Cost

| Item | CPU-hours |
|---|---:|
| F2: 10 runs at about 0.70 (Stage 4's 0.62 per run, × 1.11 for the larger training split and dev) | 7.0 |
| F1: 10 runs at about 0.05 | 0.5 |
| KN refit, dev report, test pass | about 0.1 |
| **Total** | **about 7.6** |

The share is 6.0. I propose a **declared transfer of 1.6 CPU-hours: 1.4 from Stage 5's unused share** (Stage 5 used 1.6 of its 3.0) **and 0.2 from the reserve.** That leaves about 12.2 CPU-hours of reserve for Stage 7's attribution runs.

On 4 workers this is about 2.5 hours of machine time. F2's ten runs take three waves (4 + 4 + 2), so F1's runs fill the free workers of the last wave.

## 8. Outputs

A Stage 6 note in the study README:
- each arm's dev and test scores;
- C1 and C2 with intervals, Holm-adjusted p-values and the decision;
- S1–S5;
- the predictions against the results;
- the budget.

Afterwards, Stage 7 (attribution and loss breakdowns) and the report.
