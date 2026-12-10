# Recipe and capacity study: Report

**Question:** within a declared compute budget, and using only the training split, how low can the test NLL per character of a name model go, and how much of the gain over the published Transformer (GPT-2) comes from the training recipe, the model size, the architecture and the tokenization?

**Answer:** the final model reaches a test NLL of **1.9333 ± 0.0008**, **0.111 below** the published Transformer (GPT-2), 2.0439 (95% CI 0.107 to 0.114, all ten seeds; established beyond the 0.01 smallest effect of interest after Holm's correction). An ensemble of its ten seeds reaches 1.9027.
- **The model:** 8 layers of width 70, with RMSNorm, SwiGLU and rotary positions, trained with AdamW and a cosine schedule, and evaluated with an exponential moving average (EMA) of its weights.
- **The recipe alone,** at the baseline's size, gains 0.012: clearly better, but not established beyond 0.01.
- **Most of the gain comes from size,** with the recipe and EMA mattering far more at 8 × 70 than at 1 × 42.
- **Subword tokenization loses** to characters at every vocabulary size tried.
- **A count-based Kneser-Ney model of order 5 beats the published Transformer** by 0.022.

Contents: [1 Design](#1-design) · [2 Models and tools](#2-models-and-tools) · [3 Search](#3-search-stages-15) · [4 Confirmation](#4-confirmation-stage-6) · [5 Test results](#5-test-results) · [6 Attribution](#6-attribution) · [7 Where the gain lands](#7-where-the-gain-lands) · [8 Samples](#8-samples) · [9 Cost](#9-cost) · [10 Predictions and questions](#10-predictions-and-research-questions) · [11 Limitations](#11-limitations) · [12 Integrity](#12-integrity-and-reproducibility)

---

## 1. Design

### Starting point

The [Transformer study](../transformer_study/REPORT.md) compared architectures at about 23k parameters under one fixed protocol: plain SGD at 0.1, batch 32, constant rate. Its best model, Transformer (GPT-2), reached a test NLL of 2.0439. That protocol was chosen to compare architectures fairly, not to reach the lowest loss. This study asks what the lowest loss is when the recipe, the size, the architecture and the tokenization are all free, and what each of them contributes.

### Data

The same file and split as every earlier study: `data/names.txt`, split 80/10/10 over distinct names with seed 42, 27 symbols, and the end-of-name token counted as a character.

| View | Train | Selection set | Used in |
|---|---|---|---|
| **Search** | train-inner: 23,062 names, 164,297 targets | inner-val: 2,578 names, 18,369 targets | Stages 1–5 |
| **Confirmation** | train: 25,640 names | dev: 3,196 names, 22,801 targets | Stages 6–7 |
| **Test** | | 3,197 names, 22,679 targets | once, in Stage 6 |

Inner-val is a fixed 10% of the training split's distinct names, with its own seed. All screening chose on inner-val. Dev was first used in Stage 6, with fresh seeds, and the test split once, at the end.

### Compute

- **Hardware and precision:** CPU only, float32, one thread per run, four runs in parallel.
- **Budget:** a declared **45 CPU-hours** for the whole study, counted as the CPU time each run actually used. Each stage had a share, and the rest was a reserve. Every change of a share and every use of the reserve is recorded with its reason in `configs/budget.yaml` and `ledger.json`.
- **Used:** 32.5 CPU-hours.

### Stages

| Stage | Question | Selection set | Seeds |
|---|---|---|---|
| 0 | Setup and timing of the final shapes | | 200 |
| 1 | Reference points: Kneser-Ney, ensembles of the published checkpoints, data size | inner-val (1c: dev) | 200–201 |
| 2 | Recipe at the baseline's size (1 × 42) | inner-val | 200–201 |
| 3 | Capacity × regularisation | inner-val | 200–201 |
| 4 | Architectural refinements and EMA | inner-val | 200–201 |
| 5 | Tokenization | inner-val | 200–201 |
| 6 | Confirmation and the single test evaluation | dev, then test | 0–9 |
| 7 | Attribution, loss breakdowns, samples | dev (test descriptive) | 0–2, 0–9 |

Every stage was specified in writing and approved before any code was written or run: `STAGE0_SPEC.md` … `STAGE7_SPEC.md` in [`training/recipe_capacity_study/`](../../../training/recipe_capacity_study/). The stage notes in its [README](../../../training/recipe_capacity_study/README.md) give every result in full; this report summarises them.

**Selection rule for screening:** a configuration's score is the mean over two seeds of its best inner-val NLL. Configurations within max(0.002, SE) of the best are a near tie, broken by a declared preference order (simpler or cheaper first).

---

## 2. Models and tools

- **Model 03** (`models/attention/transformer_v2.py`): a decoder-only Transformer with switchable normalisation (LayerNorm or RMSNorm), feed-forward block (GELU or SwiGLU at width round(8d/3)), positions (learned or rotary) and dropout.
  - **At its defaults it equals Model 02,** the published Transformer (GPT-2), bit for bit; a test checks this.
  - **Its float64 reference implementation** agrees to 1e-12.
  - **For Stage 5** it accepts any vocabulary with the same interface, as an approved amendment to its specification.
- **Kneser-Ney** (`models/statistical/kneser_ney.py`): interpolated modified Kneser-Ney, orders 1–7, written from its specification and checked against a separate reference implementation. When a dense order makes the count-of-counts discounts undefined, it falls back to KenLM's fixed discounts (0.5, 1.0, 1.5); this was an approved amendment.
- **Tokenizers** (`training/recipe_capacity_study/tokenizers.py`): BPE and Unigram LM written from scratch, learned from train-inner names only.
- **EMA:** an exponential moving average of the weights, decay 0.999 (a time constant of about 2.8 epochs at batch 64), used only for evaluation. A test checks that it leaves training bit-identical.
- **Runs:** deterministic, resumable after interruption, recorded per configuration and seed with their CPU time, and run under a study lock. Successive halving runs every configuration with its full-length schedule and compares it at checkpoints, as ASHA does.

---

## 3. Search (Stages 1–5)

All values in this section are inner-val NLL, mean of two seeds, descriptive.

### Stage 1: reference points

- **Kneser-Ney by order:** 2.823, 2.456, 2.229, 2.077, **2.021**, 2.044 and 2.095 for orders 1–7. The best order is 5; from order 6 on, too many contexts are unseen (13% and 19%).
- **The baseline** (Model 03 at its defaults with the baseline's SGD recipe) scores **2.039**: worse than Kneser-Ney order 5.
- **Data size:** the baseline gains 0.067 and then 0.048 per doubling of its training data (25%, 50%, 100% of train-inner), so it is strongly data-limited.
- **Ensembles of the ten published checkpoints,** on dev: 2.032 for one model, 1.971 for all ten, a gain of 0.061.

![Figure 1](../../../figures/out/rc_fig1.png)

**Figure 1.** (a) Kneser-Ney by order against three neural models. (b) Inner-val NLL against CPU-hours per run, for the best configuration of each step. All on inner-val, mean of two seeds.

### Stage 2: recipe at the baseline's size (1 × 42, 23,604 parameters)

- **Block 1, schedule and rate:** every warm-up-and-cosine arm beat every constant-rate arm.
- **Block 2 (weight decay and dropout) and Block 3 (batch size):** at a low rate, weight decay did nothing and dropout hurt; batch 64 beat batch 32.
- **An interaction check found that dropout helps at a higher rate.** The recipe chosen is AdamW 2e-3, warm-up and cosine over 60 epochs, batch 64, dropout 0.1, weight decay 0, clipping at 1.0. It scores **2.016**, 0.023 better than the baseline.
- **A weakness of the rule:** the near-tie rule preferred small learning rates and walked to the edge of a flat region. Stage 3's grid therefore varied the rate and dropout beyond Stage 2's choice, at every size.

### Stage 3: capacity × regularisation

Learning rate {1e-3, 2e-3, 4e-3} × dropout {0.1, 0.2, 0.3}, retuned at each size by successive halving (15 → 30 → 60 epochs):

| Shape | Parameters | Inner-val NLL |
|---|---:|---:|
| 1 × 42 | 23,604 | 2.0163 |
| 2 × 70 | 122,570 | 1.9695 |
| 4 × 98 | 470,498 | 1.9611 |
| 8 × 70 | 480,830 | 1.9577 |
| 2 × 140 | 480,340 | 1.9711 |

- **The winner at every size was 2e-3 with dropout 0.1.** Dropout 0 (the edge below the grid) was worse at every size, so 0.1 is an interior optimum.
- **The stopping rule:** 4 × 98 gained less than 0.01 over 2 × 70, so the 1M-parameter size was not run.
- **Depth against width:** at about 475k parameters, depth helped: from 2 to 8 layers, 1.971 to 1.958.
- **Checks on 8 × 70:** weight decay 0.1 gave **1.9526**, a gain of 0.005; a 40-epoch schedule scored the same as 60.

### Stage 4: architectural refinements

On 8 × 70, the bundle of RMSNorm, SwiGLU and rotary positions, its leave-one-out arms and two other head counts. Every run also evaluated EMA weights.
- **Raw weights:** no component met the keep rule, and the bundle gained nothing (+0.002).
- **EMA weights:** better by **0.021 ± 0.003** over all twelve runs, beyond the smallest effect of interest, so EMA was adopted.
- **EMA reversed the architecture ranking.** Every SwiGLU arm scored 1.926–1.927 with EMA, the arms without SwiGLU 1.933–1.941.
- **The amendment check:** a pre-declared amendment (§7 of the Stage 4 specification, approved before the check ran) compared the base architecture with EMA, 1.9385, against the bundle with EMA, **1.9261**. The bundle won by 0.012 and went forward.

### Stage 5: tokenization

At 2 × 70 with EMA, NLL per character (letters + 1), canonical segmentation:

| Arm | Tokens per name | Per-character NLL | Against characters |
|---|---:|---:|---:|
| Characters | 6.1 | **1.9655** | |
| BPE 64 | 4.45 | 1.9743 | +0.009 |
| Unigram 128 | 3.91 | 1.9801 | +0.015 |
| BPE 128 | 3.79 | 1.9842 | +0.019 |
| BPE 256 | 3.27 | 2.0009 | +0.035 |
| Unigram 256 | 3.30 | 2.0018 | +0.036 |

- **Every tokenizer lost,** beyond the margin, so Step B was not run and Stage 6 used characters.
- **It is not the canonical segmentation's fault:** summing over all segmentations narrows the gaps by 0.003–0.019, and BPE 64 still loses by 0.006.
- **Not rare tokens:** every inner-val token occurs at least 10 times in train-inner.
- **Token models overfit more:** EMA gains 0.016–0.022 for them, against 0.004 for characters.

---

## 4. Confirmation (Stage 6)

The confirmation stage was **pre-registered** by the SHA-256 of its specification (`7fa68751…`) before any run: arms, comparisons, tests and numerical predictions.

| Arm | What it is | Parameters |
|---|---|---:|
| **B** | The published Transformer (GPT-2) checkpoints, seeds 0–9, not retrained | 23,604 |
| **F1** | Stage 2's recipe at the baseline's size, 1 × 42, raw weights | 23,604 |
| **F2** | 8 × 70 with RMSNorm, SwiGLU and rotary positions; AdamW 2e-3, cosine over 60 epochs, batch 64, dropout 0.1, weight decay 0.1; EMA weights | 476,280 |
| **E** | The ten F2 models, averaged in probability | |
| **KN** | Kneser-Ney order 5, refitted on the training split | |

- **Training:** F1 and F2 were retrained from scratch on the full training split with seeds 0–9, keeping the best dev epoch.
  - All twenty runs completed.
  - F2's best EMA epochs were 25–28 of 60; F1's best epochs were 55–60.
- **Dev before the freeze:** B 2.0315, F1 2.0219, F2 1.9290, E 1.8973, KN 2.0203.
- **The freeze:** the 40 checkpoints, the Kneser-Ney counts, the code files and the specification were then frozen by hash.

**Declared deviations from the plan:**
- **Epochs:** E = 60 for both arms instead of a new epoch-budget pilot. 60 epochs were part of the recipe in every search stage, and Stage 3 showed that the schedule length does not limit 8 × 70.
- **F1's weights:** F1 uses raw weights, as the plan defines it; F1 with EMA is reported as a secondary result.

---

## 5. Test results

The test split was evaluated once. Before writing anything, the pass checked that B reproduces its published test NLL on every seed to 1e-10.

| Arm | Test NLL (mean ± SE over seeds) |
|---|---:|
| B, Transformer (GPT-2) | 2.0439 ± 0.0014 |
| F1, recipe at 1 × 42 | 2.0316 ± 0.0012 |
| KN, order 5 | 2.0216 |
| **F2, 8 × 70, bundle + EMA** | **1.9333 ± 0.0008** |
| E, ensemble of F2 | 1.9027 |

### Primary comparisons

The hypothesis for each comparison was an improvement of more than 0.01. It was tested with a one-sided paired t test against −0.01 and Holm's correction at α = 0.025, equivalent to requiring the two-sided 95% interval to lie wholly below −0.01.

| Comparison | Mean difference | 95% CI | Seeds better | Holm p | Hypothesis |
|---|---:|---|---:|---:|---|
| **C1:** F2 − B | **−0.1106** | −0.1142 to −0.1070 | 10 of 10 | 3e-13 | **established** |
| **C2:** F1 − B | −0.0123 | −0.0170 to −0.0076 | 10 of 10 | 0.145 | not established |

- **C1 is the study's headline result.**
- **C2:** F1 is better than B, since its interval excludes 0. But the interval reaches −0.0076, so the recipe's gain at the baseline's size cannot be placed beyond the smallest effect of interest.
- **The pairing:** F and B share seed numbers but no randomness (different code, initialisation and data order). The pairing therefore does not reduce the variance; the test remains valid.

### Secondary results (descriptive, uncorrected)

| Comparison | Difference | 95% interval |
|---|---:|---|
| E − mean single F2 | −0.0306 | −0.0320 to −0.0293 (bootstrap over test names) |
| KN − B | −0.0223 | −0.0322 to −0.0124 (bootstrap) |
| KN − F2 | +0.0882 | +0.0793 to +0.0972 (bootstrap) |
| F1 with EMA − F1 | −0.0013 ± 0.0002 | −0.0016 to −0.0010 |
| F2 − F1 | −0.0982 ± 0.0016 | −0.1018 to −0.0947 |

The secondary comparison of a tokenization finalist against F2 was dropped, because no tokenizer qualified.

---

## 6. Attribution

Three further arms, trained on the full training split with seeds 0–2, fill in two paths between B and F2 on dev:
- **A1:** 8 × 70 with the old architecture (LayerNorm, GELU, learned positions);
- **A2:** 1 × 42 with the new architecture and EMA;
- **A3:** 8 × 70 with the new architecture and the baseline's plain-SGD recipe. It trained normally (1.976).

The total gain on these seeds is **0.104 ± 0.001**.

| Part | Forward: added in order | Reverse: removed from F2 |
|---|---:|---:|
| Recipe | 0.008 ± 0.004 | **0.048 ± 0.001** |
| Size (with weight decay 0.1) | **0.071 ± 0.005** | **0.095 ± 0.001** |
| Architecture | −0.003 ± 0.002 | 0.011 ± 0.002 |
| EMA | 0.028 ± 0.0005 | 0.028 ± 0.0005 (the same two points) |

The forward steps sum to the total. The reverse contributions sum to 0.182, because the parts interact: each part is worth more in the company of the others.
- **Recipe:** worth 0.008 at 1 × 42 but 0.048 at 8 × 70. The large model needs the modern recipe; the small one hardly does.
- **Size:** the largest part on either path.
- **Architecture and EMA at 1 × 42:** together they give nothing. A2, 2.0231, equals F1, 2.0230.
- **Architecture at 8 × 70:** it helps only with EMA, which repeats Stage 4's finding on fresh data and seeds.

![Figure 2](../../../figures/out/rc_fig2.png)

**Figure 2.** (a) Dev NLL along the forward path from B to F2. (b) Each part's gain added in order and removed from F2; ±2 SE over three seeds; shaded: ±0.01.

---

## 7. Where the gain lands

F2 − B per target on dev, averaged over seeds 0–9, with 95% intervals clustered by name:
- **By position, the gain grows with the context read:**
  - position 0: −0.005;
  - positions 1–2: −0.017 and −0.039;
  - position 3: −0.097;
  - positions 4–8: −0.17 to −0.19;
  - position 9 and beyond: −0.29.

  F2 is better at every position.
- **By the training frequency of the 8-character context, the gain is in rare contexts:**
  - unseen: −0.194;
  - seen 1–17 times: −0.172;
  - seen 18–999 times: −0.049;
  - seen 1,000 or more times: −0.009.

  Where a context is frequent, the two models do almost equally well; the gain is in contexts the training data covers thinly, which points to better generalisation rather than better memorisation.
- **By name length, F2 gains on long names and loses on the shortest.**
  - Length 3: +0.064 ± 0.021 on dev; +0.047 on test, descriptive.
  - Length 4: about 0.
  - Lengths 5 to 10 and beyond: −0.03 to −0.32.

  Names of three letters are about 2% of names, so F2 still wins overall. Why it loses on them is not tested.

![Figure 3](../../../figures/out/rc_fig3.png)

**Figure 3.** F2 − B by (a) position, (b) context frequency and (c) name length; dev with 95% intervals clustered by name, and test by length, descriptive.

The test values by position and context frequency were not computed. Stage 6 stored only per-name test values, and reading the test split again would break the single-use rule. This is a declared deviation from the plan.

---

## 8. Samples

1,000 names from each seed-0 model at temperature 1. Every sample ended with an end-of-name token.

| Model | Not in the training split | Of those, in dev or test | Mean length (training: 6.12) |
|---|---:|---:|---:|
| B | 83.4% | 3.8% | 6.13 |
| F1 | 82.2% | 3.6% | 6.12 |
| F2 | 67.3% | 7.1% | 6.21 |

- **F2 reproduces training names twice as often** as B.
- **Of its new names, it hits real held-out names twice as often.**

Both are what a model closer to the distribution of names would do. The first could partly be memorisation; the second cannot, because the models never saw dev or test.

---

## 9. Cost

| Stage | CPU-hours used | Share |
|---|---:|---:|
| 0 Setup | 0.06 | 0.5 |
| 1 Reference points | 0.19 | 0.5 |
| 2 Recipe | 2.66 | 3.0 |
| 3 Capacity | 10.40 | 10.4 (was 16.0) |
| 4 Refinements | 8.70 | 7.2 (was 6.0) |
| 5 Tokenization | 1.60 | 1.61 (was 3.0) |
| 6 Confirmation | 5.88 | 5.89 (was 6.0, then 7.6) |
| 7 Attribution | 3.01 | 4.0 (was 0.5) |
| **Total** | **32.5** | **45** |

Stage 4 exceeded its share: four runs were already in progress when the share was reached, and the amendment check needed 0.87. Those 1.5 CPU-hours came from the reserve, with recorded reasons. 10.4 CPU-hours of the reserve were never needed. On the author's Mac, one F2 training run takes about 0.52 CPU-hours.

---

## 10. Predictions and research questions

**Predictions written in the plan before any run, and in the Stage 6 pre-registration:**

| Prediction | Result | Status |
|---|---|---|
| Kneser-Ney gains most by orders 4–5 | best order 5 | held |
| Kneser-Ney is worse than the neural models | order 5 beats the baseline Transformer, on inner-val and on test | not held |
| Ensemble of the published checkpoints gains 0.01–0.03 | 0.061 | not held |
| Recipe at the baseline's size gains 0.005–0.02 | 0.023 on inner-val | slightly exceeded |
| Best size between 100k and 1M parameters | 123k–481k | held |
| Total gain over the baseline 0.03–0.08 | 0.087 by Stage 3, 0.113 after Stage 4 (inner-val) | exceeded |
| The refinement bundle gains less than 0.01 | nothing on raw weights | held |
| EMA gains a small but real amount | 0.021 | not held (larger) |
| Characters beat tokens by ≥ 0.01 at vocabulary 256; the gap narrows at 64 | 0.035–0.036 at 256; 0.009 at 64 | held |
| C1: F2 beats B by 0.08–0.12, hypothesis holds | 0.111, established | held |
| C2: F1 beats B by 0.01–0.03, hypothesis holds narrowly | 0.012, not established | not held |
| Ensemble of F2 gains 0.01–0.03 | 0.031 | not held, narrowly |
| KN beats B by 0.005–0.02 | 0.022 | not held, narrowly |
| KN is worse than F2 by 0.08–0.11 | 0.088 | held |

Stage 6's summary script checks only whether the point estimate falls in the predicted range, so it marks C2 "held". The prediction also said the hypothesis would hold, which it did not, so it is recorded as not held.

**Research questions:**
- **RQ1** (context and the count-based model): counting stops helping after about four characters of context (order 5). A well-trained neural model goes far beyond it: F2 is 0.088 better than Kneser-Ney on test, while the baseline Transformer is 0.022 worse.
- **RQ2** (recipe at the baseline's size): 0.012 on test, better than B but not established beyond 0.01.
- **RQ3** (capacity): 0.047 from 23k to 123k parameters, then less than 0.01 to 470k. At about 475k parameters, depth beats width.
- **RQ4** (refinements): the architecture bundle gains about 0.01 only with EMA weights; EMA itself gains 0.021–0.028.
- **RQ5** (tokenization): no. Characters win at every vocabulary size tried.
- **RQ6** (ensembles): 0.031 over a single F2 model on test.
- **RQ7** (where the gain lands): later positions, rare contexts and long names; not the shortest names.

---

## 11. Limitations

- **Two screening seeds.** Every decision in Stages 2–5 rests on two seeds. Confirmation with ten fresh seeds and the single test evaluation guard the final claims, but not the choices that led to F2: another search might have found a better configuration.
- **The search space is small.**
  - Learning rates: three.
  - Dropout: four values.
  - Weight decay: 0 and 0.1. The larger value won and is the edge of what was tried.
  - EMA: one decay.
  - Batch sizes: two.
  - The 1M-parameter size was skipped by the stopping rule.
- **Depth against width was compared at 4 × 98's settings,** which may favour 4 × 98. The head counts were tested without the bundle, because rotary positions need an even head dimension.
- **Tokenization was tested at 2 × 70 only,** with a recipe tuned for characters. A tokenizer could do better with its own tuning or at the final size; Step B was not run because none qualified at 2 × 70.
- **The attribution uses three seeds** and two orders among the 24 possible ones. The parts interact strongly, so any single number for a part depends on the order.
- **B was trained with different code** (the Transformer study's) and its own 48-epoch protocol. F1 and B are therefore not identical apart from the recipe; A3 repeats the baseline's recipe in this study's code.
- **The context-frequency breakdown uses the WaveNet study's 8-character window,** which is a proxy for a Transformer, which reads the whole prefix.
- **One dataset, small models, CPU.** The results describe this task at this scale. They do not claim to transfer to larger models or other data.

---

## 12. Integrity and reproducibility

- **Specifications before code.** Every stage, model and tool was specified and approved before implementation. Changes made after a stage had started are recorded as amendments in the specification they change:
  - Kneser-Ney's fallback discounts;
  - Stage 4's EMA amendment, decided before its check ran;
  - Model 03's vocabulary interface.
- **The split discipline.** Inner-val for all screening; dev first used in Stage 6, with seeds never used before; test once, after the freeze, by a script that refuses a second run.
- **Reproduction gates:**
  - **Stage 1b:** the ten published checkpoints reproduce their published dev NLL to 1e-10.
  - **Stage 6:** they reproduce their published test NLL to 1e-10, before any new test value is written.
  - **Stage 5:** the character arm's raw-weight score reproduces Stage 3's 2 × 70 result exactly.
  - **Stage 4:** the base-with-EMA runs reproduce the raw scores of Stage 3's runs, which confirms that EMA leaves training unchanged.
- **Pre-registration and freeze.** Stage 6's specification was hashed before its runs. Its checkpoints, Kneser-Ney counts and code were hashed before the test, and the test pass verified every hash.
- **Recorded bugs:**
  - The first run of the four larger tokenizers was stopped after one epoch by a divergence rule that compared against ln 27. The rule is right only for 27 characters and now compares against ln V. The stopped runs are kept in `_stage5a_ln27_bug/` and excluded from the ledger.
  - An earlier rule recorded a reserve use even when the use was refused; it was fixed before it affected any decision.
- **Tests:** more than 200 tests for this study's code, including bit-identity of Model 03 with Model 02, float64 references, the decision rules and every procedure of Stages 6–7 end to end. `tests/figures` checks that every plotted number equals the recorded one.
- **What is published:**
  - every run's configuration, history and status, and every stage's decisions, in this folder;
  - the 40 frozen Stage 6 checkpoints of F1 and F2.

  Screening checkpoints (about 670 MB) are not published; their records are.
- **To reproduce:** each stage's commands are in the study's [README](../../../training/recipe_capacity_study/README.md). Runs are deterministic on one machine. Across machines they agree to float32 precision: the published dev values reproduce to 1e-10 on the author's Mac, and to about 1e-8 in a Linux container.
