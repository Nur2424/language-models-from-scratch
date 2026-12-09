# Recipe and capacity study: Stage 1 specification (reference points)

Status: approved.

Stage 1 sets the scale for everything after it, at a planned cost of about 0.25 of its 0.5 CPU-hours. It has four parts:
- **1a:** how much each extra character of context is worth to a strong count-based model;
- **1b:** the gate on the evaluation code;
- **1c:** how much averaging ten models gains;
- **1d:** whether the baseline is still limited by data.

No part selects anything that a later stage depends on, except 1a's best order, which becomes the non-neural baseline of Stage 6.

## 1. Data discipline

- **1a and 1d use the search view only:** train-inner to fit or train, inner-val to evaluate.
- **1c uses dev.** The published checkpoints were trained on the full training split, which contains inner-val, so inner-val is training data for them and cannot be used. Dev was already used to pick those checkpoints' epochs, so 1c's dev values are slightly optimistic. They are reported as a reference, and no decision depends on them.
- **Test is not touched.** Kneser-Ney's chosen order is refitted on the full training split and evaluated on dev and test only in Stage 6, with the other arms.

## 2. Stage 1a: interpolated Kneser-Ney character models (RQ1)

### 2.1 Model

Interpolated modified Kneser-Ney (Chen & Goodman, 1999), orders n = 1 … 7, over the 27 outcomes (26 letters and the end-of-name token).

- **Context.** The context of each target is the previous n − 1 symbols of BOS^(n−1) + name, so the start of a name is padded with n − 1 start tokens. This mirrors the neural models, which see a start token before the first letter.
- **Highest order** n, for a context h of length n − 1:

  P_n(w | h) = max(c(hw) − D(c(hw)), 0) / c(h·) + γ(h) · P_{n−1}(w | h′)

  where h′ is h without its first symbol, c(h·) = Σ_w c(hw), and γ(h) = [D₁N₁(h·) + D₂N₂(h·) + D₃₊N₃₊(h·)] / c(h·). Here N_k(h·) is the number of outcomes seen exactly k times after h, and N₃₊ those seen three or more times. A context never seen in training gets γ = 1, so P_n(w | h) = P_{n−1}(w | h′).
- **Lower orders** use the same formula with continuation counts in place of counts: c′(hw) is the number of distinct symbols v for which vhw was seen.
- **The order-1 distribution** interpolates with the uniform distribution 1/27, with its own discounts.
- **Discounts**, per order and computed from the counts of that order with Y = n₁ / (n₁ + 2n₂), where n_k is the number of n-grams seen exactly k times:
  - D₁ = 1 − 2Y·n₂/n₁;
  - D₂ = 2 − 3Y·n₃/n₂;
  - D₃₊ = 3 − 4Y·n₄/n₃.
- **No tuning:** nothing is fitted on held-out data.

### 2.2 Code

- **Model:** `models/statistical/kneser_ney.py`, with its own model specification `models/statistical/kneser_ney_spec.md`, written from the template once this document is approved.
- **Libraries:** pure Python and `math`, with no language-modelling library.
- **Interface:**
  - `KneserNey.fit(names, vocab, order)`;
  - `prob(context, w)`;
  - `nll(names)`, which returns the per-character NLL in the same per-position form as `evaluation.py`.

### 2.3 Tests

- **Probabilities sum to 1 over the 27 outcomes for every context:**
  - every context of orders 1–3;
  - 2,000 random contexts of orders 4–7, half of them unseen in training.
- **A hand-computed example:** a five-name corpus with order-2 probabilities computed by hand in the test.
- **An independent reference:** a brute-force implementation written separately (counts from scratch, no shared code) agrees to 1e-12 on random small corpora for every order.
- **Unseen contexts and edge cases:**
  - an unseen context backs off exactly;
  - a context of all start tokens works;
  - every name's probability is positive.
- **Order 1:** matches the closed form.
- **Discounts:** lie in their valid ranges on the real data, and the computation refuses a count pattern that would make a discount invalid.

### 2.4 Outputs

- Inner-val NLL for orders 1–7, overall and by position.
- The information gain per added character: NLL(n) − NLL(n + 1).
- The best order: the lowest inner-val NLL, with the lower order preferred if two are within 0.001.
- The written prediction (from the plan): most of the gain is reached by orders 4–5, and the best order is worse than the neural 8-character models.

Cost: CPU seconds, counted in the ledger as one non-neural run.

## 3. Stage 1b: the evaluation gate

Done in Stage 0 (`test_stage_1b_gate_published_dev_values_are_reproduced`). Nothing to run.

## 4. Stage 1c: ensembles of the published checkpoints (RQ6, preview)

- **Members:** the ten published Transformer (GPT-2) best checkpoints, seeds 0–9.
- **Ensemble sizes k ∈ {1, 2, 3, 5, 10}.** For each k, the mean dev NLL over all subsets of size k: 10, 45, 120 and 252 subsets for k = 1, 2, 3 and 5, and the single full ensemble for k = 10. The probabilities are averaged as in `evaluation.py`.
- **Outputs:**
  - the curve of NLL against k;
  - the gain of k = 10 over the mean single model, overall and by position;
  - the spread over subsets.

  These are descriptive only: one fixed set of ten models gives no seed replication for the ensemble.
- **Code:** `training/recipe_capacity_study/stage1.py ensembles`, which writes `results/.../stage1/ensembles.json`. It needs no training.
- **Cost:** about 1,000 model evaluations on dev, a few CPU-minutes, counted in the ledger.

## 5. Stage 1d: data-size curve

- **Question:** is the baseline still limited by data? If halving the data costs a lot, more capacity alone cannot close the gap without regularisation.
- **Arms:** Model 03 at its defaults (1 × 42) with the baseline recipe (plain SGD 0.1, constant rate, no clipping), trained on 25%, 50% and 100% of train-inner. Each smaller part is contained in the larger ones: a nested random subset of distinct names, grouped as in the main split, with seed `derive_seed(42, "data_size")`.
- **Budget:** an equal number of updates for every size, 48 epochs of the full train-inner (34,608 updates). So 192, 96 and 48 epochs for 25%, 50% and 100%, with the best inner-val epoch kept.
- **Seeds:** 200 and 201.
- **Code:** the sweep runner with a new stage field, `train_fraction`, which builds the nested subset in each worker. The fraction and the subset's hash are recorded in every run's configuration. There is one stage file per fraction.
- **Outputs:**
  - best inner-val NLL against training-set size;
  - the slope per doubling;
  - the gap between train and inner-val.

  These are descriptive, with 2 seeds.
- **Reuse:** the 100% runs are exactly Stage 2's SGD reference arm. Stage 2 reads them instead of training them again.
- **Cost:** about 2.2 CPU-minutes per run in parallel, 6 runs, about 0.22 CPU-hours.

## 6. Budget

1a about 0.01, 1c about 0.05 and 1d about 0.22 CPU-hours: about 0.28 of Stage 1's 0.5. Each part runs through the ledger.

## 7. Acceptance

- The Kneser-Ney specification is approved.
- Its tests and the new runner tests pass on the author's Mac.
- The three parts have run on the author's Mac, with their outputs and ledger entries written.
- A short Stage 1 note in the study README records the numbers against the predictions, before Stage 2 is configured.
