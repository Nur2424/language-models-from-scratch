# Interpolated Kneser-Ney Character Model: Specification

**Status:** draft for review.
**Code:** `models/statistical/kneser_ney.py`.
**Study:** recipe and capacity study, Stage 1a (`training/recipe_capacity_study/STAGE1_SPEC.md` §2) and Stage 6 (non-neural baseline).

Labels: **[T]** mathematics; **[I]** implementation requirement; **[R]** taken from a reference; **[A]** adaptation to our task; **[C]** experimental control.

---

## 1. Model identity

| | |
|---|---|
| Name in code | `KneserNey` |
| Full name | Interpolated modified Kneser-Ney character n-gram model |
| References | Kneser & Ney (1995); Chen & Goodman (1999), *An Empirical Study of Smoothing Techniques for Language Modeling*, §4.1.6 and §4.4 |
| Task | Next-character prediction on names |
| Orders | n = 1 … 7 (context of n − 1 symbols) |

## 2. Role and motivation

### 2.1 Problem addressed

The neural studies never compared against a strong count-based model. The statistical bigram uses one character of context, with additive smoothing. Interpolated modified Kneser-Ney is the standard strong n-gram baseline. Fitted at increasing order, it measures on held-out data how much each extra character of context is worth. That is the honest version of the conditional-entropy question, because plug-in entropy estimates collapse towards zero once contexts become sparse.

### 2.2 Why this method

- It has no tuned hyperparameters: discounts come from count-of-counts. So it is a reference that no held-out data has shaped.
- It is the best-studied smoothing method for n-grams (Chen & Goodman), so a reader can compare it with the literature.

### 2.3 Research questions served

RQ1 of the study: the held-out information gain per character, and the gap between counting and the neural models.

## 3. Exact definition

| Item | Definition |
|---|---|
| Outcomes | W = the 26 letters and EOS: 27 classes, the repository vocabulary's ids |
| Context symbols | BOS and the 26 letters (EOS never appears in a context) |
| Context of a target | The last n − 1 symbols of BOS^(n−1) · x₁ … x_{t}, for the target x_{t+1} (or EOS after the last letter) [A] |
| Counts | From the training names only: c(hw) is the number of times w followed context h |
| Smoothing | Interpolated modified Kneser-Ney [R] |

## 4. Mathematical formulation

### 4.1 Core equations [T][R]

For order k = n (the highest), with h a context of length k − 1:

```latex
P_k(w \mid h) = \frac{\max\{a_k(hw) - D_k(a_k(hw)),\, 0\}}{\sum_v a_k(hv)} + \gamma_k(h)\, P_{k-1}(w \mid h'),
\qquad
\gamma_k(h) = \frac{D_{k,1} N_1(h\cdot) + D_{k,2} N_2(h\cdot) + D_{k,3+} N_{3+}(h\cdot)}{\sum_v a_k(hv)}
```

Here h′ is h without its first (oldest) symbol, and N_j(h·) is the number of outcomes v with a_k(hv) = j (or ≥ 3 for N₃₊). D_k(a) is D_{k,1}, D_{k,2} or D_{k,3+} for a = 1, 2 or ≥ 3, and 0 for a = 0.

The recursion uses the same formula for k = n − 1, …, 1. At k = 1 the context is empty and P₀(w) = 1/27.

**Unseen contexts.** If Σ_v a_k(hv) = 0, then P_k(w | h) = P_{k−1}(w | h′).

### 4.2 The counts at each order [T][R]

- **Highest order:** a_n(hw) = c(hw), the raw count.
- **Lower orders, k < n:**
  - a_k(hw) = c(hw) if the n-gram hw begins with BOS;
  - otherwise a_k(hw) = N₁₊(•hw), the number of distinct symbols u with c(uhw) > 0.

  An n-gram that begins with BOS can only be preceded by padding, so its continuation count would wrongly be 1. Using its raw count is the convention of SRILM and KenLM [R].

### 4.3 Discounts [T][R]

For each order k, from the count-of-counts of a_k:
- m_j is the number of n-grams of order k with a_k = j;
- Y = m₁ / (m₁ + 2m₂);
- D_{k,1} = 1 − 2Y·m₂/m₁;
- D_{k,2} = 2 − 3Y·m₃/m₂;
- D_{k,3+} = 3 − 4Y·m₄/m₃.

The estimate needs m₁, …, m₄ > 0 and must give 0 < D_{k,j} < j (or < 3 for 3+). On a dense order this fails: for names, the unigram level has 27 outcomes with large counts and no count of 1–4. Such an order uses KenLM's fallback discounts (0.5, 1.0, 1.5) [R], and the fallback is recorded per order in `fallback` and in the fingerprint [I]. On a dense order the discounts barely matter, since every count is far larger than they are.

Order 1 has a single empty context, so its distribution interpolates with the uniform distribution through γ₁.

### 4.4 Probability of a name and NLL [T]

P(name) is the product of P_n(x_{t+1} | context_t) over the name's letters and its EOS. The NLL per character is the sum of −log P over all targets of a set of names, divided by the number of targets: the same unit and denominator as every neural result.

### 4.5 Assumptions and limitations

- **The order is a fixed choice, not learned.** Orders above 7 are not studied, because few contexts of length 7 or more recur in 164k targets.
- **The model does not know the position in the name,** beyond what the start-token padding encodes. That position information is the same as the neural models' context, up to n − 1 symbols.
- **Interpolation, not back-off;** the interpolated form is the stronger of the two in Chen & Goodman's comparison.

## 5. Interface contract

| Item | Contract |
|---|---|
| `KneserNey.fit(names, vocab, order)` | Classmethod; names are training strings over the vocabulary; order an int in 1 … 7 |
| `distribution(context)` | A 27-element list of probabilities for a context given as a tuple of symbol ids (length ≥ 0; only the last n − 1 are used, and shorter contexts are left-padded with BOS) |
| `prob(context, w)` | One entry of `distribution` |
| `evaluate(names)` | `{"nll", "sum", "count", "by_position": {"sum", "count"}}` with the meaning and float64 accumulation of `training/recipe_capacity_study/evaluation.py` |
| `discounts` | Per order, (D₁, D₂, D₃₊) |
| `fingerprint()` | Order, the training names' SHA-256, n-gram counts per order |
| Errors | `ValueError` for an order outside 1 … 7 or a name with a symbol outside the vocabulary |

## 6. Implementation policy

### 6.1 Permitted

Python dictionaries, tuples, `math`, `collections.Counter`.

### 6.2 Prohibited

Any language-modelling or smoothing library (NLTK, KenLM, SRILM bindings, `torch` modelling).

### 6.3 Manual implementation requirements [I]

- **Counting** happens once, at fit time, for every order 1 … n.
- **Distributions** are computed recursively for a whole context at once (all 27 outcomes) and cached per context, so evaluation costs one recursion per distinct context.
- **Summation and logs** use float64 (Python floats).

### 6.4 Shared utilities

`utils.vocabulary.Vocabulary` (ids, BOS and EOS), and the per-position result format of the study's `evaluation.py`.

## 7. Initialization and parameter sharing

Not applicable: the model is a deterministic function of the training names and the order. Two fits on the same names give identical counts, discounts and probabilities.

## 8. Computation trace

`fit` counts c(hw) for every target at every order k ≤ n, using the BOS-padded contexts. It then derives a_k (§4.2), the count-of-counts and the discounts (§4.3).

`distribution(h)` for order k:
1. If k = 0, return the uniform distribution.
2. Otherwise compute P_{k−1}(· | h′) by recursion.
3. If h is unseen at order k, return P_{k−1}.
4. Otherwise combine the discounted counts and γ_k(h) · P_{k−1}.

`evaluate` walks every name and target and accumulates −log P by position.

## 9. Configuration

The order is the only setting, passed to `fit`. There is no YAML file: the study's Stage 1 driver states the orders it fits.

## 10. Numerical stability and edge cases

| Case | Handling |
|---|---|
| An unseen context at any order | Exact back-off (§4.1); never a zero probability, because order 0 is uniform |
| A context shorter than n − 1 (start of a name) | Cannot occur after padding; `distribution` left-pads shorter contexts |
| A count pattern with m_j = 0, or invalid estimated discounts | Fallback discounts (0.5, 1.0, 1.5), recorded (§4.3) |
| Probabilities | Positive for every outcome; checked to sum to 1 within 1e-12 |

## 11. Complexity and resource profile

Fitting is linear in the number of targets times the order. On train-inner (164k targets), all seven orders take seconds. Evaluation costs one cached recursion per distinct context.

## 12. Diagnostics

For each order: the number of distinct contexts, the share of inner-val targets whose highest-order context is unseen in training, the discounts, and the NLL by position.

## 13. Test plan

### 13.1 General tests

- Fit validation: order outside 1 … 7; an unknown symbol.
- Determinism: two fits give identical counts, discounts and distributions.
- Interface and result format: `evaluate` matches the per-position format; the per-position sums add up to the total; the count equals the number of targets.
- `distribution` with a shorter context equals the left-padded context.

### 13.2 Mathematical verification

- **Normalisation:** every distribution sums to 1 within 1e-12 and has no zero entry. This covers every context of orders 1–3 over the training alphabet, and 2,000 random contexts of orders 4–7, half of them unseen.
- **Hand-computed example:** on a five-name corpus, the order-1 and order-2 probabilities are computed by hand in the test, including the discounts and γ, and match to 1e-12.
- **Independent reference:** `tests/models/statistical/kneser_ney_reference.py` is written separately from this file. It recounts from scratch, with a different data layout and an explicit loop over orders. For random small corpora and every order 1 … 5, both give the same probabilities to 1e-12 for every context in the test names.
- **Continuation counts:** on a constructed corpus, a_k equals the number of distinct left neighbours, and n-grams beginning with BOS keep their raw counts.
- **Discounts:** the formula is checked against hand values, including a fallback order. On a large synthetic corpus, every estimated discount of orders 2–5 lies in its valid range.
- **Back-off:** an unseen context at order k gives exactly the order-(k − 1) distribution of its shortened context.

### 13.3 Behaviour checks

- **Order 1** is close to the training letter frequencies.
- **On train-inner and inner-val,** the NLL of order 2 is close to the statistical bigram's best dev NLL (about 2.46). Close here means within 0.05; this is a sanity check, not a result.

## 14. Serialization

None needed. The model is refitted from the training names in seconds, and `fingerprint()` is recorded with every result, so that a refit can be checked.

## 15. Generation

Out of scope; this study needs no samples from the Kneser-Ney model.

## 16. Implementation scope and boundaries

- **In scope:** `models/statistical/kneser_ney.py`, `tests/models/statistical/test_kneser_ney.py` and `kneser_ney_reference.py`.
- **Out of scope:**
  - changes to `bigram.py`;
  - generation;
  - orders above 7;
  - any tuning on held-out data.

## 17. Acceptance criteria

- [ ] Specification approved.
- [ ] All tests of §13 pass natively on the author's Mac.
- [ ] Agreement with the independent reference to 1e-12.

## 18. Open decisions

| # | Decision | Proposal |
|---|---|---|
| 1 | Raw counts for n-grams beginning with BOS in lower orders | Adopted, as in SRILM and KenLM (§4.2) |
| 2 | Maximum order | 7 |
| 3 | Discounts of a dense order (count-of-counts m₁ … m₄ not all positive) | KenLM's fallback (0.5, 1.0, 1.5), recorded; added during implementation, when the unigram level of the real data had no counts of 1–4 |
