# Recipe and capacity study: Stage 0 specification

Status: approved.

Stage 0 builds what every later stage needs: a configurable Transformer (Model 03), the search split, the training recipe, the sweep runner and the evaluation code. The Kneser-Ney model (Stage 1), the tokenizers and the segmentation-sum metric (Stage 5) and the pre-registration (Stage 6) get their own specifications when those stages begin.

Nothing published changes. `models/attention/transformer.py`, every hash-pinned file and every published result stay as they are; new code lives in new files.

## 1. Files

- `models/attention/transformer_v2.py`: Model 03.
- `models/attention/transformer_v2_spec.md`: its model specification, following `MODEL_SPECIFICATION_TEMPLATE.md`, written from §2 below once this document is approved.
- `training/recipe_capacity_study/`: `splits.py` (search split), `recipe.py` (optimiser, schedule, training loop), `evaluation.py`, `sweep.py` (runner and ledger), `run_lock.py`, `README.md`.
- `results/experiments/recipe_capacity_study/<stage>/…`: run records.
- `tests/models/attention/test_transformer_v2.py`, `tests/training/recipe_capacity_study/…`.

## 2. Model 03: a configurable decoder-only Transformer

### 2.1 Purpose

One model class covering every arm of Stages 2–4: the Model 02 design at any depth and width, plus the options the study tests. With every option at its default it must be Model 02.

### 2.2 Configuration

| Field | Values | Default (= Model 02) |
|---|---|---|
| `num_layers` | ≥ 1 | 1 |
| `d_model` | ≥ 1, divisible by `num_heads` | 42 |
| `num_heads` | ≥ 1 | 3 |
| `max_len` | 16 | 16 |
| `norm` | `layernorm`, `rmsnorm` | `layernorm` |
| `ffn` | `gelu` (d_ff = 4d), `swiglu` | `gelu` |
| `positions` | `learned`, `rope` | `learned` |
| `dropout` | 0 ≤ p < 1 | 0.0 |

Fixed, as in Model 02: pre-LN blocks with a final norm; causal multi-head attention scaled by 1/√d_k; the output tied to the token embedding, with no output bias; biases on the attention projections and the GELU feed-forward block; norm epsilon 1e-5.

### 2.3 Options

- **RMSNorm:** y = γ ⊙ x / √(mean(x²) + ε), with a gain γ (initialised to 1) and no bias.
- **SwiGLU:** FFN(x) = W_down (SiLU(W_gate x) ⊙ W_up x), with no biases and d_ff = round(8d/3). Its 3 · d · d_ff weights match the GELU block's 8d² weights; the GELU block's 5d biases have no counterpart, a difference of about 1.5% of the block at d = 42 and under 0.5% from d = 136 upward. Parameter counts are reported for every arm.
- **Rotary positions (RoPE):** rotate each head's query and key by position-dependent angles θ_i = p · 10000^(−2i/d_k), for i < d_k/2. This needs an even d_k. Rotary positions replace the learned position table, so the model has no position parameters, and they accept the same `positions` argument as Model 02.
- **Dropout:** written by hand, with masks drawn from the model's own dropout generator (seed `derive_seed(seed, "dropout")`), so runs stay deterministic and resumable. Dropout acts in two places, only in training mode:
  - on the attention weights after the softmax;
  - on the output of each residual branch (attention and feed-forward) before it is added back.
  
  It does not act on the embedding. Kept values are scaled by 1/(1 − p).

### 2.4 Initialisation

The same scheme and the same draw order as Model 02, from the `init` generator:
1. the token embedding, std 0.02;
2. the position table, std 0.01, only with learned positions;
3. then, for each block: Q, K, V and W_1 with std 0.02, and the two residual-output matrices (O and W_2) with std 0.02/√(2L).

SwiGLU draws W_gate, then W_up with std 0.02, then W_down with std 0.02/√(2L), in place of W_1 and W_2. Norm gains start at 1, biases at 0.

### 2.5 Interface

The interface is the same as `TransformerLanguageModel`:
- `forward(inputs, positions=None)` returns logits of shape [B, T, 27];
- the same input checks (PAD contiguous on the right, T ≤ 16, positions non-decreasing);
- `generate`, `num_parameters`, `config_dict`, and `from_checkpoint` with vocabulary and configuration checks.

It also offers `train()` and `eval()` switching for dropout. The dropout generator's state is saved in and restored from checkpoints.

### 2.6 Implementation policy

As for Model 02, everything is written out on tensors and autograd: no `nn.Linear`, `nn.LayerNorm`, `nn.Dropout`, `nn.MultiheadAttention` or `F.scaled_dot_product_attention`.

### 2.7 Tests

- **Equality with Model 02:** with default options, the same `init` generator and the same shape, Model 03 has the same parameter values and gives bit-identical logits to `TransformerLanguageModel(variant="gpt2_style")`. This covers 1 × 42, 2 × 30 and 3 × 24.
- **Independent reference:** a float64 reference written separately (extending the existing reference implementation) matches Model 03 to 1e-10 for every option combination at a small shape.
- **Option checks:**
  - RMSNorm output has root-mean-square γ;
  - the SwiGLU block's parameter count equals 3 · d · round(8d/3);
  - RoPE keeps vector norms unchanged, and its attention scores depend only on relative position.
- **Causality:** changing a later input never changes earlier logits, for every option.
- **Dropout:**
  - with p = 0, training and evaluation modes match;
  - with p > 0, evaluation mode is deterministic;
  - training mode with the same dropout seed is bit-identical across runs;
  - the measured keep rate is within tolerance of 1 − p;
  - restoring the dropout generator from a checkpoint continues the same masks.
- **Parameter counts:** they match a closed-form formula for each configuration.
- **Checkpoints:** a checkpoint round trip restores identical logits; a mismatched configuration or vocabulary is refused.

## 3. Search split

- **Inputs:** the existing training split, from `split_names` with seed 42, fractions 0.8/0.1/0.1 and the "group" duplicate policy, unchanged.
- **Split:** `split_names(train, fractions=(0.9, 0.1, 0.0), seed=INNER_SEED, duplicate_policy="group")`, with `INNER_SEED = derive_seed(42, "inner_split")`. This gives train-inner and inner-val; the third part is empty.
- **Vocabulary:** built from the full training split, as before, so the 27 symbols are unchanged.
- **Tests:**
  - train-inner and inner-val are disjoint and together give the training split exactly;
  - no repeated name is cut across them;
  - no dev or test name appears in either;
  - the sizes are recorded;
  - the fingerprint is stable;
  - the vocabulary covers both parts.

## 4. Training recipe

- **Batches:** whole names from `EpochSampler`, batch size B ∈ {32, 64}, data seed `derive_seed(seed, "data")`.
- **Loss:** summed NLL / C, with C = B · (targets ÷ names) on the training set in use, as in the earlier studies. This weights every target equally, whatever the batch.
- **Optimisers:**
  - SGD with no momentum, as in the baseline protocol;
  - AdamW with betas (0.9, 0.999) and ε = 1e-8, as in the Transformer study's AdamW check; decoupled weight decay with PyTorch's convention (the decay step is lr · wd).
- **Parameter groups (D12):**
  - with decay: the token embedding and every block weight matrix (Q, K, V, O, W_1, W_2, or the three SwiGLU matrices);
  - without decay: biases, norm parameters and the learned position table;
  - the embedding-without-decay variant is a flag (Stage 2 check).
- **Schedules, per step, over a total of S = E · ⌈N/B⌉ steps:**
  - `constant`: the peak rate throughout;
  - `warmup_cosine`: linear warm-up from 0 to the peak over w = max(1, round(0.02 · S)) steps, then cosine decay to 0.1 · peak at step S.
- **Gradient clipping:** global norm 1.0. Each epoch logs the share of clipped steps and the mean gradient norm before clipping.
- **Epoch budget (D10):**
  - **Pilot settings:** each size gets a pilot with a constant learning rate at the centre of its grid, dropout 0.1, weight decay 0.01, 2 seeds, on inner-val.
  - **Pilot length:** the pilot runs up to E_max = min(80, ⌊30 min ÷ the measured epoch time⌋) epochs. The epoch times come from the Stage 0 timing run, measured with four runs in parallel, so they already include the parallel slowdown. The caps are: 1 × 42, 2 × 70, 4 × 98 and 2 × 140: 80; 8 × 70: 66; 4 × 140: 64.
  - **Choosing E:** E is the earliest epoch whose mean inner-val NLL is within max(0.001, SE) of the minimum.
  - **Use:** that E is the cosine length for every configuration of that size.
- **Selection:** each run keeps the epoch with the lowest NLL on its selection set (inner-val in screening, dev in confirmation), the earliest on ties.
- **Failure rules (as before):**
  - non-finite loss or gradient norm (checked at every step) or parameter (checked at the end of every epoch; a non-finite parameter also makes the next step's loss non-finite): `failed_mechanical`;
  - train NLL above ln 27 at any epoch ≥ 1: `failed_diverged`.
- **Determinism:**
  - `torch.set_num_threads(1)` and deterministic algorithms;
  - separate `init`, `data` and `dropout` seed streams;
  - two runs with the same seed must give bit-identical histories and parameter hashes;
  - a run resumed mid-way must match an uninterrupted run bit for bit.
- **Each epoch logs:**
  - the running train NLL (accumulated during the epoch, in training mode, so with dropout); the clean train NLL of the kept model is computed once, at the end of the run, to save an evaluation pass over the training set every epoch;
  - selection-set NLL, including its per-position sums and counts;
  - learning rate;
  - clipping statistics;
  - wall time and CPU time (`time.process_time`).

## 5. Evaluation

- **NLL:** per-character NLL over all predicted targets including the end-of-name token, accumulated in float64. Per-position sums and counts follow the Transformer study's `evaluate`.
- **Ensembles:** the probabilities of several models are averaged for each target. The ensemble's NLL is −log of the mean probability, computed as log-mean-exp of the log-probabilities.
- **Stage 1b gate:** re-evaluating the ten published Transformer (GPT-2) best checkpoints on dev must reproduce the published dev NLLs to 1e-10.

## 6. Sweep runner and ledger

- **Run identity:** a run is (stage, configuration, seed). The configuration is canonical JSON, and its short SHA-256 names the folder `<stage>/<config-hash>/seed_<s>/`.
- **Run records:**
  - `config.json`;
  - `history.jsonl`;
  - `status.json`;
  - `checkpoint_best.pt`;
  - `checkpoint_last.pt` (model, optimiser, scheduler step, sampler and dropout generator states).
- **Workers:**
  - N processes started with `spawn`, each with one thread; N = 4 by default;
  - a worker takes the next unfinished run and resumes it from `checkpoint_last` if one exists;
  - a run that finished is never rerun;
  - a folder holding a different configuration is refused.
- **Successive halving (D11):** a rung trains a run up to its rung epoch, with the schedule set to the full length E. Promotion to the next rung resumes the same run. The ranking at each rung uses the best selection-set NLL so far, as the mean over seeds. The rung rules (25% → 50% → 100% of E; the best third, then the best 2) are part of the stage configuration.
- **Ledger:** every run's CPU time, as measured during the run (so including any slowdown from parallel runs), is summed by stage into `ledger.json`. This measured CPU time is the unit of the 45-hour budget.
  - The runner refuses to start new runs once a stage's share of the 45 CPU-hours is used.
  - Using the reserve needs `--use-reserve "<reason>"`, and the reason is recorded.
- **Lock:** a study lock, as in the Transformer study, so that only one runner can be active at a time.
- **Stage configurations:** each stage's grid is declared in a file in `training/recipe_capacity_study/configs/` before the stage runs, and its hash is recorded in every run.

## 7. Tests for the training code

- **Schedules:**
  - known values at step 0, at the end of warm-up and at step S;
  - the rate never rises after warm-up.
- **Parameter groups:**
  - every parameter is in exactly one group;
  - the decay group contains exactly the listed tensors;
  - the embedding flag moves exactly one tensor.
- **Loss and C:**
  - C is recomputed and checked against a hand count;
  - batch sizes 32 and 64 weight targets equally.
- **Clipping:** a planted large gradient is clipped to norm 1 and counted.
- **Determinism:** the same seed gives bit-identical histories; resuming mid-run matches the uninterrupted run.
- **Search split:** the tests listed in §3.
- **Runner:**
  - a killed worker's run resumes correctly;
  - a finished run is skipped;
  - a configuration mismatch is refused;
  - the lock is exclusive;
  - the ledger refuses a run beyond the budget;
  - promotion resumes rather than restarts.
- **Evaluation:**
  - per-position sums add up to the total;
  - the ensemble of one model equals that model;
  - the ensemble's NLL is never above the mean of the members' NLLs (Jensen's inequality);
  - the Stage 1b gate passes on the published checkpoints (a slow test).

## 8. Acceptance criteria

Stage 0 is complete when all of these hold on your Mac:
- every test passes, alongside the existing suite;
- Model 03 equals Model 02 bit for bit at the default options;
- a full baseline-recipe run reproduces itself bit for bit;
- the Stage 1b gate passes;
- the measured epoch times of the final configurations are recorded in the study README.

Status on the author's Mac:
- Model 03's 114 tests and the study's tests pass, and the full suite passes with them (2,198 passed, 19 skipped, all skips for CUDA or an earlier study's existing pilot folder).
- Model 03 equals Model 02 bit for bit at the default options (`test_equals_model_02_at_defaults`).
- Bit-identical reruns, resumption and parallel workers are shown on short runs (`test_recipe.py`, `test_sweep.py`), and the baseline recipe trains like the published run of seed 0 (`test_baseline_recipe_reproduces_the_published_run`); a repeated full 48-epoch run has not been made.
- The Stage 1b gate passes: the ten published checkpoints give their published dev NLL to 1e-10.
- Epoch times are recorded in the study README (`configs/stage0_timing.yaml`, 0.057 CPU-hours).

## 9. Open points for your review

- **The file name `transformer_v2.py` and the name "Model 03".**
- **AdamW betas.** I propose (0.9, 0.999) for continuity with your AdamW check. (0.9, 0.95) is common for Transformers; I'd keep it out of the search to save budget.
- **Embedding dropout,** fixed at 0 here. It would add a search dimension for an effect I expect to be small.
