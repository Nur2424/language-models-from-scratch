# Configurable Transformer (Model 03): Specification

**Status:** approved.
**Code:** `models/attention/transformer_v2.py`. **Config:** `configs/models/transformer_v2.yaml` (defaults).
**Study:** the recipe and capacity study (`training/recipe_capacity_study/`), Stages 2–6. Study-level decisions are in that study's Stage 0 specification.

Labels: **[T]** mathematics; **[I]** implementation requirement; **[R]** taken from a reference; **[A]** adaptation to our task; **[C]** experimental control.

---

## 1. Model identity

| | |
|---|---|
| Name in code | `TransformerV2LanguageModel`, `TransformerV2Config` |
| Full name | Configurable decoder-only Transformer (Model 03) |
| Base design | Model 02 (GPT-2 style, `models/attention/transformer.py`), unchanged at the default options |
| Options and their references | RMSNorm (Zhang & Sennrich, 2019); SwiGLU (Shazeer, 2020); rotary positions (Su et al., 2021); dropout (Srivastava et al., 2014), placed as in GPT-2 (Radford et al., 2019) |
| Task | Next-character prediction on names, autoregressive |

Model 03 is a new file. `transformer.py` is hash-pinned by the Transformer study's freeze and is not modified; Model 03 reuses none of its code at run time, so that the frozen file never becomes a dependency of new results. Equality with Model 02 is checked by tests instead (§13.2).

## 2. Role and motivation

### 2.1 Problem addressed

The Transformer study fixed one design at about 23k parameters with no regularisation. The recipe and capacity study asks how far the loss falls with a modern recipe, more capacity and later architectural refinements. That needs one model whose size and options are configuration, so that every arm differs from the others only in the options it declares.

### 2.2 Why this design

- **The base is Model 02**, the best model so far, so every result is measured from a known starting point.
- **Each option is one well-defined change** with a reference, and every option can be switched on alone, which the study's leave-one-out ablations need.
- **Dropout is the only regulariser in the model.** Weight decay belongs to the optimiser (study specification §4).

### 2.3 Research questions served

RQ2 (recipe at equal size, through dropout), RQ3 (capacity and depth against width) and RQ4 (refinements) of the study.

## 3. Exact architecture definition

| Component | Definition |
|---|---|
| Vocabulary | K = 27 output classes; input PAD = 27 is never looked up (§5) |
| Context | T ≤ 16 positions: BOS plus up to 15 characters |
| Width, depth, heads | d, L, H with d_k = d / H; d_k = 14 for every study shape (§9) |
| Block | Pre-norm: u = h + Drop(MHA(N₁(h))), h' = u + Drop(FFN(N₂(u))) [R] |
| Final norm | N_f before the output [R] |
| Attention | Causal multi-head scaled dot-product self-attention, biases on Q, K, V, O [R] |
| Output | Tied: logits = N_f(h) Eᵀ, no output bias [R] |

Options:

| Option | Values | Default |
|---|---|---|
| `norm` | `layernorm`: γ ⊙ (x − μ)/√(σ² + ε) + β; `rmsnorm`: γ ⊙ x/√(mean(x²) + ε) | `layernorm` |
| `ffn` | `gelu`: GELU_tanh(xW₁ + b₁)W₂ + b₂, d_ff = 4d; `swiglu`: (SiLU(xW_g) ⊙ xW_u)W_d, no biases, d_ff = round(8d/3) | `gelu` |
| `positions` | `learned`: P[16, d] added to the embedding; `rope`: rotation of Q and K per head, no position parameters | `learned` |
| `dropout` | p ∈ [0, 1): on the attention weights and on each residual branch | 0.0 |

Adaptations and controls:

| Choice | Here | Label | Reason |
|---|---|---|---|
| ε of both norms | 1e-5 | [C] | Same as Model 02; RMSNorm's paper uses 1e-8, immaterial at unit-scale inputs |
| Embedding dropout (GPT-2 `embd_pdrop`) | None | [C] | One dropout rate keeps the search to one dimension; expected small effect |
| Separate attention and residual rates | One p for both | [C] | Same reason |
| SwiGLU biases | None | [R] | As in Shazeer (2020) and later practice; the parameter difference is reported (§4.3) |
| RoPE pairing | Interleaved pairs (2i, 2i + 1) | [R] | As in RoFormer |

## 4. Mathematical formulation

### 4.1 Core equations [T]

Embedding h⁽⁰⁾_t = E[x̂_t] (+ P[p_t] with learned positions), with x̂_t = x_t at valid rows and 0 at padding, and p_t the position of row t (default t).

Block ℓ, with N₁ and N₂ the chosen norm and Drop the dropout of §4.2:

```latex
u = h + \mathrm{Drop}\big(\mathrm{MHA}(N_1(h))\big), \qquad h' = u + \mathrm{Drop}\big(\mathrm{FFN}(N_2(u))\big)
```

Output z_t = N_f(h_t⁽ᴸ⁾) Eᵀ.

### 4.2 Component equations [T]

**Attention**, heads h = 1 … H:

```latex
Q = XW_Q + b_Q,\ K = XW_K + b_K,\ V = XW_V + b_V; \quad
A_h = \mathrm{Drop}\Big(\mathrm{softmax}\Big(\frac{\tilde Q_h \tilde K_h^\top}{\sqrt{d_k}} + M\Big)\Big); \quad
\mathrm{MHA}(X) = [A_1 V_1,\dots,A_H V_H]\,W_O + b_O
```

with Q̃, K̃ = Q, K (learned positions) or their rotations (RoPE), and M the causal mask (0 for s ≤ t, −∞ otherwise).

**RoPE.** For row t with position p_t, and each head's pair (2i, 2i + 1), i = 0 … d_k/2 − 1, with θ_i = 10000^(−2i/d_k):

```latex
\begin{pmatrix}\tilde q_{2i}\\ \tilde q_{2i+1}\end{pmatrix} =
\begin{pmatrix}\cos p_t\theta_i & -\sin p_t\theta_i\\ \sin p_t\theta_i & \cos p_t\theta_i\end{pmatrix}
\begin{pmatrix}q_{2i}\\ q_{2i+1}\end{pmatrix}
```

and the same for k. Since the rotations are orthogonal and compose, q̃_t · k̃_s depends on the positions only through p_t − p_s.

**SwiGLU.** SiLU(z) = z · σ(z); FFN(x) = (SiLU(xW_g) ⊙ xW_u) W_d, with W_g, W_u ∈ ℝ^{d×d_ff} and W_d ∈ ℝ^{d_ff×d}.

**Dropout.** In training mode, Drop(y) = y ⊙ m / (1 − p) with m_j ~ Bernoulli(1 − p), drawn independently for every element from the model's dropout generator (§7). In evaluation mode, and whenever p = 0, Drop is the identity. It is applied to the attention weights after the softmax, and to the output of each sublayer before the residual addition.

GELU, LayerNorm and the mask are as in the Model 02 specification (§4.2 there).

### 4.3 Parameterization

With n = 2d for LayerNorm (γ, β) or n = d for RMSNorm (γ), and f = round(8d/3):

| Part | Parameters |
|---|---|
| Attention, per block | 4d² + 4d |
| FFN, per block | 8d² + 5d (GELU) or 3·d·f (SwiGLU) |
| Norms, per block | 2n |
| Token embedding (tied) | 27d |
| Learned positions | 16d (none with RoPE) |
| Final norm | n |

Defaults: L(12d² + 13d) + 45d, exactly Model 02's count.

Study shapes (d_k = 14):

| Shape | H | Default options | RMSNorm + SwiGLU + RoPE |
|---|---|---|---|
| 1 × 42 | 3 | 23,604 | 22,596 |
| 2 × 70 | 5 | 122,570 | 120,540 |
| 4 × 98 | 7 | 470,498 | 465,696 |
| 4 × 140 | 10 | 954,380 | 947,520 |
| 2 × 140 | 10 | 480,340 | 475,720 |
| 8 × 70 | 5 | 480,830 | 476,280 |

The 4 × 98 shape is both the third capacity point and the middle of the depth-against-width trio (2 × 140, 4 × 98, 8 × 70; within 2.2% of each other in parameters).

### 4.4 State and information flow

- No state is carried between names. Each forward pass reads one whole padded name.
- **Leakage-free [T]:** norms, the feed-forward block, dropout and residual additions act on one row at a time; attention at row t mixes only rows s ≤ t; RoPE rotates each row by its own position. So row t depends only on x̂₀ … x̂_t. This holds in training mode too, because dropout masks never mix rows.
- **Positions as an input [I]:** as in Model 02, `forward` accepts `positions` [B, T]; with RoPE they set the rotation angles.

### 4.5 Assumptions and limitations

- T ≤ 16: no claim about longer sequences.
- **RoPE at T ≤ 16:** with d_k = 14 the slowest pair turns by p · 10000^(−12/14) ≈ 0.0004 p radians, so only the fastest few pairs carry position over 16 steps. This is faithful to the reference and recorded, not changed. A smaller base is a different option and not part of this study.
- **SwiGLU is not exactly parameter-matched:** it has 5d fewer parameters per block than the GELU block, plus a rounding difference (§4.3).
- Attention weights are not a measure of influence.

## 5. Tensor and interface contract

| Item | Contract |
|---|---|
| `forward(inputs, positions=None)` | As Model 02: inputs [B, T] int64, 1 ≤ T ≤ 16, ids 0 … 26 then PAD (27), right-contiguous; returns logits [B, T, 27] float32 |
| `positions` | [B, T] int64 in 0 … 15, non-decreasing at valid rows; default `arange(T)` |
| Training mode with p > 0 | Requires a dropout generator (§7); `RuntimeError` without one |
| `set_dropout_generator(g)` / `dropout_generator` | A CPU `torch.Generator`; its state is saved and restored by the training code |
| Device, dtype | CPU float32 for the study; float64 for reference tests |
| Errors | `ValueError` for invalid inputs, as Model 02; `ValueError` at construction for an invalid configuration (§9) |
| Vocabulary (amendment, recipe and capacity study Stage 5) | Any object with `num_classes`, `pad_id`, `bos_id`, `eos_id`, `decode` and `to_dict` is accepted, not only `utils.vocabulary.Vocabulary`; otherwise `TypeError`. K = `num_classes` and PAD = `pad_id`. Behaviour with a `Vocabulary` is unchanged. `from_checkpoint` still rebuilds only a `Vocabulary`; token models are loaded through `load_state_dict` |

## 6. PyTorch implementation policy

### 6.1 Permitted

`nn.Parameter`, `nn.Module`, `nn.ModuleList`, tensor operations, `torch.softmax`, `torch.sigmoid`, `torch.tanh`, `torch.rand` with an explicit generator, `masked_fill`. All weights are raw `nn.Parameter` tensors.

### 6.2 Prohibited

`nn.Linear`, `nn.LayerNorm`, `nn.RMSNorm`, `nn.Dropout`, `nn.functional.dropout`, `nn.SiLU`, `nn.GELU`, `nn.MultiheadAttention`, `nn.Transformer*`, `F.scaled_dot_product_attention`, packaged language-model modules, and any use of the global random state.

### 6.3 Manual implementation requirements [I]

- One function each for causal attention, LayerNorm, RMSNorm, GELU, SiLU, RoPE and dropout. Every block calls the same functions.
- The RoPE cos and sin tables for 16 positions are built once per model and indexed by `positions`.
- Weight tying: the output uses the same tensor as the token embedding.
- Dropout draws masks only from the model's dropout generator, and only in training mode with p > 0. So a model with p = 0 never consumes random numbers.

### 6.4 Shared utility integration

`utils.vocabulary`, `utils.data.make_next_token_sequences`, `utils.reproducibility` (`make_generator`, `derive_seed(seed, "init")` and `derive_seed(seed, "dropout")`), `utils.checkpoint`, `utils.generation.sample_next_token`.

## 7. Initialization and parameter sharing

Initialisation uses one generator (`derive_seed(seed, "init")`) in this fixed order, which equals Model 02's at the default options:
1. the token embedding E;
2. the learned positions (only with `learned`);
3. then, for each block, Q, K, V, O and the feed-forward matrices.

| Parameter | Initial value [R] |
|---|---|
| E | N(0, 0.02²) |
| P (learned) | N(0, 0.01²) |
| W_Q, W_K, W_V | N(0, 0.02²) |
| W_O | N(0, (0.02/√(2L))²) |
| W₁ (GELU) or W_g, then W_u (SwiGLU) | N(0, 0.02²) |
| W₂ (GELU) or W_d (SwiGLU) | N(0, (0.02/√(2L))²) |
| Biases | 0 |
| Norm γ (and β) | 1 (and 0) |

Dropout masks come from a second generator, `derive_seed(seed, "dropout")`, kept separate from the `init` and `data` streams. So changing p never changes the initial weights or the batch order.

Sharing: one E for input and output; positions share all weights within a layer; layers share nothing.

**Expected initial statistics [T]** (checked in §13.2): as Model 02, logits are small and the initial loss is just above ln 27. RMSNorm and SwiGLU do not change that order of magnitude; the tests record the measured values for each option.

## 8. Forward-pass specification

1. Validate the inputs; x̂ = inputs with PAD → 0; default positions.
2. Embedding (plus learned positions).
3. For each block: N₁ → attention (rotating Q and K with RoPE; dropout on the weights) → dropout → residual; N₂ → feed-forward → dropout → residual.
4. Final norm; logits = h Eᵀ.

Shape trace, 4 × 98, H = 7, B names: [B, T] → [B, T, 98] → Q, K, V [B, 7, T, 14] → scores and weights [B, 7, T, T] → heads [B, T, 98] → feed-forward [B, T, 392] (GELU) or [B, T, 261] (SwiGLU) → [B, T, 98] → logits [B, T, 27].

## 9. Configuration

`TransformerV2Config(d_model=42, num_layers=1, num_heads=3, max_len=16, norm="layernorm", ffn="gelu", positions="learned", dropout=0.0)` is a frozen dataclass. Construction refuses:
- a `d_model` not divisible by `num_heads`;
- an odd d_k with `rope`;
- p outside [0, 1);
- unknown option names;
- `max_len` ≠ 16.

The YAML file holds the defaults; study arms declare their configuration in the study's stage configuration files.

## 10. Numerical stability and edge cases

| Case | Handling |
|---|---|
| Fully masked row | Impossible (diagonal kept); asserted in tests |
| Softmax overflow | Row maximum subtracted (`torch.softmax`) |
| Norm of a zero vector | ε prevents division by zero; LayerNorm gives β, RMSNorm gives 0 |
| Dropout of a whole attention row | Possible when p > 0. The row then contributes zeros, which is standard and handled correctly by the scaling |
| T = 1, B = 0 | As Model 02 |
| Non-finite values | Detected by the training code, not by the model |

## 11. Complexity and resource profile

Per name and layer: projections 4Td², scores and mixing 2T²d, feed-forward 8Td² (GELU) or about 8Td² (SwiGLU), RoPE O(Td). Measured on the author's Mac (single thread, 50 epochs, AdamW): 1.7 min at 1 × 42 up to about 21 min at about 1M parameters. The study records the final times.

## 12. Diagnostics

The model exposes logits only. Per-position NLL, gradient norms and clipping statistics are computed by the study's training and evaluation code. Attention internals are out of scope for this study.

## 13. Test plan

### 13.1 General tests

- Output shape, dtype and device; B = 0 and T = 1; every option combination.
- Exact parameter counts against §4.3 for all study shapes and all option combinations.
- Configuration and input validation errors (§5, §9).
- Determinism: the same seeds give identical parameters and outputs.
- Weight tying: the output weight is the embedding tensor itself.
- Prohibited modules absent (§6.2), checked over `model.modules()` and the source.

### 13.2 Mathematical verification

- **Equality with Model 02:** at the default options and the same `init` generator, Model 03 has the same parameter values (by name mapping) and gives bit-identical logits to `TransformerLanguageModel(variant="gpt2_style")`, for 1 × 42, 2 × 30 and 3 × 24 (Model 02's study shapes, with H = 3).
- **Independent reference implementation** in float64 (`tests/models/attention/transformer_v2_reference.py`, written separately): loops over heads and positions, with its own norms, SiLU, GELU and RoPE. Logits equal the model's to 1e-10 for every combination of `norm`, `ffn` and `positions`, at two small shapes.
- **No leakage:** changing every token after row t leaves rows ≤ t unchanged, for every option, in evaluation mode and in training mode with a fixed dropout seed.
- **RMSNorm:** the output's root-mean-square equals γ; scale invariance RMSNorm(cx) = RMSNorm(x) for c > 0.
- **RoPE:**
  - rotation preserves the norm of each query and key;
  - q̃_t · k̃_s is unchanged when both positions shift by the same amount;
  - position 0 is the identity;
  - values against the formula.
- **SwiGLU and SiLU:** against their formulas.
- **Dropout:**
  - evaluation mode, and p = 0 in any mode, equal the model without dropout and consume no random numbers;
  - training mode with the same dropout seed is bit-identical;
  - the empirical keep rate over a large tensor is within 4 standard errors of 1 − p;
  - the mean is preserved within tolerance;
  - restoring a saved generator state reproduces the next masks.
- **Initialisation statistics:** the empirical std of each parameter group is within tolerance of §7 (over seeds); the initial loss is recorded for each option.
- **Gradient check:** `torch.autograd.gradcheck` in float64 on a tiny configuration (d = 8, H = 2, L = 2) for every combination of `norm`, `ffn` and `positions`, with p = 0.

### 13.3 Learning and behaviour checks

- Overfitting check: on 32 names, 300 AdamW steps (learning rate 1e-2) reduce the training NLL below 1.0 for the defaults and for the full option bundle.
- Generation produces only valid ids, stops at EOS, never exceeds 15 characters, and runs in evaluation mode.

## 14. Checkpoint and serialization contract

Checkpoints through `utils.checkpoint` hold:
- the model state;
- the `TransformerV2Config`;
- the vocabulary;
- the parameter SHA-256.

`from_checkpoint` rebuilds the model and refuses a different class, configuration or vocabulary. The RoPE tables are not stored; they are recomputed. The dropout generator's state is not part of the model checkpoint: training checkpoints store it (study specification §4).

## 15. Generation or inference behaviour

As Model 02: `generate(num_samples, *, max_length=15, generator=None, temperature=1.0, top_k=None, top_p=None)`, always in evaluation mode, so dropout is off.

## 16. Implementation scope and boundaries

- **In scope:** `models/attention/transformer_v2.py`, `configs/models/transformer_v2.yaml`, `tests/models/attention/test_transformer_v2.py` and `transformer_v2_reference.py`.
- **Out of scope:**
  - any change to `transformer.py`, other models, shared utilities or published studies;
  - training code (study specification);
  - KV caching, mixed precision;
  - embedding dropout;
  - other attention variants.

## 17. Acceptance criteria

- [x] Specification approved.
- [x] All tests of §13 pass natively on the author's Mac (114 tests in `tests/models/attention/test_transformer_v2.py`).
- [x] Bit-identical equality with Model 02 at the defaults (`test_equals_model_02_at_defaults`).
- [x] Reference agreement to 1e-10 for every option combination (`test_reference_implementation`).
- [x] Parameter counts match §4.3 exactly (`test_study_shape_parameter_counts`, `test_parameter_count_formula`).
- [x] Completion approved by the author before any study run.

## 18. Open decisions

| # | Decision | Proposal |
|---|---|---|
| 1 | Study shapes | Adopted: a fixed head dimension of 14 (Model 02's): 1 × 42, 2 × 70, 4 × 98, 4 × 140, with the depth-against-width trio 2 × 140, 4 × 98, 8 × 70. This replaces the plan's 2 × 64, 4 × 96, 4 × 144, 2 × 136 and 8 × 68, because 2 × 136 and 8 × 68 have an odd head dimension (17), which RoPE cannot use; a fixed head dimension also removes it as a confound across sizes. The plan is updated accordingly |
| 2 | One dropout rate for attention and residual | Adopted (§3) |
| 3 | RoPE base 10,000 | Kept, as in the reference; limitation recorded (§4.5) |
| 4 | SwiGLU width round(8d/3), no biases | Adopted; difference reported (§4.3) |
