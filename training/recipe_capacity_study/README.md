# Recipe and capacity study

How far the loss on names falls with a modern training recipe, more capacity, architectural refinements and other tokenizations, starting from Transformer (GPT-2), and how much each change contributes. The design is in [`STAGE0_SPEC.md`](STAGE0_SPEC.md); the model is [Model 03](../../models/attention/transformer_v2_spec.md).

## Code

| File | Role |
|---|---|
| `splits.py` | The two data views: **search** (train-inner and inner-val, carved from the training split) and **confirmation** (train and dev). Never returns the test split |
| `recipe.py` | The recipe (optimiser, schedule, weight decay, clipping) and the training loop: deterministic, resumable, stoppable at a rung |
| `evaluation.py` | NLL per character, by position, and for probability-averaged ensembles |
| `sweep.py` | Runs a declared stage with parallel workers and successive halving; keeps the compute ledger |
| `run_lock.py` | Only one runner at a time |
| `configs/budget.yaml` | The 45 CPU-hour budget: each stage's share and the reserve |
| `configs/<stage>.yaml` | One file per stage, written before the stage runs |

## Running a stage

```bash
python3 -m training.recipe_capacity_study.sweep plan training/recipe_capacity_study/configs/<stage>.yaml   # arms and rungs, no training
python3 -m training.recipe_capacity_study.sweep run  training/recipe_capacity_study/configs/<stage>.yaml --workers 4
python3 -m training.recipe_capacity_study.sweep ledger   # CPU-hours used
```

A run interrupted at any point resumes from its last finished epoch when the same command is repeated. A stage whose share of the budget is used stops; continuing needs `--use-reserve "<reason>"`, and the reason is recorded in `ledger.json`.

Results go to `results/experiments/recipe_capacity_study/<stage>/<arm>/seed_<s>/`, with `stage.json` and `summary.json` per stage.

## Measured epoch times

From `configs/stage0_timing.yaml` on the author's Mac (search view, AdamW, four runs in parallel, one thread each), CPU seconds per training epoch:

| Shape | Heads | Parameters | s / epoch | Epoch cap (30-minute runs) |
|---|---:|---:|---:|---:|
| 1 × 42 | 3 | 23,604 | 2.7 | 80 |
| 2 × 70 | 5 | 122,570 | 7.9 | 80 |
| 4 × 98 | 7 | 470,498 | 20.9 | 80 |
| 4 × 140 | 10 | 954,380 | 28.1 | 64 |
| 2 × 140 | 10 | 480,340 | 15.2 | 80 |
| 8 × 70 | 5 | 480,830 | 27.2 | 66 |

The times were measured before the per-step parameter check moved to once per epoch, which saves a further 5–15%.

## Stage 1: reference points

Run on the author's Mac; 0.19 of Stage 1's 0.5 CPU-hours. 1a and 1d are on the search view (inner-val), 1c on dev, so 1c's numbers are not comparable with the other two.

**1a, Kneser-Ney (inner-val NLL by order):** 2.823, 2.456, 2.229, 2.077, **2.021**, 2.044, 2.095 for orders 1–7. Each added character gains 0.366, 0.227, 0.152 and 0.056 up to order 5. From order 6 the model gets worse: 13% and 19% of inner-val contexts are unseen at orders 6 and 7. The best order is 5, which becomes the non-neural baseline of Stage 6. Order 2 (2.456) agrees with the statistical bigram's 2.457, as the sanity check requires.

**1c, ensembles of the ten published Transformer (GPT-2) checkpoints (dev NLL, mean over all subsets of size k):** 2.032, 1.998, 1.987, 1.978 and 1.971 for k = 1, 2, 3, 5 and 10. The full ensemble gains 0.061 over the mean single model. Dev is slightly optimistic here, because dev chose those checkpoints' epochs.

**1d, data size (the baseline, plain SGD 0.1, equal numbers of updates, 2 seeds, inner-val NLL):** 2.154 on 25% of train-inner, 2.087 on 50% and 2.039 on 100%. Each doubling of the data gains 0.067, then 0.048. The 100% runs are Stage 2's SGD reference.

**Against the written predictions:**
- Kneser-Ney gains most of its benefit by orders 4–5: **held**.
- Kneser-Ney's best order is worse than the neural models: **not held** against the baseline measured here. On the same inner-val set, order 5 (2.021) is 0.018 better than the baseline Transformer (2.039, two seeds). The neural 8-character models of earlier studies were not measured on inner-val, so the comparison stops at this baseline.
- The ensemble gain is 0.01–0.03: **not held**. It is 0.061, and 0.033 already with two models.

**What this changes for the next stages (interpretation, not tested):** at 23.6k parameters and with plain SGD, the baseline does not even match a count-based model. The baseline is also still strongly limited by data: doubling the data gains five times the 0.01 margin. Both point to the recipe and capacity of Stages 2–3 as the levers to test, and Kneser-Ney order 5 is the first bar to clear.

## Stage 2: recipe at the baseline's size

Run on the author's Mac: 1 × 42, 3 heads, 23,604 parameters; search view; seeds 200 and 201. Stage 2 used 2.66 of its 3.0 CPU-hours (the ledger has the exact figure). Scores are the mean over the two seeds of each run's best inner-val NLL.

**Epoch budget.** E = 60 from the pilot (AdamW 3e-3, dropout 0.1, weight decay 0.01). The margin came from the seed SE (0.0019); this was reviewed and accepted, because the curve only fluctuates between 2.037 and 2.043 from epoch 55 on.

**Block 1, optimiser, learning rate and schedule (no regularisation, batch 32):** every warm-up and cosine arm (2.0235–2.0281) beat every constant-rate arm (2.0310–2.0613). The extension to 5e-4 gave 2.0259. All cosine rates from 5e-4 to 8e-3 were within the near-tie margin, and the rule chose 5e-4, the smallest. Because the rule prefers small rates, it walked to the edge of a flat region. This is recorded as a weakness of the rule.

**Block 2, weight decay × dropout (at 5e-4):** weight decay changed nothing (2.0254–2.0273 at dropout 0). Dropout made the model worse at this rate: 2.043–2.046 at 0.1 and 2.068–2.073 at 0.2.

**Block 3, batch size:** batch 64 at 1e-3 gave 2.0203, better than batch 32 at 5e-4 (2.0259) outside the margin. Batch 64 at a low rate trained too little: 2.077 at 2.5e-4.

**Interaction check (batch 64, learning rate × dropout):** the effect of dropout depends on the learning rate. At 2e-3, dropout 0.1 is the best arm, 2.0163 (seeds 2.0140 and 2.0185). Without dropout at the same rate the score is 2.0212; with dropout at 5e-4 it is 2.057. So Block 2's finding that dropout hurts holds only at the low rate it was measured at.

**Recipe chosen for Stage 3:** AdamW 2e-3 (betas 0.9 and 0.999), warm-up and cosine decay over 60 epochs, batch 64, dropout 0.1, weight decay 0, clipping at 1.0. Its inner-val NLL is **2.0163**:
- 0.023 better than the plain-SGD baseline (2.0391);
- 0.004 better than Kneser-Ney order 5 (2.0206);
- descriptive only, with two seeds.

**Against the prediction** (a gain of 0.005–0.02 at this size): slightly exceeded, at 0.023.

**Open edges.** The chosen learning rate and dropout are both at the top of the values tried. Stage 3's grid at every size, 1 × 42 included, varies both beyond them.

**Observation.** In the arms without dropout, clipping at norm 1.0 is active on 80–100% of the steps late in training. With dropout it never triggers. AdamW normalises the size of each update, so clipping mostly changes how gradients are weighted against each other over time. It stays fixed for consistency, and the report will mention it.

## Stage 3: capacity × regularisation

Run on the author's Mac, using 10.4 of Stage 3's 16 CPU-hours (13.3 of the study's 45 in total).
- **Fixed for every size (from Stage 2):** AdamW, warm-up and cosine decay over 60 epochs, batch 64, clipping at 1.0, weight decay 0.
- **Retuned at each size:** learning rate {1e-3, 2e-3, 4e-3} × dropout {0.1, 0.2, 0.3}, with successive halving (15 → 30 → 60 epochs).
- **Data and scores:** search view, seeds 200 and 201. A score is the mean of the two seeds' best inner-val NLL.

**Capacity curve.** Head dimension 14; the winner at every size is 2e-3 with dropout 0.1.

| Shape | Parameters | Inner-val NLL | Gain over the size before |
|---|---:|---:|---:|
| 1 × 42 | 23,604 | 2.0163 | |
| 2 × 70 | 122,570 | 1.9695 | 0.047 |
| 4 × 98 | 470,498 | 1.9611 | 0.008 |

4 × 98 gained less than 0.01 over 2 × 70, so by the stopping rule 4 × 140 was not run. More dropout hurt at every size: 0.2 cost 0.08–0.10 at 1 × 42, about 0.08 at 2 × 70 and about 0.06 at 4 × 98, and 0.3 cost more.

**Edge extensions (dropout 0.0, the edge below the grid).**
- 1 × 42: already run in Stage 2, 2.0212 against 2.0163.
- 2 × 70: 2.0051 against 1.9695.
- 4 × 98: 2.0009 against 1.9611.

So dropout 0.1 is an interior optimum at every size. Going without it costs more the larger the model: 0.005, 0.036 and 0.040.

**Depth against width at about 475k parameters** (each at 4 × 98's settings, which may favour 4 × 98):
- 8 × 70: **1.9577**;
- 4 × 98: 1.9611;
- 2 × 140: 1.9711.

From 2 to 8 layers the score improves by 0.013, beyond the margin. The difference between 8 × 70 and 4 × 98 (0.003) is within the noise. 8 × 70 is Stage 3's winner by the selection rule.

**Overfitting.** The larger models reach their best inner-val epoch at 24–42 of 60. At that epoch their train NLL is 1.69–1.77, about 0.2–0.25 below inner-val; at 1 × 42 the gap was about 0.08.

**Checks on 8 × 70** (these replace the planned weight-decay check on the ladder winner and the 90-epoch check, as approved):
- **Weight decay 0.1: 1.9526** (seeds 1.9489 and 1.9562), 0.005 better than without weight decay. This is outside the selection margin but below the 0.01 smallest effect of interest. Stage 2's finding that weight decay changes nothing, measured on a small model at a low rate, does not carry over to a larger model that overfits.
- **A shorter schedule (E = 40): 1.9568,** the same as 60 epochs (1.9577). The schedule length is not what limits these models.

**Configuration carried to Stage 4:**
- 8 × 70, 5 heads, 480,830 parameters;
- AdamW 2e-3, warm-up and cosine over 60 epochs;
- batch 64, dropout 0.1, weight decay 0.1, clipping at 1.0.

Its inner-val NLL is **1.9526**:
- 0.087 better than the plain-SGD baseline (2.0391);
- 0.068 better than Kneser-Ney order 5 (2.0206);
- 0.064 better than Stage 2's recipe at the baseline's size (2.0163).

These are two-seed, descriptive values. Claims are made only in Stage 6.

**Against the predictions:**
- The best size lies between 100k and 1M parameters: **held** (123k–481k).
- The total gain over the baseline is 0.03–0.08: **slightly exceeded**, at 0.087.

**Open points:** only one weight-decay value (0.1) was tried, and it was not combined with other dropout rates. Weight decay 0.1 is the largest value tried in the whole study, so a larger one could still help. Stage 4 keeps both settings fixed.

## Stage 4: architectural refinements

Run on the author's Mac on 8 × 70 with Stage 3's recipe: 2 seeds per arm, every run also evaluating an exponential moving average (EMA, decay 0.999) of its weights. It used 7.83 CPU-hours; the share was 7.2, so 0.63 came from the reserve. The overshoot came from the four runs already in progress when the share was reached. In total, 21.1 of the study's 45 CPU-hours have been used.

Scores are the mean of the two seeds' best inner-val NLL.

| Arm | Raw weights | EMA weights |
|---|---:|---:|
| Base (LayerNorm, GELU, learned positions, 5 heads; Stage 3, no EMA) | 1.9526 | not measured |
| Bundle: RMSNorm + SwiGLU + RoPE | 1.9549 | 1.9261 |
| Bundle − RMSNorm | 1.9541 | 1.9267 |
| Bundle − SwiGLU | 1.9488 | 1.9332 |
| Bundle − RoPE | 1.9572 | 1.9269 |
| 2 heads | 1.9475 | 1.9386 |
| 10 heads | 1.9558 | 1.9413 |

**Decisions by the rules of `STAGE4_SPEC.md` §4** (paired by seed, margin max(0.003, 2 SE)):
- **The bundle against the base:** +0.0023 ± 0.0033, no gain.
- **Removing each component, on raw weights:**
  - RMSNorm: −0.0007, not kept;
  - SwiGLU: −0.0061, not kept (the bundle is better without it);
  - RoPE: +0.0023 within a margin of 0.0046, not kept.
  - So no component is kept, and the base architecture is carried forward.
- **Head count:** 2 heads −0.0050 against a margin of 0.0071, and 10 heads +0.0033; neither is adopted.
- **EMA: adopted.** Over all 12 runs the EMA weights are 0.021 ± 0.0025 better than the raw weights of the same run, beyond the 0.01 smallest effect of interest.

**Against the predictions:**
- The bundle gains less than 0.01: **held** (it gains nothing).
- EMA gains a small but real amount: **not held**, because the gain is large, 0.021.

**Open point: EMA changes the architecture ranking.** The component rules were written to use raw weights, but the final model will be evaluated with EMA weights, and under EMA the ranking differs:
- every SwiGLU arm scores 1.926–1.927 with EMA, the arms without SwiGLU 1.933–1.941;
- so on raw weights SwiGLU looks harmful (−0.006 for removing it), and on EMA weights helpful (removing it costs +0.007).

The base architecture itself was never evaluated with EMA, so the configuration that the rules carry forward has no EMA score yet.

**Amendment check (`STAGE4_SPEC.md` §7).** The base architecture with EMA (`configs/stage4_base_ema.yaml`, 0.87 CPU-hours from the reserve) scores **1.9385** with EMA weights. Its raw scores reproduce Stage 3's runs exactly, which confirms that EMA leaves training untouched. The bundle with EMA scores **1.9261**, 0.0124 better, beyond the margin and beyond the 0.01 smallest effect of interest. By the amended rule, the bundle goes to Stage 6.

Under EMA, removing RMSNorm (1.9267) or RoPE (1.9269) changes the bundle's score by less than 0.001. Removing SwiGLU costs 0.007 (1.9332). So under EMA, the SwiGLU block is the component that matters, and the opposite of its effect on raw weights. One plausible reading, not tested: the SwiGLU arms reach their best raw epoch earlier and overfit more (best raw epochs 24–35, against 40–42 for the base and for the bundle without SwiGLU), and averaging the weights recovers what that costs.

**Configuration carried to Stage 6:**
- **Model:** 8 × 70, 5 heads, RMSNorm, SwiGLU, rotary positions, 476,280 parameters.
- **Recipe:** AdamW 2e-3, warm-up and cosine over 60 epochs, batch 64, dropout 0.1, weight decay 0.1, clipping at 1.0.
- **Evaluation:** with EMA weights (decay 0.999).
- **Score:** inner-val NLL **1.9261** with EMA:
  - 0.113 better than the plain-SGD baseline (2.0391);
  - 0.095 better than Kneser-Ney order 5 (2.0206).
- Two seeds, descriptive.

**Budget:** in total, 22.0 of the study's 45 CPU-hours have been used, 1.5 of them from the reserve.

## Stage 5: tokenization

Run on the author's Mac, at 2 × 70 with Stage 3's 2 × 70 recipe plus EMA (decay 0.999), on the search view, with seeds 200 and 201. The tokenizers are BPE with total vocabularies 64, 128 and 256 and Unigram LM with 128 and 256. All are written from scratch and learned from train-inner names only (`STAGE5_SPEC.md`).

A score is NLL per character on inner-val: −log P(name) summed over names, divided by the letters + 1. It is taken from each run's best EMA epoch and averaged over the two seeds. The primary score uses the canonical segmentation. The secondary score sums over every segmentation, enumerated, at most 160 per name.

| Arm | Tokens per name | Per-character NLL | Against characters | All segmentations |
|---|---:|---:|---:|---:|
| Characters | 6.1 | **1.9655** | | |
| BPE 64 | 4.45 | 1.9743 | +0.009 | 1.9717 |
| Unigram 128 | 3.91 | 1.9801 | +0.015 | 1.9727 |
| BPE 128 | 3.79 | 1.9842 | +0.019 | 1.9755 |
| BPE 256 | 3.27 | 2.0009 | +0.035 | 1.9847 |
| Unigram 256 | 3.30 | 2.0018 | +0.036 | 1.9826 |

**Decision:** every tokenizer is worse than characters, beyond the margin max(0.003, 2 SE). So no tokenizer qualifies, Step B is not run, and Stage 6 uses characters. The plan's secondary Stage 6 comparison of a tokenization finalist against F2 is dropped.

**What the results show:**
- **The larger the vocabulary, the worse the score.** At equal vocabulary, BPE and Unigram are close.
- **It is not caused by the canonical segmentation.** Summing over all segmentations lowers the token scores by 0.003–0.019, and BPE 64 still ends 0.006 above characters.
- **It is not caused by rare tokens.** Every inner-val token occurs at least 10 times in train-inner.
- **Token models overfit more.** EMA gains 0.016–0.022 over the raw weights for them, against 0.004 for characters.
- **The character runs check the setup.** Their raw-weight score, 1.9695, reproduces Stage 3's 2 × 70 result.

**By name length** (difference from characters, seed means; descriptive, with no intervals):
- **Lengths 4–8 (2,366 of 2,578 inner-val names):** every tokenizer is worse, by 0.005–0.021 at BPE 64 and 0.024–0.052 at vocabulary 256.
- **Length 9 (108 names):** mixed; BPE 64 is better by 0.010, the others are worse by 0.009–0.047.
- **Length 3 (57 names):** every tokenizer is better, by 0.026–0.083.
- **Length 10 and longer (43 names, pooled):** every tokenizer is better, by 0.007–0.073.
- **Length 2:** only 4 names, so it is not interpreted.

Tokens help on the short and the long names and lose on the typical ones, and the typical ones decide the mean. The groups at the ends are small, so this is a pattern to note, not a finding.

**Against the prediction** (characters win by at least 0.01 at vocabulary 256, and the gap narrows at 64): **held**, 0.035–0.036 at 256 and 0.009 at 64.

**A bug, recorded:** the first run of the four larger tokenizers stopped every run after epoch 1. The divergence rule compared the training NLL with ln 27, which is right only for 27 characters; a token model starts near ln V. The rule now compares with ln V, which is the same rule for characters. The stopped runs are kept in `_stage5a_ln27_bug/` and are not counted in the ledger: 0.016 CPU-hours.

**Budget:** Stage 5 used 1.60 of its 3.0 CPU-hours. In total, 23.6 of the study's 45 have been used, 1.5 of them from the reserve.
