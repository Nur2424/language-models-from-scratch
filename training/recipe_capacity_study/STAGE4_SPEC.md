# Recipe and capacity study: Stage 4 specification (architectural refinements)

Status: approved.

**Question (RQ4):** on the best configuration so far, do the refinements of recent Transformers each gain at least 0.01: RMSNorm, SwiGLU, rotary positions, the number of heads, and an exponential moving average (EMA) of the weights?

Everything runs on the search view. The share is 6 CPU-hours.

## 1. Base configuration (from Stage 3)

- **Model:** 8 × 70, 5 heads of 14, 480,830 parameters, learned positions, LayerNorm, GELU.
- **Recipe:** AdamW 2e-3, warm-up and cosine over 60 epochs, batch 64, dropout 0.1, weight decay 0.1, clipping at 1.0.
- **Score:** 1.9526 (`stage3_checks:ad77dd7328da`, seeds 200 and 201).

These runs are reused as the base, not trained again.

## 2. Arms

| Arm | Change from the base | Parameters |
|---|---|---:|
| Bundle | RMSNorm + SwiGLU + RoPE | 476,280 |
| Bundle − RMSNorm | SwiGLU + RoPE | |
| Bundle − SwiGLU | RMSNorm + RoPE | |
| Bundle − RoPE | RMSNorm + SwiGLU | |
| 2 heads | d_k = 35 (learned positions) | 480,830 |
| 10 heads | d_k = 7 (learned positions) | 480,830 |

SwiGLU keeps the parameter count within about 1% (Model 03 specification §4.3). Changing the number of heads changes no parameter count. The head-count arms stay on the base because both have an odd head dimension, which rotary positions cannot use. This is recorded as a limitation: the head count is tested without the bundle.

**EMA is not a separate arm.** Every Stage 4 run also keeps an exponential moving average of its weights and evaluates it on inner-val after every epoch, next to the raw weights. That gives a paired comparison inside the same run, for the cost of one more evaluation per epoch.
- **Update:** decay 0.999 per update step. That is a time constant of 1,000 steps, about 2.8 epochs at batch 64.
- **Start:** the average starts as the initial weights.
- **Dropout:** the average is used for evaluation only and never trains.

## 3. Seeds and budget (for your approval)

The plan asked for 3 seeds. At 8 × 70 a run costs about 0.57 CPU-hours, so the 6 arms with 3 seeds would cost about 10.3. I propose:
- **2 seeds (200 and 201),** as in every screening stage so far, for **12 runs, about 7.2 CPU-hours** including EMA evaluation;
- **a declared transfer of 1.2 CPU-hours** from the reserve, which now includes Stage 3's unused 5.6.

The alternative, dropping one head-count arm, would fit within 6.0, but the head-count question would then have only one side.

## 4. Decision rules (written before any run)

With 2 seeds, every difference is a mean over the two seeds, paired by seed. Its SE is the SE of the two per-seed differences. Scores are each run's best inner-val NLL, as before.
- **Bundle components:** a component is kept only if removing it from the bundle worsens the score by more than max(0.003, 2 SE). The configuration carried forward is the bundle minus every component that is not kept. If no component is kept, the base is carried forward.
- **Head count:** another head count replaces 5 only if it beats the configuration carried forward by more than max(0.003, 2 SE).
- **EMA:** adopted for evaluation if, over all 12 runs, the best EMA score beats the best raw score of the same run by more than max(0.003, 2 SE) on average.
- **Interpretation:** a difference smaller than 0.01 is reported as below the smallest effect of interest, even when a rule above adopts it.

**The written prediction (from the plan):** the bundle gains less than 0.01 in total, and EMA gains a small but real amount.

## 5. Code

- **EMA in `recipe.py`:**
  - a new recipe field `ema_decay` (default None, which disables it);
  - when set, the training loop updates the average after every optimiser step;
  - every epoch row adds `ema_selection_nll`;
  - `status.json` adds `best_ema_selection_nll` and its epoch;
  - `model_best_ema.pt` is saved.

  A field left at None is not written into run configurations, so earlier arm keys and records are unchanged.
- **Tests:**
  - EMA off leaves training and records bit-identical to the current code;
  - EMA on leaves the training itself bit-identical (the same parameter hashes per epoch);
  - the update matches a hand calculation;
  - the average is saved and restored when a run resumes;
  - earlier stage files keep their arm keys.
- **`stage4.py`** applies the rules of §4. Its `summary` command reports every arm against the base, with the paired difference, its SE and the decision.

## 6. Outputs

A Stage 4 note in the study README records:
- each arm's score and its paired difference from the bundle or the base;
- the EMA effect;
- the configuration carried to Stage 6;
- the prediction against the result.

**Cost:** about 7.2 CPU-hours, roughly 2 hours of machine time on 4 workers.

## 7. Amendment after Stage 4's results (approved before the check below was run)

**Why.** EMA was adopted, with a gain of 0.021 ± 0.0025, so the final model is evaluated with EMA weights. Under EMA the ranking of the arms differs from the ranking on raw weights: the arms with SwiGLU score 1.926–1.927, the arms without it 1.933–1.941. §4 decided the components on raw weights. The base architecture, which §4 carries forward, has no EMA score.

**Change.**
- **One check:** the base architecture with EMA (decay 0.999), seeds 200 and 201, the full 60 epochs. Stage file `configs/stage4_base_ema.yaml`, run on the reserve.
- **The configuration taken to Stage 6** is chosen between two candidates by mean best EMA inner-val NLL:
  - the base with EMA (this check);
  - the bundle with EMA (Stage 4).
- **Margin and tie-break:** the selection rule's margin, max(0.002, SE of the lower candidate's two seeds). Within the margin, the base is preferred, as the simpler configuration.

§4's decisions on raw weights stay in the record as they were made. The report states that this rule was changed after Stage 4's results, and why.
