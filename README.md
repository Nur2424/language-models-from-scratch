# Language Models From Scratch

Character-level language models that learn to write first names, built step by step from a counting bigram to modern Transformers. Every model is implemented in PyTorch from a written specification, and every step is tested in a controlled experiment that asks one question: **what does this change actually buy?**

In plain terms: each model reads a name one character at a time and predicts the next character. How well it does is measured as the average *surprise* on names it has never seen (negative log-likelihood per character, lower is better). The project compares models fairly, with fixed rules decided before the results, ten random seeds per model and a test set that is used only once.

**At a glance**

- **Six studies, from a counting bigram to modern Transformers:** counting and neural bigrams, an MLP with and without BatchNorm, a hierarchical "WaveNet-style" tree, a vanilla RNN, three Transformers (the 2017 design, the GPT-2 design and a modern variant), a Kneser-Ney n-gram model and two subword tokenizers.
- **Best model:** an 8-layer Transformer with 476k parameters reaches **1.933 nats per character** on the test split, 0.111 below the GPT-2-style Transformer of about 23k parameters from the Transformer study (2.044). A uniform guess scores 3.296.
- **Main findings:** at equal size, the GPT-2-style Transformer beats an RNN and the tree, but through short-range context rather than by looking further back; within a fixed compute budget, model size and a modern training recipe gain far more than architecture; subword tokenizers do not beat characters on names.
- **Methods:** specifications before code, predeclared hypotheses and decision rules, paired seeds, confidence intervals, a smallest effect of interest of 0.01 nats, test data used once after a hash freeze, and negative results reported as found.
- **Engineering:** recurrence and attention written by hand on PyTorch tensors, checked against independent float64 implementations; more than 2,000 tests; everything runs on a laptop CPU.

[Generated names](#what-the-best-model-generates) · [Questions](#motivation-and-research-questions) · [Data](#data-and-evaluation) · [Models](#models) · [Method](#how-the-experiments-are-run) · [Studies](#the-studies) · [Results](#results) · [Findings](#key-findings) · [Engineering](#implementation-and-engineering) · [Reproduce](#reproduce) · [Limitations](#limitations) · [Foundation](#foundation-and-what-this-repository-adds) · [References](#references-and-acknowledgements)

## What the best model generates

Names sampled from the repository's best single model, an 8-layer Transformer with a test NLL of 1.93 nats per character, trained only on the training split of `data/names.txt`.

**New names it invented** (in the dataset nowhere):
`seraphia` · `emberline` · `rosaliana` · `starlith` · `miraclaire` · `havenleigh` · `liliagrace` · `sirinity` · `kalixton` · `harriston` · `solliver` · `edolford`

**Real names it produced without ever seeing them** (they exist only in the held-out dev and test splits):
`jonathan` · `sophia` · `isabella` · `evelyn` · `madison` · `everett` · `dorian` · `celestia` · `greyson` · `elanor` · `harland` · `kensley`

**When it gets adventurous** (sampled at a higher temperature):
`maxwelland` · `christobutin` · `lunamberto` · `waverlingtonge` · `elazabethjamah` · `abdurahmanuchi` · `whennighberth` · `malaysproperie` · `irishberthamch` · `blipporpattso`

These names are picked from 14,000 samples at seven sampling settings. Typical output is less curated: at temperature 1.0, 60% of samples are new names, 35% repeat a name from the training data, and 5% are real names from the held-out splits. The full, unfiltered lists are in [`samples/out/`](samples/out/). To regenerate them: `python3 -m samples.generate_samples`.

## Motivation and research questions

The project began as a way to understand language models from first principles: not by calling a library, but by writing each model from its mathematics and measuring what each new idea contributes. Names are a small, well-defined domain where every model can be trained many times on a laptop, so differences can be measured with statistical care instead of read off a single run.

**Objectives**

1. Implement each model family from a written specification, with tests and independent reference implementations.
2. Compare models under identical data, protocol and seeds, so a difference in loss can be attributed to the change being studied.
3. Report every result with its uncertainty, against rules fixed before the runs, including the results that went against expectations.

**Research questions**, one per study:

| Study | Question |
|---|---|
| Bigram | Do a counting model and a gradient-trained model learn the same distribution? |
| MLP | Which training settings does the MLP need, and how much does a longer context help? |
| WaveNet | Does merging the context hierarchically beat a flat layer at equal size and context, with and without BatchNorm? |
| RNN | How do gradients and dependence on distant characters behave through the recurrence, at initialisation and after training? |
| Transformer | Does attention add value over recurrence and the hierarchical tree at equal size, and where does any advantage come from? |
| Recipe and capacity | How low can the loss go within 45 CPU-hours, and how much do the training recipe, model size, architecture and tokenization each contribute? |

## Data and evaluation

- **Dataset.** [`data/names.txt`](data/): 32,033 first names (29,494 distinct), lowercase `a`–`z`, 2 to 15 characters, from US Social Security records as distributed with Karpathy's makemore. Its source, checksum and statistics are in [`data/README.md`](data/README.md).
- **Split.** 80% train, 10% dev, 10% test, over *distinct* names with a fixed seed (42), so no name appears in two splits: 25,640 / 3,196 / 3,197 names. Splitting is done in code ([`utils/data.py`](utils/data.py)), never by hand.
- **Vocabulary.** 26 letters plus one boundary token `.` that marks both the start and the end of a name: 27 symbols, built from the training split only.
- **Preprocessing.** Each name becomes a sequence of next-character targets, `.emma` → `emma.`. Window models (MLP, tree) see a fixed number of previous characters, padded with `.` at the start of a name; the RNN and Transformers read whole names, padded within a batch and masked out of the loss.
- **Metric.** Mean negative log-likelihood (NLL) per predicted character, in nats, including the end-of-name prediction. It is the average of −ln p(correct next character). A model that guesses uniformly scores ln 27 = 3.296; lower is better. Differences of 0.01 nats or more are treated as meaningful (the smallest effect of interest).
- **Use of the splits.** Training uses the train split. All choices (learning rates, sizes, epoch budgets) are made on dev data or, in the recipe and capacity study, on a held-out part of the training split. The test split is evaluated once per study, after everything is fixed.

## Models

| Model | Idea | Parameters | Context | Code and specification |
|---|---|---:|---|---|
| Statistical bigram | Count character pairs; add-α smoothing | 729 counts | 1 character | [`models/statistical/`](models/statistical/) |
| Kneser-Ney n-gram | Interpolated modified Kneser-Ney, orders 1–7 | counts | up to 6 characters | [`models/statistical/`](models/statistical/) |
| Neural bigram | One weight matrix trained by gradient descent | 729 | 1 character | [`models/feedforward/`](models/feedforward/#neural-bigram) |
| MLP | Embeddings of the previous characters, concatenated into one hidden layer (Bengio et al. 2003) | 11,897–21,897 | 3 or 8 characters | [`models/feedforward/`](models/feedforward/#mlp) |
| MLP+BN | The MLP with batch normalisation | 12,097–22,097 | 3 or 8 characters | [`models/feedforward/`](models/feedforward/#batchnorm-mlp) |
| WaveNet-style tree (±BN) | Merges neighbouring characters in pairs, level by level | 21,989 / 22,397 | 8 characters | [`models/hierarchical/`](models/hierarchical/) |
| Vanilla RNN | Elman recurrence, hidden size 128, full backpropagation through time | 23,451 | whole name | [`models/recurrent/`](models/recurrent/) |
| Transformer (2017), Model 01 | Decoder-only; post-LayerNorm, ReLU, sinusoidal positions | 22,680 | whole name | [`models/attention/`](models/attention/) |
| Transformer (GPT-2), Model 02 | Decoder-only; pre-LayerNorm, GELU, learned positions | 23,604 | whole name | [`models/attention/`](models/attention/) |
| Model 03 | Model 02 plus optional RMSNorm, SwiGLU, rotary positions and dropout; identical to Model 02 at its defaults | 23,604–476,280 | whole name | [`models/attention/`](models/attention/) |
| BPE and Unigram LM tokenizers | Subword vocabularies as an alternative to characters | — | — | [`training/recipe_capacity_study/tokenizers.py`](training/recipe_capacity_study/tokenizers.py) |

Each model folder holds the code, the specification it was written from (architecture, mathematics, initialisation, diagnostics, tests) and a README with its results. The studies compare models of about the same size (about 22–24k parameters) so that differences reflect design rather than capacity; only the recipe and capacity study varies size on purpose.

## How the experiments are run

Every study follows the same life cycle: **specification → implementation and tests → pilots on dev data → final runs with ten seeds → freeze → single test evaluation → report.**



- **Specified before implemented.** Each model has a specification (architecture, mathematics, initialisation, diagnostics, tests) written from [a common template](MODEL_SPECIFICATION_TEMPLATE.md) and approved before any code.
- **Predeclared.** Questions, hypotheses, primary comparisons, the smallest effect of interest (0.01 nats) and decision rules are fixed before the runs. Decisions up to the RNN study are logged with their rationale in [`DECISIONS.md`](DECISIONS.md); the Transformer study records its decisions in [its report](results/experiments/transformer_study/REPORT.md#3-configuration), and the recipe and capacity study in its [stage specifications](training/recipe_capacity_study/), approved before each stage ran.
- **Selection never touches test data.** Learning rates, shapes and epoch budgets are chosen by pilots on separate seeds and dev data.
- **Paired designs.** Every arm of a study sees the same batches for the same seed, so comparisons are differences within seed pairs. The one exception is the recipe and capacity study's comparison with the published Transformer, whose runs share seed numbers but not batches; there the pairing is nominal, as its report states.
- **Uncertainty that matches the question.** 95% intervals over seeds for test results; Holm correction within each predeclared family; equivalence by two one-sided tests; standard errors clustered by name for per-character analyses.
- **The test split is evaluated once,** by a script that refuses to run twice; in the WaveNet, RNN, Transformer and recipe and capacity studies only after the checkpoints and code are frozen by hash. The recipe and capacity study also pre-registered its confirmation by hash before any confirmation run.
- **Negative results are reported as declared.** A failed equivalence test, a refuted position hypothesis and a confounded diagnostic stay in the reports as they were found, with any reinterpretation stated separately.

**Training.** The first five studies train with plain SGD, at a learning rate, schedule and epoch budget chosen by pilots; the recipe and capacity study uses AdamW with a cosine schedule and a staged search (successive halving) within a 45 CPU-hour budget. Each study's README and report give its exact protocol.

## The studies

Each study has a README with its stages and commands, and the larger ones a full report.

| Study | Question | Design | Outcome |
|---|---|---|---|
| [Bigram](training/bigram_study/) | Do a counting model and a gradient-trained model learn the same distribution? | Both on the standard split, dev only | They converge to the same distribution; unseen transitions lose probability like 1/t, and early stopping acts like smoothing |
| [MLP](training/mlp_study/) | What settings does the MLP need, and how much does context matter? | Pilots on separate seeds; ten final seeds; paired context 3 against 8 | Test 2.129 and 2.146; five more characters of context lower dev NLL by 0.06–0.07 |
| [WaveNet](training/wavenet_study/) | Does hierarchical merging beat a flat layer at equal size, with and without BatchNorm? | 2×2 design, ten paired seeds, Holm-corrected primary family, test once after a freeze | Tree better in both cases; BatchNorm's effect inside the tree inconclusive ([report](results/experiments/wavenet_study/final/analysis/final/REPORT.md)) |
| [RNN](training/rnn_study/) | How do gradients and context dependence behave across the recurrence, at initialisation and in training? | Jacobian, gradient and context diagnostics at 49 points per run; ten seeds; hash-frozen | Finding 4 ([report](results/experiments/rnn_study/REPORT.md)) |
| [Transformer](training/transformer_study/) | Does attention add value over recurrence and hierarchy at equal size? | Four arms under one protocol, shape and budgets by pilot, equivalence test, name-clustered position analysis | Findings 1, 2 and 5 ([report](results/experiments/transformer_study/REPORT.md)) |
| [Recipe and capacity](training/recipe_capacity_study/) | How low can the loss go within 45 CPU-hours, and how much do recipe, size, architecture and tokenization each contribute? | Staged search on an inner split of the training data; pre-registered confirmation with ten fresh seeds; test once after a freeze; attribution in two orders | Finding 6 ([report](results/experiments/recipe_capacity_study/REPORT.md)) |

| Study | Report |
|---|---|
| WaveNet | [`results/experiments/wavenet_study/final/analysis/final/REPORT.md`](results/experiments/wavenet_study/final/analysis/final/REPORT.md) |
| RNN | [`results/experiments/rnn_study/REPORT.md`](results/experiments/rnn_study/REPORT.md) |
| Transformer | [`results/experiments/transformer_study/REPORT.md`](results/experiments/transformer_study/REPORT.md) |
| Recipe and capacity | [`results/experiments/recipe_capacity_study/REPORT.md`](results/experiments/recipe_capacity_study/REPORT.md) |

The bigram and MLP results are discussed in the model READMEs ([statistical](models/statistical/README.md), [feedforward](models/feedforward/README.md)).

## Results

Test NLL in nats per character, mean ± standard error over ten seeds, each evaluated once after every setting was fixed. The uniform distribution over 27 characters scores ln 27 = 3.296. **Rows are comparable only within their protocol group.**

| Model | Parameters | Context | Test NLL | Study |
|---|---:|---|---:|---|
| ***Counting and gradient descent, dev only*** | | | | |
| Statistical bigram (α = 0.3) | 729 counts | 1 character | dev 2.4570 | [bigram](training/bigram_study/) |
| Neural bigram (best step) | 729 | 1 character | dev 2.4569 | [bigram](training/bigram_study/) |
| ***MLP study protocol*** (pilot-selected settings) | | | | |
| MLP | 11,897 | 3 characters | 2.1291 ± 0.0007 | [MLP](training/mlp_study/) |
| MLP+BN | 12,097 | 3 characters | 2.1455 ± 0.0009 | [MLP](training/mlp_study/) |
| ***Window protocol*** (8-character windows, η = 0.03, 26 epochs) | | | | |
| MLP | 21,897 | 8 characters | 2.0903 ± 0.0014 | [WaveNet](training/wavenet_study/) |
| MLP+BN | 22,097 | 8 characters | 2.0743 ± 0.0011 | [WaveNet](training/wavenet_study/) |
| WaveNet | 21,989 | 8 characters | 2.0685 ± 0.0012 | [WaveNet](training/wavenet_study/) |
| WaveNet+BN | 22,397 | 8 characters | 2.0581 ± 0.0012 | [WaveNet](training/wavenet_study/) |
| ***Name-batch protocol*** (32 whole names per batch, η = 0.1) | | | | |
| RNN | 23,451 | whole name | 2.0628 ± 0.0010 | [RNN](training/rnn_study/) |
| WaveNet+BN | 22,397 | 8 characters | 2.0653 ± 0.0016 | [Transformer](training/transformer_study/) |
| Transformer (2017) | 22,680 | whole name | 2.0644 ± 0.0006 | [Transformer](training/transformer_study/) |
| Transformer (GPT-2) | 23,604 | whole name | **2.0439 ± 0.0014** | [Transformer](training/transformer_study/) |
| ***Recipe and capacity study*** (AdamW and a cosine schedule, settings searched on a held-out part of the training split; compared with Transformer (GPT-2) above as a fixed reference) | | | | |
| Kneser-Ney, order 5 | counts | 4 characters | 2.0216 (no seeds) | [Recipe and capacity](training/recipe_capacity_study/) |
| Transformer (GPT-2), new recipe | 23,604 | whole name | 2.0316 ± 0.0012 | [Recipe and capacity](training/recipe_capacity_study/) |
| 8 × 70 Transformer, RMSNorm + SwiGLU + RoPE, EMA | 476,280 | whole name | **1.9333 ± 0.0008** | [Recipe and capacity](training/recipe_capacity_study/) |
| Ensemble of the ten 8 × 70 models | 10 × 476,280 | whole name | 1.9027 (one ensemble) | [Recipe and capacity](training/recipe_capacity_study/) |

**Model names.** MLP and MLP+BN: a flat one-hidden-layer MLP, without and with batch normalisation. WaveNet and WaveNet+BN: the hierarchical tree of this project (not the audio WaveNet), without and with batch normalisation. RNN: a single-layer Elman RNN with hidden size 128. Transformer (2017) and Transformer (GPT-2): one-layer decoder-only Transformers of width 42 following the 2017 and the GPT-2 designs; neither is the original model. WaveNet+BN appears twice because it was trained separately under each protocol.

Within the MLP study, going from 3 to 8 characters of context lowers dev NLL by 0.058 (MLP) and 0.070 (MLP+BN) on every paired seed: context is a larger lever than any architectural change measured here. [MLP results](models/feedforward/#context-length-and-batchnorm-a-paired-comparison)

## Key findings

1. **The GPT-2-style Transformer wins; the 2017 design does not.** Under one protocol, Transformer (GPT-2) reaches a test NLL of 2.0439 ± 0.0014. That is 0.019 below the RNN (95% CI 0.015 to 0.023) and 0.021 below WaveNet+BN, on all ten seeds. Equivalence with WaveNet+BN was our main expectation, and it was rejected: the interval lies beyond the margin, in the Transformer's favour. The 2017 design, at the same shape and learning rate, is 0.020 worse than the GPT-2 design and statistically tied with the RNN and WaveNet+BN. [Report §5](results/experiments/transformer_study/REPORT.md#5-test-results)

2. **The Transformer's advantage is short-range.** On dev data, its whole lead over WaveNet+BN comes from the first eight characters of a name (−0.026 ± 0.002 nats per target), where WaveNet+BN's 8-character window already sees everything. Late in long names, where the window loses characters, the Transformer is not ahead (+0.051 ± 0.033, inconclusive). This refutes our hypothesis that any advantage would appear where the window ends. [Report §6](results/experiments/transformer_study/REPORT.md#6-where-the-advantage-comes-from-t-rq1b)

3. **A hierarchical tree beats a flat MLP at equal size and context.** With the same 8 characters and about 22k parameters, the tree's test NLL is lower by 0.022 without BatchNorm and 0.016 with it, on 10 of 10 seeds, both beyond the 0.01 margin. In an exploratory breakdown, the advantage concentrates on contexts that are rare or absent in training (−0.036 on unseen contexts against −0.011 on frequent ones). The comparison changes depth, width and weight sharing together, so it measures that bundle, not "hierarchy" alone. [WaveNet report](results/experiments/wavenet_study/final/analysis/final/REPORT.md#primary-endpoint-test-nll-nats-per-character)

4. **The RNN learns an expansive recurrence but uses little distant context.** At initialisation, gradients shrink by 0.355 log-units per step, as mean-field signal-propagation theory predicts. Training raises the largest singular value of the recurrent matrix from 1.00 to 3.58 and tanh saturation from about 2% to 19%, and typical gradients then shrink by only 0.13 per step. Yet keeping only the last 8 characters of a long name raises the NLL of its late characters by just 0.016 ± 0.023 nats. [RNN report §7](results/experiments/rnn_study/REPORT.md#7-quantitative-results)

5. **Two methodological results.** First, the training protocol alone moves the same model, WaveNet+BN, by +0.0071 in test NLL (95% CI 0.0020 to 0.0123), close to the size of the architectural effects. This is why results are compared only within a protocol. Second, the diagnostic that measures context use in the RNN, restarting the name from its start token, is confounded for Transformers, because it also resets absolute positions. Keeping the positions removes most of the measured penalty: with only the last 3 characters, the Transformers lose 0.09–0.23 nats with positions kept against 2.3–2.5 with positions reset. [Report §7](results/experiments/transformer_study/REPORT.md#7-context-use-and-attention-t-rq3-t-rq4)

6. **Within a fixed budget, size and a modern recipe gain far more than architecture, and the recipe matters mostly for the larger model.** A follow-up study searched the training recipe, model size, architecture and tokenization on a held-out part of the training split within 45 CPU-hours, then retrained the result from scratch with ten fresh seeds under a pre-registered test. An 8-layer Transformer of width 70 (476k parameters), with RMSNorm, SwiGLU, rotary positions and an average of its weights (EMA), reaches a test NLL of 1.9333 ± 0.0008: 0.111 below Transformer (GPT-2) (95% CI 0.107 to 0.114, all ten seeds). At the baseline's size, the new recipe alone gains only 0.012, not established beyond the 0.01 margin, but removing it from the final model costs 0.048. Subword tokenizers lost to characters at every vocabulary size tried, and a count-based Kneser-Ney model of order 5 beats the published Transformer by 0.022. [Report §5–6](results/experiments/recipe_capacity_study/REPORT.md#5-test-results)

## Implementation and engineering

- **Hand-written recurrence and attention.** The RNN and the Transformers are written out on PyTorch tensors and autograd: the recurrence, causal multi-head attention, LayerNorm, GELU and positional encodings, and in Model 03 also RMSNorm, SwiGLU and rotary positions. `nn.RNN`, `nn.Transformer`, `nn.MultiheadAttention`, `nn.LayerNorm` and `nn.Linear` are not used in them. The MLPs and the tree are built from standard `nn.Embedding`, `nn.Linear` and BatchNorm layers.
- **Independent verification.** Separately written reference implementations check the tree, the RNN, the three Transformers and the Kneser-Ney model; the Transformers agree with their float64 references to 1e-12. The RNN study also passed 38 of 38 planted defects (mutation testing).
- **Reproducible runs.** Seeded, deterministic training with separate random streams for initialisation and data order; repeated runs of the same seed were checked to be bit-identical by parameter hash. Most study drivers skip completed runs and resume interrupted ones. The WaveNet and RNN study drivers refuse to run if any pinned file has changed.
- **One shared infrastructure** for data and splits, batching, metrics, checkpoints, run records and diagnostics ([`utils/`](utils/)), and **more than 2,000 tests** in [`tests/`](tests/).
- **Laptop scale.** Everything runs on a laptop CPU; no GPU is needed.

**Repository layout**

```
models/      one folder per model family: code, specification and README
training/    one folder per study: drivers, protocols, stage specifications and README
results/     published study results and reports (results/experiments/<study>/)
samples/     names generated by the best model: the script and the full lists
tests/       tests for every model, utility and study driver
utils/       shared infrastructure: data, splits, metrics, checkpoints, diagnostics
configs/     base and per-model configuration
data/        the dataset and its provenance
DECISIONS.md                    the decision log of the first studies, with rationale
MODEL_SPECIFICATION_TEMPLATE.md the template every model specification follows
```

## Reproduce

**Install and test** (Python ≥ 3.10):

```bash
pip install -r requirements-dev.txt     # PyTorch ≥ 2.0, NumPy, PyYAML, SciPy, pytest
python3 -m pytest -q                    # the full test suite
```

**Generate names** from the best model (needs its published checkpoint):

```bash
python3 -m samples.generate_samples     # writes samples/out/
```

**Check or rerun a study.** Each study README has the exact commands, in order. The published results can be checked without retraining; the reports state which checks need files too large for GitHub.

| Study | Rerun | Check the published results | Compute |
|---|---|---|---|
| [Bigram](training/bigram_study/) | `python3 training/bigram_study/run_bigram_study.py` | Deterministic; a rerun gives the same numbers | about 25 minutes |
| [MLP](training/mlp_study/) | `python3 training/mlp_study/run_mlp_study.py <stage>`, seven stages | Bit-identical rerun on the same machine and library versions | about 1 hour |
| [WaveNet](training/wavenet_study/) | The pipeline in its README | `verify_final_runs.py`, `evaluate_final_test.py verify` | — |
| [RNN](training/rnn_study/) | Closed by design (see its README) | Load any published checkpoint and evaluate it | — |
| [Transformer](training/transformer_study/) | `transformer_runs.py` stages into a new `--root` | `test_evaluation.py analyze` recomputes the statistics | — |
| [Recipe and capacity](training/recipe_capacity_study/) | `python3 -m training.recipe_capacity_study.sweep run <config>` per stage | `stage6 summary`, `stage7 summary` | 32.5 CPU-hours |

A study's own tests run alone with, for example, `python3 -m pytest -q tests/training/transformer_study`.

## Limitations

- **Small scale.** One dataset of 32,033 names of at most 15 characters, models of about 23k parameters (up to 476k in the recipe and capacity study), ten seeds. Nothing here concerns long contexts, large models or other kinds of text.
- **Comparisons of bundles.** Tree against flat, and the 2017 against the GPT-2 design, change several choices at once; the results belong to those bundles, not to single components.
- **Protocol-bound results.** Every comparison holds within its training protocol, and the protocol itself moves results by about 0.007.
- **One optimiser per study.** The final models of the first five studies are trained with plain SGD; the recipe and capacity study uses AdamW. Architectural comparisons under other optimisers were not tested.
- **Workspace and machine.** All published numbers come from runs on one laptop; on another machine or PyTorch version the last digits may differ at the level of float32 rounding.

Each study's report lists its own limitations in full.

## Foundation and what this repository adds

The project began with four of Andrej Karpathy's makemore lectures ([Neural Networks: Zero to Hero](https://karpathy.ai/zero-to-hero.html), parts 1, 2, 3 and 5). They supplied the concepts and architectures of the first stages. All code here was written independently, from the lectures and the original papers; the course's code repository was not used. The dataset, [`data/names.txt`](data/), is the one distributed with the course.

| Component | From the lectures | What this repository adds |
|---|---|---|
| Bigram, counting and neural ([statistical](models/statistical/), [neural](models/feedforward/#neural-bigram)) | Both models, NLL evaluation, sampling | Specifications and tests; analysis of why gradient descent converges to the counting solution, with the 1/t decay of probability on unseen transitions measured ([bigram study](training/bigram_study/)) |
| [MLP](models/feedforward/#mlp) | The architecture (Bengio et al. 2003), learning-rate search, train/dev/test splits | Pilot-selected learning rate, schedule and epoch budget on separate seeds; a paired comparison of context 3 against context 8 ([MLP study](training/mlp_study/)) |
| [BatchNorm](models/feedforward/#batchnorm-mlp) and training diagnostics | Batch normalisation, activation and gradient statistics | Evaluation statistics recomputed exactly over the training set instead of a running average; shared diagnostics in [`utils/diagnostics/`](utils/diagnostics/) |
| [WaveNet-style tree](models/hierarchical/) | The hierarchical architecture | A predeclared 2×2 experiment, tree against flat and with or without BatchNorm, at equal size and context ([WaveNet study](training/wavenet_study/)) |
| [Vanilla RNN](models/recurrent/) | Not covered | Hand-written recurrence with full backpropagation through time; a study of gradient propagation and context use ([RNN study](training/rnn_study/)) |
| [Transformers](models/attention/), 2017 and GPT-2 designs | Not covered | Both designs from their papers, verified against an independent float64 implementation; a controlled comparison with the RNN and the tree ([Transformer study](training/transformer_study/)) |
| Methodology and infrastructure | Not covered | Specifications before code, predeclared studies, a published [decision log](DECISIONS.md), one-time test evaluation, more than 2,000 tests |

## References and acknowledgements

**Course.** A. Karpathy, *Neural Networks: Zero to Hero*, makemore lectures parts 1–3 and 5 ([course page](https://karpathy.ai/zero-to-hero.html)): the concepts and architectures of the bigram, MLP, BatchNorm and WaveNet stages, and the dataset.

**Models and architectures**
- Bengio, Ducharme, Vincent & Jauvin (2003), [A Neural Probabilistic Language Model](https://www.jmlr.org/papers/v3/bengio03a.html): the MLP, embeddings of the previous characters concatenated into a hidden layer.
- Ioffe & Szegedy (2015), [Batch Normalization](https://arxiv.org/abs/1502.03167): the normalisation in MLP+BN and WaveNet+BN.
- van den Oord et al. (2016), [WaveNet](https://arxiv.org/abs/1609.03499): the idea of merging the context hierarchically, in pairs.
- Elman (1990), [Finding Structure in Time](https://doi.org/10.1207/s15516709cog1402_1): the recurrent architecture of the RNN.
- Vaswani et al. (2017), [Attention Is All You Need](https://arxiv.org/abs/1706.03762): Transformer (2017), with sinusoidal positions, √d embedding scaling, post-LayerNorm, ReLU and tied embeddings.
- Radford et al. (2018), [Improving Language Understanding by Generative Pre-Training](https://cdn.openai.com/research-covers/language-unsupervised/language_understanding_paper.pdf), and Radford et al. (2019), [Language Models are Unsupervised Multitask Learners](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf): Transformer (GPT-2), with learned positions, pre-LayerNorm with a final LayerNorm and the scaled residual initialisation.
- Ba, Kiros & Hinton (2016), [Layer Normalization](https://arxiv.org/abs/1607.06450): the normalisation in Transformers (2017) and (GPT-2), and Model 03's default.
- Hendrycks & Gimpel (2016), [Gaussian Error Linear Units](https://arxiv.org/abs/1606.08415): the GELU, in its tanh approximation, in Transformer (GPT-2).
- Press & Wolf (2017), [Using the Output Embedding to Improve Language Models](https://arxiv.org/abs/1608.05859): the output layer tied to the token embedding.
- Xiong et al. (2020), [On Layer Normalization in the Transformer Architecture](https://arxiv.org/abs/2002.04745): why post-LayerNorm tolerates large learning rates worse, used to read the 2017 design's divergence at η = 1.0.

**Recipe and capacity study**
- Kneser & Ney (1995), [Improved Backing-off for M-gram Language Modeling](https://doi.org/10.1109/ICASSP.1995.479394), and Chen & Goodman (1999), [An Empirical Study of Smoothing Techniques for Language Modeling](https://doi.org/10.1006/csla.1999.0128): interpolated modified Kneser-Ney and its discounts.
- Heafield (2011), [KenLM: Faster and Smaller Language Model Queries](https://aclanthology.org/W11-2123/): the fallback discounts for dense orders.
- Loshchilov & Hutter (2019), [Decoupled Weight Decay Regularization](https://arxiv.org/abs/1711.05101): AdamW; Loshchilov & Hutter (2017), [SGDR](https://arxiv.org/abs/1608.03983): the cosine schedule.
- Srivastava et al. (2014), [Dropout](https://jmlr.org/papers/v15/srivastava14a.html): dropout in Model 03.
- Zhang & Sennrich (2019), [Root Mean Square Layer Normalization](https://arxiv.org/abs/1910.07467); Shazeer (2020), [GLU Variants Improve Transformer](https://arxiv.org/abs/2002.05202); Su et al. (2021), [RoFormer](https://arxiv.org/abs/2104.09864): RMSNorm, SwiGLU and rotary positions in Model 03.
- Polyak & Juditsky (1992), [Acceleration of Stochastic Approximation by Averaging](https://doi.org/10.1137/0330046): averaging the weights, the idea behind the exponential moving average used for evaluation.
- Sennrich, Haddow & Birch (2016), [Neural Machine Translation of Rare Words with Subword Units](https://arxiv.org/abs/1508.07909), and Kudo (2018), [Subword Regularization](https://arxiv.org/abs/1804.10959): the BPE and Unigram LM tokenizers.
- Li et al. (2020), [A System for Massively Parallel Hyperparameter Tuning](https://arxiv.org/abs/1810.05934): successive halving with full-length schedules (ASHA).
- Efron (1979), [Bootstrap Methods: Another Look at the Jackknife](https://doi.org/10.1214/aos/1176344552): the bootstrap over test names for the secondary comparisons.

**Initialisation and training dynamics**
- LeCun, Bottou, Orr & Müller (1998), *Efficient BackProp*: LeCun-normal initialisation in the WaveNet tree.
- Glorot & Bengio (2010), [Understanding the Difficulty of Training Deep Feedforward Neural Networks](https://proceedings.mlr.press/v9/glorot10a.html): Glorot-uniform initialisation in Transformer (2017).
- Saxe, McClelland & Ganguli (2014), [Exact Solutions to the Nonlinear Dynamics of Learning in Deep Linear Neural Networks](https://arxiv.org/abs/1312.6120): orthogonal initialisation of the recurrent matrix.
- Mezzadri (2007), [How to Generate Random Matrices from the Classical Compact Groups](https://arxiv.org/abs/math-ph/0609050): sampling the Haar-random orthogonal matrix.
- Werbos (1990), [Backpropagation Through Time](https://doi.org/10.1109/5.58337): full backpropagation through time, without truncation.
- Bengio, Simard & Frasconi (1994), [Learning Long-Term Dependencies with Gradient Descent is Difficult](https://doi.org/10.1109/72.279181), and Pascanu, Mikolov & Bengio (2013), [On the Difficulty of Training Recurrent Neural Networks](https://arxiv.org/abs/1211.5063): the vanishing-gradient problem and Jacobian products, which motivate the RNN study's diagnostics.
- Poole et al. (2016), [Exponential Expressivity in Deep Neural Networks through Transient Chaos](https://arxiv.org/abs/1606.05340), and Schoenholz et al. (2017), [Deep Information Propagation](https://arxiv.org/abs/1611.01232): the mean-field recursions for pre-activation variance and the per-step gradient factor, used for the RNN's predicted attenuation at initialisation.
- Chen, Pennington & Schoenholz (2018), [Dynamical Isometry and a Mean Field Theory of RNNs: Gating Enables Signal Propagation in Recurrent Neural Networks](https://arxiv.org/abs/1806.05394): mean-field theory applied to recurrent networks.

**Statistics**
- Holm (1979), [A Simple Sequentially Rejective Multiple Test Procedure](https://www.jstor.org/stable/4615733): the multiplicity correction within each predeclared family.
- Schuirmann (1987), [A Comparison of the Two One-Sided Tests Procedure and the Power Approach for Assessing the Equivalence of Average Bioavailability](https://doi.org/10.1007/BF01068419), and Lakens (2017), [Equivalence Tests: A Practical Primer for t Tests, Correlations, and Meta-Analyses](https://doi.org/10.1177/1948550617697177): the equivalence test and the smallest effect of interest.
- Cameron & Miller (2015), [A Practitioner's Guide to Cluster-Robust Inference](https://doi.org/10.3368/jhr.50.2.317): standard errors clustered by name.
- Fisher (1935), *The Design of Experiments*: the exact sign-flip (randomisation) test used as a check in the WaveNet study.

## Licence

[MIT](LICENSE) © 2026 Nur Taabaldiev
