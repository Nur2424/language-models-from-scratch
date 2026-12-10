# Recipe and capacity study: Stage 5 specification (tokenization)

Status: approved.

**Question (RQ5):** does predicting subword tokens instead of characters lower the NLL per character on names?

Everything runs on the search view; tokenizers are learned from train-inner names only. The share is 3.0 CPU-hours.

## 1. Tokenizers

Both are written from scratch in plain Python, with no tokenization library.

**Shared alphabet.** Id 0 is the name boundary ("." as BOS and EOS, as in the character vocabulary), ids 1–26 are the letters, merged tokens come from id 27 on, and PAD = V. A vocabulary of total size V therefore has V − 27 learned tokens. Every letter stays a token, so every name can be encoded.

**BPE** (Sennrich et al., 2016), total vocabularies V ∈ {64, 128, 256}:
- Each name is a sequence of letters; merges never cross a name boundary.
- Each step merges the most frequent adjacent pair over the train-inner names, counted with repetition; ties go to the lexicographically smallest pair.
- Training stops at V − 27 merges, or earlier if no pair occurs twice. A short vocabulary is reported, not padded.
- **Encoding** applies the merges in learned order: the canonical segmentation.

**Unigram LM** (Kudo, 2018), total vocabularies V ∈ {128, 256}:
- **Seed vocabulary:** the letters plus every substring of length 2–6 that occurs at least twice in train-inner, keeping the 2,000 most frequent.
- **EM:** five rounds of expectation-maximisation over each name's segmentations; forward-backward computes the expected counts.
- **Pruning:** after each EM phase, the 20% of non-letter tokens whose removal costs the least likelihood are dropped, until V − 27 tokens remain. Then two final EM rounds run.
- **Encoding:** the Viterbi (most probable) segmentation is canonical.

## 2. The metric

For a name x with letters x₁ … x_L, the NLL per character over a set of names is:

NLL = Σ_names −log P(x) / Σ_names (L + 1)

The +1 is the end of the name, so this is exactly the unit of every character-level result.

- **Primary, the canonical segmentation:** P(x) is the product of the model's probabilities of the canonical tokens and the final EOS. This is a lower bound on the model's true probability of the name, because other segmentations of the same name also receive probability; it slightly penalises subwords.
- **Secondary, all segmentations:** P(x) is the sum over every segmentation of x into vocabulary tokens. An autoregressive model's history differs between segmentations, so this sum cannot be computed by dynamic programming. The segmentations are enumerated, and each one is scored as a full sequence. The number of segmentations per name is recorded. If any name has more than 50,000, the secondary metric is reported as not computed for that vocabulary.
- **Equivalence for characters:** for the character model both forms equal the existing per-character NLL, with one segmentation per name. A test checks this.

Also reported per vocabulary:
- tokens per name and the compression against characters;
- the share of inner-val tokens seen fewer than 10 times in train-inner;
- NLL per character by name length.

## 3. Arms

**Step A, screening at 2 × 70** (5 heads, 122k parameters for characters; the embedding grows with V):
- **Recipe:** Stage 3's 2 × 70 winner, AdamW 2e-3, warm-up and cosine over 60 epochs, batch 64, dropout 0.1, weight decay 0, clipping at 1.0, plus EMA at 0.999 as adopted in Stage 4.
- **Arms:** characters (the reference, trained again with EMA), BPE 64, 128 and 256, Unigram 128 and 256. That is 6 arms × 2 seeds.
- **Fixed:** the number of names per batch and per epoch is the same for every arm. Shorter token sequences therefore mean fewer predictions per step, not more data.
- **Scores:** per-character NLL on inner-val, from the best EMA epoch (the primary metric), as means of 2 seeds. Epochs are selected by token-level NLL, which ranks epochs exactly as per-character NLL does, because the number of characters is fixed.

**Step B, the final configuration**, only if a tokenizer beats characters in Step A by more than max(0.003, 2 SE), paired by seed:
- the best tokenizer with Stage 4's configuration (8 × 70, the bundle, EMA), 2 seeds;
- compared with the bundle's character score of 1.9261.

If no tokenizer qualifies, Step B is not run, and Stage 6 uses characters.

**Decision.** A tokenizer becomes a Stage 6 finalist only if Step B also shows a gain beyond max(0.003, 2 SE) over characters, on the primary metric.

**Prediction (from the plan):** characters win by at least 0.01 at V = 256, and the gap narrows at V = 64.

## 4. Code changes

- `training/recipe_capacity_study/tokenizers.py`: BPE and Unigram LM. Training, encoding, decoding, a serialisable vocabulary and enumeration of all segmentations.
- `splits.py`: token views. These are `StudyData` whose sequences hold token ids, built from the same names, with the character count recorded for the per-character metric.
- **`models/attention/transformer_v2.py`: accept a token vocabulary.** The type check `isinstance(vocab, Vocabulary)` is replaced by a check that the object provides what the model uses: `num_classes`, `pad_id`, `bos_id`, `eos_id`, `decode` and `to_dict`. This is an amendment to the Model 03 specification (§5); with a character vocabulary nothing changes, and every existing test must pass unchanged.
- **`recipe.py`:** the loss constant C is computed from the training data's own target count, B · targets / names, instead of from the names' letter count. For characters the two are the same integer arithmetic, so earlier runs are unaffected; a test checks this.
- **`evaluation.py`:** the per-character metric, canonical and over all segmentations.
- **`stage5.py`:** builds the tokenizers, records their statistics, and applies the decision of §3.

**Tests:**
- BPE merges on a hand example;
- encoding is lossless and decoding gives the name back;
- the Unigram LM's EM increases the likelihood at every round;
- Viterbi agrees with brute force on short names;
- enumeration agrees with a brute-force count;
- the per-character metric equals the existing NLL for characters;
- the sum over segmentations is never below the canonical probability;
- the token views keep the names and their order;
- Model 03 with a token vocabulary passes its causality and shape tests.

## 5. Cost

| Part | CPU-hours (about) |
|---|---:|
| Tokenizer training and statistics | < 0.05 |
| Step A: 6 arms × 2 seeds at 2 × 70 (token arms are shorter, so cheaper) | 1.5 |
| Secondary metric (enumeration on inner-val) | 0.1 |
| Step B, if run: 2 runs at 8 × 70 | 1.2 |
| **Total** | **≈ 2.9 of 3.0** |
