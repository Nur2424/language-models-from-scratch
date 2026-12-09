"""Tests for ``training/recipe_capacity_study/evaluation.py`` (Stage 0 specification §5 and §7)."""
from __future__ import annotations

import json
import random

import pytest
import torch
import torch.nn.functional as F

from models.attention.transformer_v2 import TransformerV2Config, TransformerV2LanguageModel
from training.recipe_capacity_study.evaluation import evaluate, evaluate_ensemble
from utils.data import make_next_token_sequences
from utils.paths import REPO_ROOT
from utils.reproducibility import make_generator
from utils.vocabulary import Vocabulary

PUBLISHED = REPO_ROOT / "results" / "experiments" / "transformer_study" / "final" / "gpt2_style"


@pytest.fixture(scope="module")
def setup():
    vocab = Vocabulary.from_names(["abcdefghijklmnopqrstuvwxyz"])
    rng = random.Random(0)
    names = ["".join(rng.choice("abcdefghijklmnopqrstuvwxyz") for _ in range(rng.randint(2, 15))) for _ in range(50)]
    seqs = make_next_token_sequences(names, vocab, max_len=16)
    models = [TransformerV2LanguageModel(vocab, TransformerV2Config(d_model=12, num_layers=1, num_heads=3, dropout=0.2),
                                         generator=make_generator(s)) for s in range(3)]
    with torch.no_grad():
        for i, m in enumerate(models):               # make the members genuinely different
            m.token_embedding.mul_(20 + 10 * i)
    return vocab, seqs, models


def test_evaluate_matches_a_direct_computation(setup) -> None:
    _, seqs, models = setup
    m = models[0].train()
    out = evaluate(m, seqs, batch_size=7)
    assert m.training                                                     # mode restored
    with torch.no_grad():
        m.eval()
        logits = m(seqs.inputs)
        direct = F.cross_entropy(logits[seqs.mask], seqs.targets[seqs.mask], reduction="sum").item()
    assert out["count"] == seqs.num_targets
    assert out["sum"] == pytest.approx(direct, rel=1e-6)
    pos = out["by_position"]
    assert sum(pos["count"]) == out["count"] and sum(pos["sum"]) == pytest.approx(out["sum"], rel=1e-12)
    assert pos["count"][0] == 50                                         # every name has a target at position 0
    # a different batch size changes float32 matrix-product rounding, not the result: agreement to
    # float32 precision only. Exact reproduction therefore always uses EVAL_BATCH_SIZE (1024).
    assert evaluate(m, seqs, batch_size=1024)["nll"] == pytest.approx(out["nll"], rel=1e-6)


def test_dropout_is_off_during_evaluation(setup) -> None:
    _, seqs, models = setup
    m = models[1].train()
    m.set_dropout_generator(make_generator(0))
    assert evaluate(m, seqs) == evaluate(m, seqs)


def test_ensemble(setup) -> None:
    _, seqs, models = setup
    single = [evaluate(m, seqs) for m in models]
    assert evaluate_ensemble(models[:1], seqs) == single[0]               # an ensemble of one is that model
    ens = evaluate_ensemble(models, seqs)
    assert ens["count"] == seqs.num_targets
    assert ens["nll"] <= sum(s["nll"] for s in single) / 3                # Jensen: −log of a mean ≤ mean of −logs
    for t in range(16):                                                   # also position by position
        if ens["by_position"]["count"][t]:
            mean_t = sum(s["by_position"]["sum"][t] for s in single) / 3
            assert ens["by_position"]["sum"][t] <= mean_t + 1e-9
    with torch.no_grad():                                                 # direct check on the probabilities
        for m in models:
            m.eval()
        probs = torch.stack([torch.softmax(m(seqs.inputs).double(), -1) for m in models]).mean(0)
        direct = -torch.log(probs[seqs.mask].gather(-1, seqs.targets[seqs.mask].unsqueeze(-1))).sum().item()
    assert ens["sum"] == pytest.approx(direct, rel=1e-6)
    with pytest.raises(ValueError):
        evaluate_ensemble([], seqs)


@pytest.mark.skipif(not (PUBLISHED / "seed_0" / "model_best.pt").is_file(), reason="published runs not present")
def test_stage_1b_gate_published_dev_values_are_reproduced() -> None:
    """The ten published Transformer (GPT-2) best checkpoints give their published dev NLL (spec §5)."""
    from models.attention.transformer import TransformerLanguageModel
    from training.recipe_capacity_study.splits import load_study_data

    data = load_study_data("confirmation")
    for seed in range(10):
        run = PUBLISHED / f"seed_{seed}"
        model = TransformerLanguageModel.from_checkpoint(run / "model_best.pt", expected_vocab=data.vocab,
                                                         expected_variant="gpt2_style")
        published = json.loads((run / "metadata.json").read_text())["best_dev_nll"]
        assert evaluate(model, data.selection)["nll"] == pytest.approx(published, rel=0, abs=1e-10), seed
