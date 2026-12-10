"""Tests for Stage 6 (``STAGE6_SPEC.md``): statistics, per-name evaluation, the pre-registration,
the freeze, the one-time test pass and its B gate."""
from __future__ import annotations

import json
import math
import random
import shutil
from pathlib import Path

import pytest
import torch

from models.attention.transformer_v2 import TransformerV2Config, TransformerV2LanguageModel
from training.recipe_capacity_study import stage6 as s6
from training.recipe_capacity_study import sweep as sw
from training.recipe_capacity_study.evaluation import evaluate, evaluate_ensemble, per_name_nll
from training.recipe_capacity_study.splits import MAX_LEN, load_study_data, standard_split
from utils.data import make_next_token_sequences
from utils.reproducibility import make_generator
from utils.vocabulary import Vocabulary

REPO = Path(__file__).resolve().parents[3]


def small(vocab, seed):
    return TransformerV2LanguageModel(vocab, TransformerV2Config(d_model=12, num_layers=1, num_heads=3),
                                      generator=make_generator(seed)).eval()


# =================================================================== statistics
def test_one_sided_p_agrees_with_the_interval() -> None:
    rng = random.Random(0)
    for _ in range(200):
        mu = rng.uniform(-0.03, 0.0)
        d = [rng.gauss(mu, 0.004) for _ in range(10)]
        r = s6.paired(d, [0.0] * 10)
        mean, se = sum(d) / 10, (sum((x - sum(d) / 10) ** 2 for x in d) / 9) ** 0.5 / 10 ** 0.5
        assert r["mean"] == pytest.approx(mean) and r["se"] == pytest.approx(se)
        assert (r["p_below_minus_sesoi"] < 0.025) == (r["ci95"][1] < -0.01)      # α = 0.025 one-sided ⇔ 95% CI


def test_holm_by_hand() -> None:
    h = s6.holm({"C1": 0.01, "C2": 0.02})
    assert h["C1"] == {"p": 0.01, "p_holm": 0.02, "reject": True} and h["C2"]["reject"] and h["C2"]["p_holm"] == 0.02
    h = s6.holm({"C1": 0.02, "C2": 0.015})                  # 0.015 > 0.025 / 2: stop; nothing rejected
    assert not h["C1"]["reject"] and not h["C2"]["reject"]
    assert h["C2"]["p_holm"] == pytest.approx(0.03) and h["C1"]["p_holm"] == pytest.approx(0.03)
    h = s6.holm({"C1": 0.013, "C2": 0.001})
    assert h["C2"]["reject"] and h["C1"]["reject"] and h["C2"]["p_holm"] == pytest.approx(0.002)


def test_bootstrap() -> None:
    rng = random.Random(1)
    a = [rng.uniform(5, 15) for _ in range(300)]
    b = [x + rng.gauss(-0.1, 0.5) for x in a]
    chars = [rng.randint(4, 10) for _ in range(300)]
    r1, r2 = s6.bootstrap(a, b, chars, n=2000), s6.bootstrap(a, b, chars, n=2000)
    assert r1 == r2                                                   # reproducible with its seed
    assert r1["mean"] == pytest.approx((sum(a) - sum(b)) / sum(chars))
    assert r1["ci95"][0] < r1["mean"] < r1["ci95"][1]
    same = s6.bootstrap(a, a, chars, n=500)
    assert same["mean"] == 0.0 and same["ci95"] == [0.0, 0.0]


# =================================================================== per-name evaluation
def test_ensemble_and_kneser_ney_per_name() -> None:
    data = load_study_data("confirmation")
    seqs = make_next_token_sequences(list(data.selection_names[:300]), data.vocab, max_len=MAX_LEN)
    models = [small(data.vocab, s) for s in range(3)]
    e = s6.ensemble_per_name(models, seqs)
    assert float(e.sum()) == pytest.approx(evaluate_ensemble(models, seqs)["sum"], rel=1e-12)
    one = s6.ensemble_per_name(models[:1], seqs)
    assert torch.allclose(one, per_name_nll(models[0], seqs), rtol=0, atol=1e-12)
    assert torch.allclose(s6.ensemble_per_name([models[0], models[0]], seqs), one, atol=1e-9)
    # by hand for the first name: −log of the mean probability, target by target
    x, y = seqs.inputs[:1], seqs.targets[:1]
    L = int(seqs.lengths[0])
    with torch.no_grad():
        probs = torch.stack([torch.softmax(m(x)[0, :L].double(), -1)[torch.arange(L), y[0, :L]] for m in models])
    assert float(e[0]) == pytest.approx(float(-probs.mean(0).log().sum()), rel=1e-6)
    names = list(data.selection_names[:300])
    kn = s6.fit_kn(data.train_names, data.vocab)
    assert float(s6.kn_per_name(kn, names).sum()) == pytest.approx(kn.evaluate(names)["sum"], rel=1e-12)
    assert s6.kn_counts_sha256(kn) == s6.kn_counts_sha256(s6.fit_kn(data.train_names, data.vocab))


def test_no_training_view_contains_test_names() -> None:
    test = set(standard_split().test)
    for view in sw.VIEWS:
        d = load_study_data(view)
        assert not test & set(d.train_names) and not test & set(d.selection_names)


def test_stage6_file() -> None:
    stage = sw.load_stage(sw.STUDY_DIR / "configs" / "stage6.yaml")
    assert stage.view == "confirmation" and stage.seeds == tuple(range(10)) and stage.budget == "stage6"
    f2, f1 = stage.arms
    s4 = {a.key for a in sw.load_stage(sw.STUDY_DIR / "configs" / "stage4.yaml").arms}
    assert f2.key in s4 and f2.key == "19b98b775a7e"                  # exactly Stage 4's bundle, with EMA
    d = f1.as_dict()
    del d["recipe"]["ema_decay"]
    s2 = {a.key: a.as_dict() for a in sw.load_stage(sw.STUDY_DIR / "configs" / "stage2_check.yaml").arms}
    assert s2["84f0a07420fa"] == d                                    # Stage 2's winner, EMA only added


# =================================================================== the procedure, end to end
SPEC_TEXT = "# Stage 6\n\nStatus: approved.\n\nbody\n"


@pytest.fixture
def setup(tmp_path, monkeypatch):
    """Tiny F arms on the confirmation view (3 seeds, 1 epoch), a copy of B's checkpoints for
    seeds 0–2, a temporary results root and specification."""
    monkeypatch.setattr(s6, "SEEDS", (0, 1, 2))
    monkeypatch.setattr(s6, "F1_SHAPE", (1, 12))
    monkeypatch.setattr(s6, "F2_SHAPE", (2, 12))
    published = tmp_path / "published"
    for s in s6.SEEDS:
        dst = published / "final" / "gpt2_style" / f"seed_{s}"
        dst.mkdir(parents=True)
        shutil.copy(s6.PUBLISHED / "final" / "gpt2_style" / f"seed_{s}" / "model_best.pt", dst)
    (published / "test_evaluation").mkdir()
    shutil.copy(s6.PUBLISHED / "test_evaluation" / "result.json", published / "test_evaluation")
    spec = tmp_path / "STAGE6_SPEC.md"
    spec.write_text(SPEC_TEXT)
    root = tmp_path / "results"
    return root, spec, published


def _train(root, spec):
    yaml = """stage: stage6
budget: stage6
view: confirmation
seeds: [0, 1, 2]
base:
  model: {dropout: 0.0, num_heads: 3, d_model: 12}
  recipe: {optimizer: adamw, lr: 0.003, schedule: warmup_cosine, clip_norm: 1.0, batch_size: 512, epochs: 1, ema_decay: 0.9}
arms:
  - model: {num_layers: 2}
  - model: {num_layers: 1}
"""
    path = root.parent / "stage6.yaml"
    path.write_text(yaml)
    stage = sw.load_stage(path)
    with pytest.raises(SystemExit, match="not pre-registered"):
        sw.run_stage(stage, workers=0, root=root)
    s6.preregister(root, spec)
    import training.recipe_capacity_study.stage6 as mod
    original = mod.check_preregistration
    mod.check_preregistration = lambda r=root, sp=spec: original(r, sp)   # the sweep checks the default spec path
    try:
        sw.run_stage(stage, workers=0, root=root)
    finally:
        mod.check_preregistration = original


def test_procedure_end_to_end(setup, monkeypatch) -> None:
    root, spec, published = setup
    unapproved = spec.parent / "draft.md"
    unapproved.write_text("Status: draft.\n")
    with pytest.raises(SystemExit, match="not marked approved"):
        s6.preregister(root, unapproved)
    _train(root, spec)
    with pytest.raises(SystemExit, match="already pre-registered"):
        s6.preregister(root, spec)
    with pytest.raises(SystemExit, match="no freeze"):
        s6.test(root, spec, published)
    s6.kneser_ney(root, spec)
    dev = s6.dev(root, spec, published)
    assert set(dev) == {"B", "F1", "F1_ema", "F2", "E", "KN"} and dev["B"] == pytest.approx(2.03, abs=0.01)
    s6.freeze(root, spec, published)
    with pytest.raises(SystemExit, match="already frozen"):
        s6.freeze(root, spec, published)
    # this container reproduces B's published values only to ~1e-8 (as the Stage 1b gate); the Mac to 1e-10
    monkeypatch.setattr(s6, "GATE", 1e-7)
    out = s6.test(root, spec, published)
    assert out["per_seed_means"]["B"] == pytest.approx(2.0426, abs=0.003)      # seeds 0–2 of 2.0454, 2.0421, 2.0404
    with pytest.raises(SystemExit, match="already been evaluated"):
        s6.test(root, spec, published)
    summ = s6.summary(root, spec)
    assert set(summ["primary"]) == {"C1 (F2 − B)", "C2 (F1 − B)"} and summ["primary"]["C1 (F2 − B)"]["n"] == 3
    assert summ["primary"]["C1 (F2 − B)"]["mean"] > 0                 # one epoch of a tiny model loses to B
    assert summ["predictions"]["C1 (F2 − B)"]["held"] is False and len(summ["predictions"]) == 5
    spec.write_text(SPEC_TEXT + "edited\n")
    with pytest.raises(SystemExit, match="changed since its pre-registration"):
        s6.summary(root, spec)


def test_test_refuses_a_changed_checkpoint_and_a_failed_gate(setup, monkeypatch) -> None:
    root, spec, published = setup
    _train(root, spec)
    s6.kneser_ney(root, spec)
    s6.dev(root, spec, published)
    s6.freeze(root, spec, published)
    ckpt = published / "final" / "gpt2_style" / "seed_1" / "model_best.pt"
    saved = ckpt.read_bytes()
    ckpt.write_bytes(saved + b"\0")
    with pytest.raises(SystemExit, match="changed since the freeze"):
        s6.test(root, spec, published)
    ckpt.write_bytes(saved)
    monkeypatch.setattr(s6, "GATE", -1.0)                             # every seed now "differs"
    with pytest.raises(SystemExit, match="B gate"):
        s6.test(root, spec, published)
    assert not (root / s6.OUT / "test_result.json").exists()          # nothing written before the gate passes
