"""Tests for Stage 5 (``STAGE5_SPEC.md``): token views, the per-character metric, Model 03 with a
token vocabulary, the loss constant, the sweep's tokenizer field and the Step A decision."""
from __future__ import annotations

import json
import math
import random

import pytest
import torch
import torch.nn.functional as F

from models.attention.transformer_v2 import TransformerV2Config, TransformerV2LanguageModel
from training.recipe_capacity_study import stage5 as s5
from training.recipe_capacity_study import sweep as sw
from training.recipe_capacity_study import tokenizers as tk
from training.recipe_capacity_study.evaluation import evaluate, per_char_all_segmentations, per_char_canonical
from training.recipe_capacity_study.recipe import Recipe, loss_constant, train_run
from training.recipe_capacity_study.splits import MAX_LEN, StudyData, make_token_sequences
from utils.data import make_next_token_sequences
from utils.reproducibility import make_generator
from utils.vocabulary import Vocabulary


def names(n: int, seed: int) -> tuple[str, ...]:
    rng = random.Random(seed)
    return tuple("".join(rng.choice("abcde") for _ in range(rng.randint(2, 9))) for _ in range(n))


@pytest.fixture(scope="module")
def bpe() -> tk.TokenVocabulary:
    return tk.train_bpe(names(400, 0), 45)


def model_for(vocab, seed=0, **kw):
    return TransformerV2LanguageModel(vocab, TransformerV2Config(d_model=12, num_layers=1, num_heads=3, **kw),
                                      generator=make_generator(seed))


def token_data(vocab, train, sel, name="bpe_45") -> StudyData:
    return StudyData(view="search", selection_name="inner_val", vocab=vocab, train_names=train, selection_names=sel,
                     train=make_token_sequences(train, vocab), selection=make_token_sequences(sel, vocab),
                     tokenizer=name)


def test_token_sequences(bpe) -> None:
    ns = names(20, 1)
    seqs = make_token_sequences(ns, bpe)
    for k, n in enumerate(ns):
        ids = bpe.encode(n)
        L = len(ids) + 1
        assert seqs.inputs[k, :L].tolist() == [0, *ids] and seqs.targets[k, :L].tolist() == [*ids, 0]
        assert bool(seqs.mask[k, :L].all()) and not bool(seqs.mask[k, L:].any())
        assert (seqs.inputs[k, L:] == bpe.pad_id).all()
    assert seqs.num_targets == sum(len(bpe.encode(n)) + 1 for n in ns)


def test_model_03_accepts_a_token_vocabulary(bpe) -> None:
    m = model_for(bpe)
    x = make_token_sequences(names(6, 2), bpe).inputs
    out = m(x)
    assert out.shape == (6, x.shape[1], bpe.num_classes)
    y = x.clone()
    y[:, 3:] = torch.where(y[:, 3:] == bpe.pad_id, y[:, 3:], torch.ones_like(y[:, 3:]))
    assert torch.allclose(m(y)[:, :3], out[:, :3], atol=1e-6)                   # causal with tokens too
    with pytest.raises(TypeError):
        TransformerV2LanguageModel(object(), TransformerV2Config(), generator=make_generator(0))


def test_per_char_metric_equals_the_ordinary_nll_for_characters() -> None:
    vocab = Vocabulary.from_names(["abcdefghijklmnopqrstuvwxyz"])
    chars = tk.char_vocabulary()
    ns = names(40, 3)
    m = model_for(vocab)
    seqs = make_next_token_sequences(list(ns), vocab, max_len=MAX_LEN)
    ordinary = evaluate(m, seqs)["nll"]
    assert per_char_canonical(m, seqs, ns) == pytest.approx(ordinary, rel=1e-12)
    all_segs = per_char_all_segmentations(m, ns, chars)                     # one segmentation per name
    assert all_segs["max_segmentations"] == 1 and all_segs["nll"] == pytest.approx(ordinary, rel=1e-9)


def test_all_segmentations_never_below_canonical(bpe) -> None:
    ns = names(40, 4)
    m = model_for(bpe, seed=3)
    with torch.no_grad():
        m.token_embedding.mul_(20)
    seqs = make_token_sequences(ns, bpe)
    canonical = per_char_canonical(m, seqs, ns)
    summed = per_char_all_segmentations(m, ns, bpe)
    assert summed["nll"] <= canonical + 1e-12 and summed["max_segmentations"] >= 2
    # one name by hand: −log Σ_seg P(seg) over its enumerated segmentations
    n = ns[0]
    lp = []
    m.eval()
    for seg in bpe.segmentations(n):
        x = torch.tensor([[0, *seg]])
        with torch.no_grad():
            logits = m(x)
        lp.append(-F.cross_entropy(logits[0], torch.tensor([*seg, 0]), reduction="sum").double())
    one = per_char_all_segmentations(m, (n,), bpe)["nll"]
    assert one == pytest.approx(float(-torch.logsumexp(torch.stack(lp), 0)) / (len(n) + 1), rel=1e-6)


def test_loss_constant_is_unchanged_for_characters() -> None:
    vocab = Vocabulary.from_names(["abcdefghijklmnopqrstuvwxyz"])
    for seed in range(3):
        ns = names(100 + seed, seed)
        seqs = make_next_token_sequences(list(ns), vocab, max_len=MAX_LEN)
        for b in (32, 64):
            assert b * seqs.num_targets / seqs.inputs.shape[0] == loss_constant(ns, b)    # bit-identical


def test_training_on_tokens(bpe, tmp_path) -> None:
    data = token_data(bpe, names(120, 5), names(30, 6))
    out = train_run(data, TransformerV2Config(d_model=12, num_layers=1, num_heads=3), Recipe(lr=3e-3, epochs=2,
                    batch_size=16, ema_decay=0.9), 0, tmp_path)
    assert out["status"] in ("completed", "failed_diverged")
    cfg = json.loads((tmp_path / "config.json").read_text())["data"]
    assert cfg["tokenizer"] == "bpe_45" and cfg["tokenizer_sha256"] == bpe.sha256()
    assert cfg["selection_chars"] == sum(len(n) + 1 for n in names(30, 6))


def test_per_char_scores_and_step_a(tmp_path) -> None:
    def write(stage, seeds_vals, chars=None, targets=100):
        meta = {"arms": {"k": {}}, "seeds": [200, 201]}
        (tmp_path / stage).mkdir(parents=True)
        (tmp_path / stage / "stage.json").write_text(json.dumps(meta))
        for s, (raw, ema) in zip((200, 201), seeds_vals):
            run = tmp_path / stage / "k" / f"seed_{s}"
            run.mkdir(parents=True)
            data = {"selection_targets": targets, **({"selection_chars": chars} if chars else {})}
            (run / "config.json").write_text(json.dumps({"data": data}))
            (run / "status.json").write_text(json.dumps({"status": "completed", "best_selection_nll": raw,
                                                         "best_ema_selection_nll": ema}))
    write("stage5a_char", [(2.0, 1.95), (2.0, 1.96)])
    # token arms: per-token NLL × 50 tokens / 100 characters
    for name, ema in (("bpe_64", 3.80), ("bpe_128", 3.94), ("bpe_256", 4.2), ("unigram_128", 4.0), ("unigram_256", 4.1)):
        write(f"stage5a_{name}", [(4.0, ema), (4.0, ema + 0.02)], chars=100, targets=50)
    out = s5.step_a(tmp_path)
    assert out["complete"]
    assert out["scores"]["bpe_64"]["mean_ema"] == pytest.approx((3.80 + 3.82) / 2 * 0.5)
    assert out["best_tokenizer"] == "bpe_64"
    assert out["versus_char"]["bpe_64"]["mean"] == pytest.approx(1.905 - 1.955)
    assert out["step_b"]


def test_stage5_files() -> None:
    files = sorted((sw.STUDY_DIR / "configs").glob("stage5a_*.yaml"))
    assert len(files) == 6
    for f in files:
        stage = sw.load_stage(f)
        arm = stage.arms[0]
        assert stage.budget == "stage5" and stage.seeds == (200, 201) and stage.view == "search"
        assert (arm.model.num_layers, arm.model.d_model, arm.model.num_heads, arm.model.dropout) == (2, 70, 5, 0.1)
        assert arm.recipe.ema_decay == 0.999 and arm.recipe.weight_decay == 0.0
        assert (stage.tokenizer is None) == (f.stem == "stage5a_char")
    # without EMA the character arm is exactly Stage 3's 2 × 70 winner, so its raw runs must reproduce it
    char = sw.load_stage(sw.STUDY_DIR / "configs" / "stage5a_char.yaml").arms[0].as_dict()
    del char["recipe"]["ema_decay"]
    s70 = {a.key: a.as_dict() for a in sw.load_stage(sw.STUDY_DIR / "configs" / "stage3_s70.yaml").arms}
    assert char in s70.values()


def test_divergence_threshold_is_ln_k(bpe, tmp_path) -> None:
    # a token model starts near ln K > ln 27; one epoch of ordinary training must not be called divergent
    big = tk.train_bpe(names(400, 0), 60)
    assert math.log(big.num_classes) > math.log(27)
    data = token_data(big, names(60, 7), names(20, 8), name="bpe_60")
    out = train_run(data, TransformerV2Config(d_model=12, num_layers=1, num_heads=3), Recipe(lr=1e-4, epochs=1,
                    batch_size=16), 0, tmp_path)
    assert out["status"] == "completed"


def test_per_name_nll_and_lengths(bpe) -> None:
    from training.recipe_capacity_study.evaluation import per_char_by_length, per_name_nll
    ns = names(50, 9)
    seqs = make_token_sequences(ns, bpe)
    m = model_for(bpe, seed=4)
    per = per_name_nll(m, seqs)
    assert per.shape == (50,) and float(per.sum()) == pytest.approx(evaluate(m, seqs)["sum"], rel=1e-12)
    by = per_char_by_length(per, ns)
    assert sum(v["names"] for v in by.values()) == 50
    total = sum(v["nll"] * v["names"] * (L + 1) for L, v in by.items())
    assert total / sum(len(n) + 1 for n in ns) == pytest.approx(per_char_canonical(m, seqs, ns), rel=1e-12)
