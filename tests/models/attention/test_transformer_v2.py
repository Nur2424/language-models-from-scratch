"""Tests for ``models/attention/transformer_v2.py`` (spec ``transformer_v2_spec.md`` §13).
Synthetic data only: no test reads ``data/`` or ``results/``."""
from __future__ import annotations

import inspect
import itertools
import math
import random

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

import models.attention.transformer_v2 as tv2
from models.attention.transformer import TransformerConfig, TransformerLanguageModel
from models.attention.transformer_v2 import (
    TransformerV2Config,
    TransformerV2LanguageModel,
    apply_rope,
    dropout,
    parameter_count,
    rms_norm,
    rope_tables,
    silu,
)
from tests.models.attention.transformer_v2_reference import reference_logits
from utils.checkpoint import save_checkpoint
from utils.data import make_next_token_sequences
from utils.reproducibility import make_generator
from utils.vocabulary import Vocabulary

OPTIONS = list(itertools.product(("layernorm", "rmsnorm"), ("gelu", "swiglu"), ("learned", "rope")))
OPTION_IDS = ["-".join(o) for o in OPTIONS]
BUNDLE = dict(norm="rmsnorm", ffn="swiglu", positions="rope")
# (L, d, H): default-option count, full-bundle count (spec §4.3)
STUDY_SHAPES = {(1, 42, 3): (23_604, 22_596), (2, 70, 5): (122_570, 120_540), (4, 98, 7): (470_498, 465_696),
                (4, 140, 10): (954_380, 947_520), (2, 140, 10): (480_340, 475_720), (8, 70, 5): (480_830, 476_280)}
LN27 = math.log(27)


@pytest.fixture(scope="module")
def vocab() -> Vocabulary:
    return Vocabulary.from_names(["abcdefghijklmnopqrstuvwxyz"])


def cfg(d=12, L=2, H=3, **kw) -> TransformerV2Config:
    return TransformerV2Config(d_model=d, num_layers=L, num_heads=H, **kw)


def make(vocab, d=12, L=2, H=3, seed=0, **kw) -> TransformerV2LanguageModel:
    return TransformerV2LanguageModel(vocab, cfg(d, L, H, **kw), generator=make_generator(seed))


def opts(o) -> dict:
    return dict(norm=o[0], ffn=o[1], positions=o[2])


def random_names(n: int, seed: int, lo: int = 2, hi: int = 15) -> list[str]:
    rng = random.Random(seed)
    return ["".join(rng.choice("abcdefghijklmnopqrstuvwxyz") for _ in range(rng.randint(lo, hi))) for _ in range(n)]


def batch(vocab, n=6, seed=0) -> torch.Tensor:
    return make_next_token_sequences(random_names(n, seed), vocab, max_len=16).inputs


def perturb(m: nn.Module, scale: float = 0.1) -> None:
    """Give every bias and norm parameter a non-trivial value (zeros and ones hide mistakes)."""
    with torch.no_grad():
        for name, p in m.named_parameters():
            if "b_" in name or "beta" in name or "gamma" in name:
                p.add_(scale * torch.randn(p.shape, generator=make_generator(len(name)), dtype=p.dtype))


# ------------------------------------------------------------------ §13.1 general
@pytest.mark.parametrize("o", OPTIONS, ids=OPTION_IDS)
def test_shapes_and_edge_cases(vocab, o) -> None:
    m = make(vocab, **opts(o))
    out = m(batch(vocab))
    assert out.shape == (6, 16, 27) and out.dtype == torch.float32
    assert m(torch.zeros(1, 1, dtype=torch.long)).shape == (1, 1, 27)
    assert m(torch.zeros(0, 5, dtype=torch.long)).shape == (0, 5, 27)


@pytest.mark.parametrize("shape", list(STUDY_SHAPES), ids=[f"{L}x{d}" for L, d, _ in STUDY_SHAPES])
def test_study_shape_parameter_counts(vocab, shape) -> None:
    L, d, H = shape
    default, bundle = STUDY_SHAPES[shape]
    assert parameter_count(cfg(d, L, H)) == default
    assert parameter_count(cfg(d, L, H, **BUNDLE)) == bundle
    assert cfg(d, L, H).d_k == 14


@pytest.mark.parametrize("o", OPTIONS, ids=OPTION_IDS)
def test_parameter_count_formula(vocab, o) -> None:
    for d, L, H in ((12, 2, 3), (42, 1, 3), (20, 3, 2)):
        m = make(vocab, d, L, H, **opts(o))
        assert m.num_parameters == parameter_count(m.config)


def test_defaults_count_equals_model_02(vocab) -> None:
    for d, L in ((42, 1), (30, 2), (24, 3)):
        m2 = TransformerLanguageModel(vocab, TransformerConfig("gpt2_style", d, L), generator=make_generator(0))
        assert parameter_count(cfg(d, L, 3)) == m2.num_parameters


def test_configuration_validation() -> None:
    with pytest.raises(ValueError):
        cfg(12, 2, 5)                                  # not divisible
    with pytest.raises(ValueError):
        cfg(15, 1, 5, positions="rope")                # odd d_k with RoPE
    cfg(15, 1, 5)                                      # odd d_k is fine with learned positions
    for p in (-0.1, 1.0, True, "0.1"):
        with pytest.raises(ValueError):
            cfg(dropout=p)
    for bad in (dict(norm="batchnorm"), dict(ffn="relu"), dict(positions="sinusoidal"), dict(max_len=15)):
        with pytest.raises(ValueError):
            cfg(**bad)
    assert cfg(dropout=0).dropout == 0.0 and isinstance(cfg(dropout=0).dropout, float)
    assert cfg().d_ff == 48 and cfg(ffn="swiglu").d_ff == 32 and cfg(70, 2, 5, ffn="swiglu").d_ff == 187


def test_input_validation(vocab) -> None:
    m = make(vocab)
    for bad in (torch.zeros(1, 17, dtype=torch.long), torch.tensor([[0, 28]]), torch.tensor([[0, 27, 3]]),
                torch.zeros(1, 3)):
        with pytest.raises(ValueError):
            m(bad)
    x = torch.tensor([[0, 1, 2]])
    for pos in (torch.tensor([[0, 1, 16]]), torch.tensor([[0, 2, 1]]), torch.tensor([[0, 1]])):
        with pytest.raises(ValueError):
            m(x, positions=pos)


@pytest.mark.parametrize("o", OPTIONS, ids=OPTION_IDS)
def test_determinism(vocab, o) -> None:
    a, b, c = make(vocab, seed=3, **opts(o)), make(vocab, seed=3, **opts(o)), make(vocab, seed=4, **opts(o))
    x = batch(vocab)
    assert torch.equal(a(x), b(x))
    assert all(torch.equal(p, q) for p, q in zip(a.parameters(), b.parameters()))
    assert not torch.equal(a(x), c(x))


def test_dropout_rate_does_not_change_initial_weights(vocab) -> None:
    a, b = make(vocab, seed=5), make(vocab, seed=5, dropout=0.3)
    assert all(torch.equal(p, q) for p, q in zip(a.parameters(), b.parameters()))


@pytest.mark.parametrize("o", OPTIONS, ids=OPTION_IDS)
def test_weight_tying(vocab, o) -> None:
    m = make(vocab, **opts(o))
    shapes = [tuple(p.shape) for p in m.parameters()]
    assert shapes.count((27, m.config.d_model)) == 1
    x = torch.tensor([[0, 1, 2]])                       # 'z' (id 26) is not an input here
    with torch.no_grad():
        before = m(x).clone()
        m.token_embedding[26] += torch.randn(m.config.d_model, generator=torch.Generator().manual_seed(0))
        after = m(x)
    assert not torch.allclose(before[..., 26], after[..., 26])
    assert torch.allclose(before[..., :26], after[..., :26])


def test_prohibited_modules_and_independence(vocab) -> None:
    for o in OPTIONS:
        for mod in make(vocab, dropout=0.1, **opts(o)).modules():
            assert not isinstance(mod, (nn.Linear, nn.LayerNorm, nn.Dropout, nn.GELU, nn.SiLU,
                                        nn.MultiheadAttention, nn.Transformer, nn.TransformerEncoderLayer))
            assert type(mod).__name__ != "RMSNorm"
    src = inspect.getsource(tv2)
    for banned in ("nn.Linear", "nn.LayerNorm", "nn.RMSNorm", "nn.Dropout", "nn.SiLU", "nn.GELU", "F.",
                   "nn.functional", "MultiheadAttention", "scaled_dot_product_attention", "manual_seed",
                   "models.attention.transformer import", "import models.attention.transformer\n"):
        assert banned not in src, banned


# ------------------------------------------------------------------ §13.2 mathematics
@pytest.mark.parametrize("d,L", [(42, 1), (30, 2), (24, 3)])
def test_equals_model_02_at_defaults(vocab, d, L) -> None:
    m2 = TransformerLanguageModel(vocab, TransformerConfig("gpt2_style", d, L), generator=make_generator(7))
    m3 = make(vocab, d, L, 3, seed=7)
    s2, s3 = m2.state_dict(), m3.state_dict()
    assert list(s2) == list(s3)
    assert all(torch.equal(s2[k], s3[k]) for k in s2)
    perturb(m2)
    m3.load_state_dict(m2.state_dict())
    x = batch(vocab, n=8, seed=d)
    assert torch.equal(m2(x), m3(x))
    pos = torch.cummax(torch.randint(0, 16, x.shape, generator=torch.Generator().manual_seed(1)), dim=1).values
    assert torch.equal(m2(x, positions=pos), m3(x, positions=pos))


@pytest.mark.parametrize("o", OPTIONS, ids=OPTION_IDS)
@pytest.mark.parametrize("d,L,H", [(12, 2, 3), (8, 1, 2)])
def test_reference_implementation(vocab, o, d, L, H) -> None:
    m = make(vocab, d, L, H, seed=11, **opts(o)).double().eval()
    perturb(m)
    x = batch(vocab, n=3, seed=d)
    assert torch.allclose(m(x), reference_logits(m, x), rtol=0, atol=1e-10)
    pos = torch.cummax(torch.tensor([[0, 3, 3, 5, 6, 8, 9, 9, 10, 11, 12, 13, 14, 15, 15, 15]] * 3), dim=1).values
    assert torch.allclose(m(x, positions=pos), reference_logits(m, x, pos), rtol=0, atol=1e-10)


@pytest.mark.parametrize("o", OPTIONS, ids=OPTION_IDS)
@pytest.mark.parametrize("mode", ["eval", "train"])
def test_no_leakage_and_prefix_equivalence(vocab, o, mode) -> None:
    m = make(vocab, seed=5, dropout=0.2, **opts(o))
    m.train(mode == "train")
    x = batch(vocab, n=4, seed=1)

    def run(inp: torch.Tensor) -> torch.Tensor:
        m.set_dropout_generator(make_generator(99))   # identical masks for both inputs
        return m(inp)

    full = run(x)
    gen = torch.Generator().manual_seed(0)
    for t in (0, 3, 7):
        y = x.clone()
        rows = x[:, t] != vocab.pad_id
        y[rows, t + 1:] = torch.randint(1, 27, (int(rows.sum()), 16 - t - 1), generator=gen)
        assert torch.allclose(run(y)[:, : t + 1], full[:, : t + 1], atol=1e-6)
        if mode == "eval":
            prefix = m(x[:, : t + 1])
            valid = x[:, t] != vocab.pad_id
            assert torch.allclose(prefix[valid, t], full[valid, t], atol=1e-6)


@pytest.mark.parametrize("o", OPTIONS, ids=OPTION_IDS)
def test_padding_content_is_irrelevant(vocab, o) -> None:
    m = make(vocab, seed=6, **opts(o))
    x = batch(vocab, n=5, seed=2)
    valid = x != vocab.pad_id
    y = torch.where(valid, x, torch.randint(1, 27, x.shape, generator=torch.Generator().manual_seed(1)))
    assert torch.allclose(m(x)[valid], m(y)[valid], atol=1e-6)


def test_rms_norm() -> None:
    x = torch.randn(4, 7, dtype=torch.float64, generator=torch.Generator().manual_seed(0))
    ones = torch.ones(7, dtype=torch.float64)
    y = rms_norm(x, ones, 0.0)
    assert torch.allclose(y.pow(2).mean(-1).sqrt(), torch.ones(4, dtype=torch.float64), atol=1e-12)
    assert torch.allclose(rms_norm(3.5 * x, ones, 0.0), y, atol=1e-12)
    g = torch.rand(7, dtype=torch.float64)
    assert torch.allclose(rms_norm(x, g, 0.0), g * y, atol=1e-12)
    assert torch.equal(rms_norm(torch.zeros(7, dtype=torch.float64), ones, 1e-5), torch.zeros(7, dtype=torch.float64))


def test_silu_and_swiglu_block(vocab) -> None:
    z = torch.linspace(-6, 6, 101, dtype=torch.float64)
    assert torch.allclose(silu(z), F.silu(z), atol=1e-12)          # oracle in the test only
    m = make(vocab, ffn="swiglu").double()
    blk = m.blocks[0]
    x = torch.randn(5, 12, dtype=torch.float64, generator=torch.Generator().manual_seed(2))
    expected = (F.silu(x @ blk.w_g.T) * (x @ blk.w_u.T)) @ blk.w_d.T
    assert torch.allclose(blk.ffn(x), expected, atol=1e-12)
    assert not hasattr(blk, "b_1") and blk.w_g.shape == (m.config.d_ff, 12)


def test_rope() -> None:
    dk = 14
    cos, sin = rope_tables(16, dk)
    assert cos.shape == (16, dk // 2)
    g = torch.Generator().manual_seed(3)
    q = torch.randn(1, 1, 16, dk, dtype=torch.float64, generator=g)
    k = torch.randn(1, 1, 16, dk, dtype=torch.float64, generator=g)

    def rot(x: torch.Tensor, positions: list[int]) -> torch.Tensor:
        idx = torch.tensor(positions)
        return apply_rope(x, cos[idx].view(1, 1, -1, dk // 2), sin[idx].view(1, 1, -1, dk // 2))

    same = [0] * 16
    assert torch.equal(rot(q, same), q)                               # position 0 is the identity
    rq = rot(q, list(range(16)))
    assert torch.allclose(rq.norm(dim=-1), q.norm(dim=-1), atol=1e-12)   # norm preserved
    p, i = 7, 3                                                       # values against the formula
    a = p * 10000 ** (-2 * i / dk)
    x0, x1 = float(q[0, 0, p, 2 * i]), float(q[0, 0, p, 2 * i + 1])
    assert float(rq[0, 0, p, 2 * i]) == pytest.approx(x0 * math.cos(a) - x1 * math.sin(a), abs=1e-12)
    assert float(rq[0, 0, p, 2 * i + 1]) == pytest.approx(x0 * math.sin(a) + x1 * math.cos(a), abs=1e-12)
    # q̃·k̃ depends only on the position difference: shift both positions by the same amount
    qv, kv = q[..., :1, :], k[..., :1, :]
    for pq, pk in ((5, 2), (9, 4)):
        base = (rot(qv, [pq]) * rot(kv, [pk])).sum()
        for shift in (1, 6):
            assert float((rot(qv, [pq + shift]) * rot(kv, [pk + shift])).sum()) == pytest.approx(float(base), abs=1e-12)


def test_dropout_function() -> None:
    x = torch.ones(200_000)
    for p in (0.1, 0.3):
        y = dropout(x, p, make_generator(1))
        kept = float((y != 0).float().mean())
        se = math.sqrt(p * (1 - p) / x.numel())
        assert abs(kept - (1 - p)) < 4 * se
        values = torch.unique(y)
        assert len(values) == 2 and values[0] == 0 and float(values[1]) == pytest.approx(1 / (1 - p))
        assert abs(float(y.mean()) - 1.0) < 4 * se / (1 - p)
    g = make_generator(5)
    state = g.get_state()
    first = dropout(x[:100], 0.2, g)
    g.set_state(state)
    assert torch.equal(dropout(x[:100], 0.2, g), first)           # restoring the state reproduces masks


def test_dropout_in_the_model(vocab) -> None:
    x = batch(vocab)
    plain = make(vocab, seed=8)
    m = make(vocab, seed=8, dropout=0.25)
    g = make_generator(3)
    m.set_dropout_generator(g)
    state = g.get_state()
    m.eval()                                                         # evaluation mode: no dropout
    assert torch.equal(m(x), plain(x)) and torch.equal(g.get_state(), state)
    plain.train()                                                    # p = 0 in training mode: identity
    plain.set_dropout_generator(g)
    assert torch.equal(plain(x), m(x)) and torch.equal(g.get_state(), state)
    m.train()
    m.set_dropout_generator(make_generator(3))
    a = m(x)
    m.set_dropout_generator(make_generator(3))
    assert torch.equal(m(x), a)                                      # same seed: bit-identical
    assert not torch.equal(a, plain(x))
    fresh = make(vocab, seed=8, dropout=0.25).train()
    with pytest.raises(RuntimeError):
        fresh(x)                                                     # no generator, no hidden randomness


def test_initialisation_statistics(vocab) -> None:
    L = 2
    for ffn in ("gelu", "swiglu"):
        m = make(vocab, 70, L, 5, seed=1, ffn=ffn)
        assert m.token_embedding.std().item() == pytest.approx(0.02, rel=0.15)
        assert m.position_embedding.std().item() == pytest.approx(0.01, rel=0.15)
        for blk in m.blocks:
            assert blk.w_q.std().item() == pytest.approx(0.02, rel=0.15)
            assert blk.w_o.std().item() == pytest.approx(0.02 / math.sqrt(2 * L), rel=0.15)
            if ffn == "gelu":
                assert blk.w_1.std().item() == pytest.approx(0.02, rel=0.15)
                assert blk.w_2.std().item() == pytest.approx(0.02 / math.sqrt(2 * L), rel=0.15)
            else:
                assert blk.w_g.std().item() == pytest.approx(0.02, rel=0.15)
                assert blk.w_u.std().item() == pytest.approx(0.02, rel=0.15)
                assert blk.w_d.std().item() == pytest.approx(0.02 / math.sqrt(2 * L), rel=0.15)
    data = make_next_token_sequences(random_names(64, 9), vocab, max_len=16)
    for kw in ({}, BUNDLE):                                          # initial loss just above ln 27
        logits = make(vocab, 70, L, 5, seed=1, **kw)(data.inputs)
        loss = F.cross_entropy(logits[data.mask], data.targets[data.mask]).item()
        assert 0.0 <= loss - LN27 <= 0.05


@pytest.mark.parametrize("o", OPTIONS, ids=OPTION_IDS)
def test_gradcheck(vocab, o) -> None:
    m = make(vocab, 8, 2, 2, **opts(o)).double()
    perturb(m, 0.05)
    with torch.no_grad():
        for name, p in m.named_parameters():
            p.add_(0.05 * torch.randn(p.shape, dtype=torch.float64, generator=make_generator(len(name) + 1)))
    names = [n for n, _ in m.named_parameters()]
    params = tuple(p.detach().clone().requires_grad_(True) for p in m.parameters())
    x = batch(vocab, n=2, seed=4)[:, :6]
    x = torch.where(x == vocab.pad_id, torch.zeros_like(x), x)

    def f(*ps):
        return torch.func.functional_call(m, dict(zip(names, ps)), (x,)).sum()

    assert torch.autograd.gradcheck(f, params, eps=1e-6, atol=1e-5)


# ------------------------------------------------------------------ §13.3 behaviour
@pytest.mark.parametrize("kw", [{}, BUNDLE], ids=["defaults", "bundle"])
def test_can_overfit_a_small_batch(vocab, kw) -> None:
    m = make(vocab, 30, 2, 3, seed=1, **kw)
    data = make_next_token_sequences(random_names(32, 3), vocab, max_len=16)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-2, weight_decay=0.0)
    for _ in range(300):
        opt.zero_grad()
        loss = F.cross_entropy(m(data.inputs)[data.mask], data.targets[data.mask])
        loss.backward()
        opt.step()
    assert loss.item() < 1.0


@pytest.mark.parametrize("kw", [{}, dict(BUNDLE, dropout=0.3)], ids=["defaults", "bundle-dropout"])
def test_generation(vocab, kw) -> None:
    m = make(vocab, seed=2, **kw).train()                            # generate switches to eval itself
    s1 = m.generate(20, generator=torch.Generator().manual_seed(0))
    s2 = m.generate(20, generator=torch.Generator().manual_seed(0))
    assert s1 == s2 and m.training
    for s in s1:
        assert "." not in s.text and len(s.text) <= 15 and set(s.text) <= set("abcdefghijklmnopqrstuvwxyz")
        assert s.finished or len(s.text) == 15


@pytest.mark.parametrize("o", OPTIONS, ids=OPTION_IDS)
def test_checkpoint_round_trip(vocab, o, tmp_path) -> None:
    m = make(vocab, 12, 2, 3, seed=8, dropout=0.1, **opts(o))
    perturb(m)
    path = save_checkpoint(tmp_path / "m.pt", kind="final", model=m, config={"model": m.config_dict()},
                           vocab=vocab.to_dict())
    back = TransformerV2LanguageModel.from_checkpoint(path, expected_vocab=vocab, expected_config=m.config)
    x = batch(vocab)
    assert torch.equal(back.eval()(x), m.eval()(x)) and back.config == m.config
    with pytest.raises(tv2.IncompatibleCheckpointError):
        TransformerV2LanguageModel.from_checkpoint(path, expected_config=cfg(12, 2, 3))
    other = Vocabulary.from_names(["abc"])
    with pytest.raises(tv2.IncompatibleCheckpointError):
        TransformerV2LanguageModel.from_checkpoint(path, expected_vocab=other)


def test_model_02_checkpoint_is_refused(vocab, tmp_path) -> None:
    m2 = TransformerLanguageModel(vocab, TransformerConfig("gpt2_style", 12, 2), generator=make_generator(0))
    path = save_checkpoint(tmp_path / "m2.pt", kind="final", model=m2, config={"model": m2.config_dict()},
                           vocab=vocab.to_dict())
    with pytest.raises(tv2.IncompatibleCheckpointError):
        TransformerV2LanguageModel.from_checkpoint(path)


def test_yaml_defaults_are_model_02() -> None:
    from utils.config import default_config_paths, load_config

    loaded = load_config(default_config_paths("transformer_v2"), model_config_cls=TransformerV2Config)
    assert loaded.model.params == TransformerV2Config()
