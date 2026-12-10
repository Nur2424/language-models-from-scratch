"""Tests for ``training/recipe_capacity_study/recipe.py`` (Stage 0 specification §4 and §7).

Most tests use a tiny synthetic data view, so that whole runs take a second. One test trains the
real baseline recipe for two epochs and compares it with the published Transformer study run."""
from __future__ import annotations

import json
import math
import random
from pathlib import Path

import pytest
import torch

from models.attention.transformer_v2 import TransformerV2Config, TransformerV2LanguageModel
from training.recipe_capacity_study import recipe as rc
from training.recipe_capacity_study.recipe import Recipe, lr_at, total_steps, train_run, warmup_steps
from training.recipe_capacity_study.splits import MAX_LEN, StudyData
from utils.data import make_next_token_sequences
from utils.paths import REPO_ROOT
from utils.reproducibility import make_generator
from utils.vocabulary import Vocabulary

PUBLISHED = REPO_ROOT / "results" / "experiments" / "transformer_study" / "final" / "gpt2_style"
SMALL = TransformerV2Config(d_model=12, num_layers=2, num_heads=3)


def random_names(n: int, seed: int) -> tuple[str, ...]:
    rng = random.Random(seed)
    return tuple("".join(rng.choice("abcdefghijklmnopqrstuvwxyz") for _ in range(rng.randint(2, 10)))
                 for _ in range(n))


@pytest.fixture(scope="module")
def tiny() -> StudyData:
    vocab = Vocabulary.from_names(["abcdefghijklmnopqrstuvwxyz"])
    train, sel = random_names(100, 1), random_names(30, 2)
    return StudyData(view="search", selection_name="inner_val", vocab=vocab, train_names=train,
                     selection_names=sel, train=make_next_token_sequences(list(train), vocab, max_len=MAX_LEN),
                     selection=make_next_token_sequences(list(sel), vocab, max_len=MAX_LEN))


def history(run_dir: Path) -> list[dict]:
    return [json.loads(line) for line in (run_dir / "history.jsonl").read_text().splitlines()]


def without_times(rows: list[dict]) -> list[dict]:
    return [{k: v for k, v in r.items() if k not in ("cpu_seconds", "wall_seconds")} for r in rows]


# ------------------------------------------------------------------ the recipe
def test_recipe_validation() -> None:
    for bad in (dict(optimizer="adam"), dict(schedule="linear"), dict(lr=0), dict(lr=float("nan")),
                dict(optimizer="sgd", weight_decay=0.1), dict(batch_size=0), dict(epochs=1.5),
                dict(clip_norm=0), dict(warmup_fraction=0), dict(final_lr_fraction=1.5), dict(decay_embedding=1)):
        with pytest.raises(ValueError):
            Recipe(**bad)
    assert Recipe(lr=1).lr == 1.0 and Recipe(clip_norm=None).clip_norm is None


def test_schedules() -> None:
    r = Recipe(lr=0.01, schedule="warmup_cosine", epochs=10, batch_size=32)
    S = total_steps(r, 25_640)
    assert S == 10 * 802
    w = warmup_steps(r, S)
    assert w == round(0.02 * S) == 160
    assert lr_at(0, S, r) == pytest.approx(0.01 / w)
    assert lr_at(w - 1, S, r) == pytest.approx(0.01)                          # peak at the end of warm-up
    assert lr_at(S - 1, S, r) == pytest.approx(0.001)                         # 10% at the last update
    rates = [lr_at(s, S, r) for s in range(S)]
    assert all(a >= b for a, b in zip(rates[w - 1:], rates[w:]))              # never rises after warm-up
    assert all(a < b for a, b in zip(rates[:w - 1], rates[1:w]))              # rises during warm-up
    mid = w - 1 + (S - w) // 2 + 1                                            # halfway through the decay
    assert lr_at(mid, S, r) == pytest.approx(0.0055, abs=2e-5)
    c = Recipe(lr=0.01, schedule="constant")
    assert {lr_at(s, 100, c) for s in range(100)} == {0.01}
    with pytest.raises(ValueError):
        lr_at(S, S, r)


def test_parameter_groups() -> None:
    vocab = Vocabulary.from_names(["abc"])
    for kw in ({}, dict(ffn="swiglu", norm="rmsnorm", positions="rope")):
        m = TransformerV2LanguageModel(vocab, TransformerV2Config(d_model=12, num_layers=2, num_heads=3, **kw),
                                       generator=make_generator(0))
        decay, no_decay = rc.parameter_groups(m)
        names_d, names_n = {n for n, _ in decay}, {n for n, _ in no_decay}
        assert names_d.isdisjoint(names_n) and names_d | names_n == {n for n, _ in m.named_parameters()}
        assert "token_embedding" in names_d
        assert all(n == "token_embedding" or n.split(".")[-1].startswith("w_") for n in names_d)
        assert all(p.dim() == 2 for _, p in decay)
        assert all(p.dim() == 1 or n == "position_embedding" for n, p in no_decay)
        if kw:
            assert {"blocks.0.w_g", "blocks.0.w_u", "blocks.0.w_d"} <= names_d
        else:
            assert "position_embedding" in names_n and "blocks.1.w_1" in names_d
        decay2, no_decay2 = rc.parameter_groups(m, decay_embedding=False)
        assert {n for n, _ in decay2} == names_d - {"token_embedding"}
        assert {n for n, _ in no_decay2} == names_n | {"token_embedding"}
    opt = rc.make_optimizer(m, Recipe(weight_decay=0.1))
    assert [g["weight_decay"] for g in opt.param_groups] == [0.1, 0.0]
    assert isinstance(opt, torch.optim.AdamW) and opt.defaults["betas"] == (0.9, 0.999)
    assert isinstance(rc.make_optimizer(m, Recipe(optimizer="sgd", lr=0.1)), torch.optim.SGD)


def test_loss_constant() -> None:
    names = ("ab", "cde", "f")                 # 3 + 4 + 2 = 9 targets over 3 names
    assert rc.loss_constant(names, 32) == pytest.approx(32 * 9 / 3)
    assert rc.loss_constant(names, 64) == pytest.approx(2 * rc.loss_constant(names, 32))


# ------------------------------------------------------------------ the training loop
def test_run_is_deterministic_and_resumable(tiny, tmp_path) -> None:
    r = Recipe(lr=3e-3, schedule="warmup_cosine", weight_decay=0.1, epochs=4, batch_size=16)
    cfg = TransformerV2Config(d_model=12, num_layers=2, num_heads=3, dropout=0.1)
    a, b, c = tmp_path / "a", tmp_path / "b", tmp_path / "c"
    out_a = train_run(tiny, cfg, r, 5, a)
    out_b = train_run(tiny, cfg, r, 5, b)
    assert out_a["status"] == "completed" and without_times(history(a)) == without_times(history(b))
    paused = train_run(tiny, cfg, r, 5, c, stop_epoch=2)                        # a rung
    assert paused["status"] == "paused" and paused["completed_epochs"] == 2
    assert not (c / "status.json").exists()
    out_c = train_run(tiny, cfg, r, 5, c)                                       # promotion resumes the run
    assert without_times(history(c)) == without_times(history(a))
    for key in ("best_epoch", "best_selection_nll", "train_nll_at_best", "completed_epochs"):
        assert out_c[key] == out_a[key]
    other = tmp_path / "d"
    train_run(tiny, cfg, r, 6, other)
    assert history(other)[-1]["param_sha256"] != history(a)[-1]["param_sha256"]


def test_resume_after_an_interrupted_epoch(tiny, tmp_path) -> None:
    """A run killed mid-epoch restarts from its last finished epoch and ends identical."""
    r = Recipe(lr=3e-3, epochs=3, batch_size=16)
    straight, broken = tmp_path / "s", tmp_path / "b"
    train_run(tiny, SMALL, r, 1, straight)
    train_run(tiny, SMALL, r, 1, broken, stop_epoch=1)
    with open(broken / "history.jsonl", "a") as fh:                             # a row the crash left behind
        fh.write(json.dumps({"epoch": 2, "partial": True}) + "\n")
    train_run(tiny, SMALL, r, 1, broken)
    assert without_times(history(broken)) == without_times(history(straight))


def test_run_records(tiny, tmp_path) -> None:
    r = Recipe(lr=3e-3, epochs=2, batch_size=16)
    out = train_run(tiny, SMALL, r, 0, tmp_path)
    rows = history(tmp_path)
    assert [row["epoch"] for row in rows] == [0, 1, 2]
    assert rows[0]["selection_nll"] > rows[-1]["selection_nll"]
    for row in rows[1:]:
        assert 0.0 <= row["clipped_fraction"] <= 1.0 and row["mean_grad_norm"] > 0
        assert row["cpu_seconds"] > 0 and row["step"] == row["epoch"] * math.ceil(100 / 16)
        pos = row["selection_by_position"]
        assert sum(pos["count"]) == tiny.selection.num_targets
        assert sum(pos["sum"]) / sum(pos["count"]) == pytest.approx(row["selection_nll"], rel=1e-12)
    status = json.loads((tmp_path / "status.json").read_text())
    assert status == out and status["status"] == "completed" and status["num_parameters"] == 4_308
    assert status["best_selection_nll"] == min(row["selection_nll"] for row in rows[1:])
    assert status["train_nll_at_best"] is not None and status["cpu_seconds"] > 0
    config = json.loads((tmp_path / "config.json").read_text())
    assert config["recipe"]["lr"] == 3e-3 and config["seed"] == 0 and config["data"]["view"] == "search"
    assert (tmp_path / "model_best.pt").is_file() and (tmp_path / "checkpoint_last.pt").is_file()
    with pytest.raises(ValueError):
        train_run(tiny, SMALL, r, 0, tmp_path)                                  # a finished run is never rerun


def test_configuration_mismatch_is_refused(tiny, tmp_path) -> None:
    train_run(tiny, SMALL, Recipe(lr=3e-3, epochs=2, batch_size=16), 0, tmp_path, stop_epoch=1)
    with pytest.raises(ValueError):
        train_run(tiny, SMALL, Recipe(lr=1e-3, epochs=2, batch_size=16), 0, tmp_path)
    with pytest.raises(ValueError):
        train_run(tiny, SMALL, Recipe(lr=3e-3, epochs=2, batch_size=16), 1, tmp_path)
    with pytest.raises(ValueError):
        train_run(tiny, SMALL, Recipe(lr=3e-3, epochs=2, batch_size=16), 0, tmp_path, stop_epoch=3)


def test_clipping_is_applied_and_counted(tiny, tmp_path) -> None:
    clipped = train_run(tiny, SMALL, Recipe(optimizer="sgd", lr=0.1, epochs=1, batch_size=16, clip_norm=1e-6), 0,
                        tmp_path / "a")
    assert history(tmp_path / "a")[1]["clipped_fraction"] == 1.0
    # with updates this small the model stays at its initial loss, just above ln 27, so the divergence
    # rule flags it; that is the rule working, not a clipping failure
    assert clipped["status"] in ("completed", "failed_diverged")
    train_run(tiny, SMALL, Recipe(optimizer="sgd", lr=0.1, epochs=1, batch_size=16, clip_norm=None), 0,
              tmp_path / "b")
    assert history(tmp_path / "b")[1]["clipped_fraction"] == 0.0
    # clipping to a tiny norm barely moves the weights; no clipping moves them more
    assert history(tmp_path / "a")[1]["selection_nll"] > history(tmp_path / "b")[1]["selection_nll"]


def test_failures_are_recorded(tiny, tmp_path) -> None:
    out = train_run(tiny, SMALL, Recipe(optimizer="sgd", lr=1e4, epochs=2, batch_size=16, clip_norm=None), 0,
                    tmp_path)
    assert out["status"] in ("failed_diverged", "failed_mechanical")
    assert json.loads((tmp_path / "status.json").read_text())["status"] == out["status"]


# ------------------------------------------------------------------ the published baseline
@pytest.mark.skipif(not (PUBLISHED / "seed_0" / "history.jsonl").is_file(), reason="published runs not present")
def test_baseline_recipe_reproduces_the_published_run(tmp_path) -> None:
    """Model 03 at its defaults with the baseline recipe (plain SGD 0.1, no clipping) trains like
    the published Transformer (GPT-2) run of seed 0: same initial weights; the same dev NLL at
    epochs 1–2 up to floating-point differences between machines and thread counts."""
    from training.recipe_capacity_study.splits import load_study_data

    data = load_study_data("confirmation")
    r = Recipe(optimizer="sgd", lr=0.1, schedule="constant", epochs=48, clip_norm=None)
    train_run(data, TransformerV2Config(), r, 0, tmp_path, stop_epoch=2)
    published = [json.loads(line) for line in (PUBLISHED / "seed_0" / "history.jsonl").read_text().splitlines()]
    mine = history(tmp_path)
    assert mine[0]["param_sha256"] == published[0]["param_sha256"]
    for a, b in zip(mine[:3], published[:3]):
        assert a["selection_nll"] == pytest.approx(b["dev_nll"], abs=1e-6)
    for a, b in zip(mine[1:3], published[1:3]):
        assert a["running_train_nll"] == pytest.approx(b["running_train_nll"], abs=1e-6)


# ------------------------------------------------------------------ EMA (Stage 4 specification §2, §5)
def test_ema_leaves_training_unchanged(tiny, tmp_path) -> None:
    cfg = TransformerV2Config(d_model=12, num_layers=2, num_heads=3, dropout=0.1)
    plain, averaged = tmp_path / "plain", tmp_path / "ema"
    train_run(tiny, cfg, Recipe(lr=3e-3, epochs=3, batch_size=16), 4, plain)
    out = train_run(tiny, cfg, Recipe(lr=3e-3, epochs=3, batch_size=16, ema_decay=0.9), 4, averaged)
    a, b = history(plain), history(averaged)
    for ra, rb in zip(a, b):
        for key in ("param_sha256", "running_train_nll", "selection_nll", "clipped_fraction"):
            assert ra[key] == rb[key]
        assert "ema_selection_nll" in rb and "ema_selection_nll" not in ra
    assert b[0]["ema_selection_nll"] == b[0]["selection_nll"]               # the average starts at the initial weights
    assert out["best_ema_selection_nll"] == min(r["ema_selection_nll"] for r in b[1:])
    assert (averaged / "model_best_ema.pt").is_file() and not (plain / "model_best_ema.pt").exists()
    assert "best_ema_selection_nll" not in json.loads((plain / "status.json").read_text())


def test_ema_update_by_hand() -> None:
    vocab = Vocabulary.from_names(["abc"])
    model = TransformerV2LanguageModel(vocab, SMALL, generator=make_generator(0))
    ema = rc.EMA(model, 0.75)
    start = [p.detach().clone() for p in model.parameters()]
    with torch.no_grad():
        for p in model.parameters():
            p.add_(1.0)
    ema.update(model)
    for e, s in zip(ema.shadow, start):                                     # 0.75·s + 0.25·(s + 1) = s + 0.25
        assert torch.allclose(e, s + 0.25, atol=1e-6)
    trained = [p.detach().clone() for p in model.parameters()]
    ema.swap_in(model)
    assert all(torch.equal(p, e) for p, e in zip(model.parameters(), ema.shadow))
    ema.swap_out(model)
    assert all(torch.equal(p, t) for p, t in zip(model.parameters(), trained))   # restored exactly


def test_ema_resumes(tiny, tmp_path) -> None:
    r = Recipe(lr=3e-3, epochs=3, batch_size=16, ema_decay=0.8)
    straight, broken = tmp_path / "s", tmp_path / "b"
    train_run(tiny, SMALL, r, 2, straight)
    train_run(tiny, SMALL, r, 2, broken, stop_epoch=1)
    train_run(tiny, SMALL, r, 2, broken)
    assert without_times(history(broken)) == without_times(history(straight))


def test_ema_configuration_and_old_keys() -> None:
    assert "ema_decay" not in rc.recipe_dict(Recipe()) and rc.recipe_dict(Recipe(ema_decay=0.999))["ema_decay"] == 0.999
    for bad in (0.0, 1.0, 1.5, True):
        with pytest.raises(ValueError):
            Recipe(ema_decay=bad)
    from training.recipe_capacity_study import sweep as sw
    keys = {f: {a.key for a in sw.load_stage(sw.STUDY_DIR / "configs" / f).arms}
            for f in ("stage2_check.yaml", "stage3_s42.yaml", "stage3_checks.yaml", "stage3_depth_width.yaml")}
    assert "84f0a07420fa" in keys["stage2_check.yaml"] and "84f0a07420fa" in keys["stage3_s42.yaml"]
    assert "ad77dd7328da" in keys["stage3_checks.yaml"] and "904f9cf8776b" in keys["stage3_depth_width.yaml"]
