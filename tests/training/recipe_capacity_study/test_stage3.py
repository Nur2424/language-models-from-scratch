"""Tests for ``training/recipe_capacity_study/stage3.py`` (``STAGE3_SPEC.md``)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from training.recipe_capacity_study import stage2 as s2
from training.recipe_capacity_study import stage3 as s3
from training.recipe_capacity_study import sweep as sw

STAGE2_WINNER = "84f0a07420fa"          # stage2_check: AdamW 2e-3, dropout 0.1, batch 64, cosine


def config(lr=2e-3, dropout=0.1) -> dict:
    return {"model": {"dropout": dropout, "d_model": 42, "num_layers": 1, "num_heads": 3},
            "recipe": {"lr": lr, "schedule": "warmup_cosine", "weight_decay": 0.0, "batch_size": 64,
                       "optimizer": "adamw"}}


def run(folder: Path, best: float, train: float = 1.9, rows=None) -> Path:
    folder.mkdir(parents=True)
    rows = rows or [{"epoch": 0, "selection_nll": 3.3}, {"epoch": 1, "selection_nll": best}]
    (folder / "history.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (folder / "status.json").write_text(json.dumps({"status": "completed", "best_selection_nll": best,
                                                    "train_nll_at_best": train}))
    return folder


def test_preference_prefers_low_dropout_then_the_centre_rate() -> None:
    order = sorted([config(4e-3, 0.1), config(1e-3, 0.1), config(2e-3, 0.2), config(2e-3, 0.1)], key=s3.preference)
    assert [(c["recipe"]["lr"], c["model"]["dropout"]) for c in order] == \
        [(2e-3, 0.1), (1e-3, 0.1), (4e-3, 0.1), (2e-3, 0.2)]      # 1e-3 and 4e-3 tie on distance: lower first


def test_near_tie_no_longer_walks_to_the_smallest_rate(tmp_path) -> None:
    arms = [(f"lr{lr}", config(lr), [run(tmp_path / f"{lr}" / f"s{i}", v) for i, v in enumerate(vals)])
            for lr, vals in ((1e-3, (2.020, 2.021)), (2e-3, (2.0205, 2.0215)), (4e-3, (2.0215, 2.022)))]
    assert s2.select(arms)["winner"] == "lr0.001"                          # Stage 2's order
    assert s2.select(arms, preference=s3.preference)["winner"] == "lr0.002"  # Stage 3's order


def test_s42_file() -> None:
    stage = sw.load_stage(sw.STUDY_DIR / "configs" / "stage3_s42.yaml")
    assert stage.budget == "stage3" and stage.view == "search" and stage.seeds == (200, 201)
    assert len(stage.arms) == 9 and stage.fractions == (0.25, 0.5, 1.0) and stage.keep == (3, 2)
    assert sw.rung_epochs(60, stage.fractions) == [15, 30, 60]
    assert STAGE2_WINNER in {a.key for a in stage.arms}                    # the free determinism check
    assert all(a.recipe.batch_size == 64 and a.recipe.weight_decay == 0.0 and a.model.d_k == 14 for a in stage.arms)


def test_reproduce(tmp_path) -> None:
    rows = [{"epoch": 0, "selection_nll": 3.3, "cpu_seconds": 0.0},
            {"epoch": 1, "selection_nll": 2.5, "cpu_seconds": 1.0, "param_sha256": "x"}]
    run(tmp_path / "a" / "k" / "seed_200", 2.5, rows=rows)
    run(tmp_path / "b" / "k" / "seed_200", 2.5, rows=[dict(r, cpu_seconds=9.0) for r in rows] +
        [{"epoch": 2, "selection_nll": 2.4}])                              # further, other timings: still identical
    run(tmp_path / "a" / "only_a" / "seed_200", 2.6)
    out = s3.reproduce("a", "b", tmp_path)
    assert out["all_identical"] and len(out["runs"]) == 1 and out["runs"][0]["epochs_compared"] == 1
    bad = [dict(rows[0]), dict(rows[1], param_sha256="y")]
    run(tmp_path / "c" / "k" / "seed_200", 2.5, rows=bad)
    assert not s3.reproduce("a", "c", tmp_path)["all_identical"]


def test_capacity_row(tmp_path) -> None:
    root = tmp_path
    for i, (best, train) in enumerate(((2.010, 1.90), (2.014, 1.92))):
        run(root / "stage3_s42" / "k1" / f"seed_{200 + i}", best, train)
    sel = {"winner": "k1", "winner_config": {"model": {"d_model": 42, "num_layers": 1, "num_heads": 3,
                                                       "dropout": 0.1},
                                             "recipe": {"lr": 2e-3}}}
    (root / "stage3_s42" / "selection.json").write_text(json.dumps(sel))
    (root / "stage3_s42" / "summary.json").write_text(json.dumps({"cpu_hours": 0.5}))
    rows = s3.capacity(root)
    assert len(rows) == 1
    r = rows[0]
    assert r["parameters"] == 23_604 and r["best_inner_val_nll"] == pytest.approx(2.012)
    assert r["gap"] == pytest.approx(2.012 - 1.91) and r["cpu_hours"] == 0.5
    assert r["versus"]["kneser_ney_order_5"] == pytest.approx(2.012 - 2.0206)
