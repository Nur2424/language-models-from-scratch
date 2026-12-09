"""Tests for ``training/recipe_capacity_study/stage2.py`` (``STAGE2_SPEC.md`` §1 and §3)."""
from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from training.recipe_capacity_study import stage2 as s2
from training.recipe_capacity_study import sweep as sw


# ------------------------------------------------------------------ §1 epoch budget
def test_budget_with_the_floor() -> None:
    a = [2.5, 2.2, 2.1, 2.0505, 2.05, 2.0502]
    b = [2.5, 2.2, 2.1, 2.0507, 2.0502, 2.0504]
    out = s2.epoch_budget([a, b], cap=10)
    assert out["e_min"] == 5 and out["epsilon"] == s2.FLOOR and not out["epsilon_from_se"]
    assert out["E"] == 4                                  # epoch 4's mean 2.0506 is within 0.001 of 2.0501
    assert not out["still_improving_at_cap"] and not out["review_needed"] and not out["complete"]


def test_budget_with_an_se_margin_is_flagged() -> None:
    a = [2.5, 2.10, 2.045, 2.05]
    b = [2.5, 2.10, 2.045, 2.03]                          # SE at the minimum (epoch 4) = 0.01 > floor
    out = s2.epoch_budget([a, b], cap=4)
    assert out["e_min"] == 4 and out["se_at_min"] == pytest.approx(0.01)
    # threshold 2.04 + 0.01 = 2.05: epoch 3 (2.045) qualifies; with the floor alone E would be 4
    assert out["epsilon_from_se"] and out["E"] == 3
    assert out["review_needed"]


def test_budget_still_improving_at_the_cap() -> None:
    curve = [2.5, 2.3, 2.2, 2.15, 2.1]
    out = s2.epoch_budget([curve, curve], cap=5)
    assert out["E"] == 5 and out["still_improving_at_cap"] and out["review_needed"] and out["complete"]


# ------------------------------------------------------------------ §3 selection
def make_run(folder: Path, values: list[float], status: str | None = "completed") -> Path:
    folder.mkdir(parents=True)
    rows = [{"epoch": 0, "selection_nll": 3.3}] + [{"epoch": e + 1, "selection_nll": v} for e, v in enumerate(values)]
    (folder / "history.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    if status:
        (folder / "status.json").write_text(json.dumps({"status": status}))
    return folder


def config(lr=1e-3, schedule="constant", dropout=0.0, wd=0.0, batch=32, optimizer="adamw") -> dict:
    return {"model": {"dropout": dropout}, "recipe": {"lr": lr, "schedule": schedule, "weight_decay": wd,
                                                     "batch_size": batch, "optimizer": optimizer}}


def arm(tmp: Path, name: str, cfg: dict, per_seed: list[list[float]], status="completed"):
    return (name, cfg, [make_run(tmp / name / f"s{i}", v, status) for i, v in enumerate(per_seed)])


def test_selection_prefers_the_simpler_arm_in_a_near_tie(tmp_path) -> None:
    cosine = arm(tmp_path, "cosine", config(2e-3, "warmup_cosine"), [[2.10, 2.030], [2.10, 2.032]])
    const = arm(tmp_path, "const", config(2e-3, "constant"), [[2.10, 2.032], [2.10, 2.033]])
    far = arm(tmp_path, "far", config(1e-3), [[2.10, 2.06], [2.10, 2.07]])
    out = s2.select([cosine, const, far])
    assert out["lowest"] == "cosine" and set(out["near_tie"]) == {"cosine", "const"}
    assert out["winner"] == "const" and out["winner_score"] == pytest.approx(2.0325)


def test_selection_takes_the_lowest_outside_the_margin(tmp_path) -> None:
    cosine = arm(tmp_path, "cosine", config(2e-3, "warmup_cosine"), [[2.02], [2.022]])
    const = arm(tmp_path, "const", config(2e-3), [[2.03], [2.03]])
    assert s2.select([cosine, const])["winner"] == "cosine"


def test_failed_runs_and_references(tmp_path) -> None:
    failed = arm(tmp_path, "failed", config(8e-3), [[2.0], [2.0]], status="failed_diverged")
    ok = arm(tmp_path, "ok", config(1e-3), [[2.05], [2.06]])
    sgd = arm(tmp_path, "sgd", config(0.1, optimizer="sgd"), [[1.9], [1.9]])
    out = s2.select([failed, ok], [sgd])
    scores = {r["arm"]: r for r in out["ranking"]}
    assert math.isinf(scores["failed"]["score"]) and not scores["sgd"]["eligible"]
    assert out["winner"] == "ok"                          # the reference is shown, never chosen
    assert [r["arm"] for r in out["ranking"]][0] == "sgd"


def test_simplicity_order() -> None:
    keys = [s2.simplicity(c) for c in (config(schedule="warmup_cosine"), config(dropout=0.1), config(wd=0.1),
                                       config(batch=64), config(lr=2e-3), config(lr=1e-3))]
    assert sorted(keys) == list(reversed(keys))


def test_pilot_file() -> None:
    stage = sw.load_stage(s2.PILOT_FILE)
    a = stage.arms[0]
    assert stage.budget == "stage2" and stage.view == "search" and stage.seeds == (200, 201)
    assert (a.model.d_model, a.model.num_layers, a.model.num_heads, a.model.dropout) == (42, 1, 3, 0.1)
    assert (a.recipe.optimizer, a.recipe.lr, a.recipe.schedule, a.recipe.weight_decay, a.recipe.epochs) == \
        ("adamw", 0.003, "constant", 0.01, 80)
