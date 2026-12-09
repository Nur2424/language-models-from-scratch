"""Tests for Stage 1 (``STAGE1_SPEC.md``): the nested data subsets, ``train_fraction`` in the sweep
runner, the Kneser-Ney curve and the ensemble curve."""
from __future__ import annotations

import json
import random
from collections import Counter

import pytest
import torch

from models.attention.transformer_v2 import TransformerV2Config, TransformerV2LanguageModel
from training.recipe_capacity_study import stage1 as s1
from training.recipe_capacity_study import sweep as sw
from training.recipe_capacity_study.evaluation import evaluate, evaluate_ensemble
from training.recipe_capacity_study.splits import load_study_data, nested_subset
from utils.data import make_next_token_sequences
from utils.reproducibility import make_generator
from utils.vocabulary import Vocabulary


@pytest.fixture(scope="module")
def vocab() -> Vocabulary:
    return Vocabulary.from_names(["abcdefghijklmnopqrstuvwxyz"])


def names(n: int, seed: int, alphabet: str = "abcdefgh") -> list[str]:
    rng = random.Random(seed)
    return ["".join(rng.choice(alphabet) for _ in range(rng.randint(2, 8))) for _ in range(n)]


# ------------------------------------------------------------------ nested subsets (1d)
def test_nested_subsets() -> None:
    base = tuple(names(400, 0, "abc")) + ("abc", "abc", "abc")           # repeated names stay together
    quarter, half = nested_subset(base, 0.25), nested_subset(base, 0.5)
    assert set(quarter) <= set(half) <= set(base) and nested_subset(base, 1.0) == base
    counts = Counter(base)
    for subset in (quarter, half):
        assert all(Counter(subset)[n] == counts[n] for n in set(subset))   # every copy or none
        assert [n for n in base if n in set(subset)] == list(subset)       # original order kept
    assert len(set(half)) == round(0.5 * len(set(base)))
    with pytest.raises(ValueError):
        nested_subset(base, 0.0)


def test_search_view_fractions() -> None:
    full, quarter = load_study_data("search"), load_study_data("search", 0.25)
    assert quarter.selection_names == full.selection_names and set(quarter.train_names) <= set(full.train_names)
    assert quarter.fingerprint()["train_fraction"] == 0.25 and "train_fraction" not in full.fingerprint()
    assert len(quarter.train_names) == 5_764 and len(load_study_data("search", 0.5).train_names) == 11_518


def test_stage1d_files() -> None:
    updates = []
    for file, fraction in zip(s1.DATA_SIZE_FILES, (0.25, 0.5, 1.0)):
        stage = sw.load_stage(sw.STUDY_DIR / "configs" / file)
        arm = stage.arms[0]
        assert stage.train_fraction == fraction and stage.budget == "stage1" and stage.view == "search"
        assert arm.model == TransformerV2Config() and arm.recipe.optimizer == "sgd" and arm.recipe.clip_norm is None
        n = len(load_study_data("search", fraction).train_names)
        updates.append(arm.recipe.epochs * -(-n // 32))
    assert max(updates) / min(updates) < 1.01                            # equal numbers of updates, within 1%


def test_train_fraction_reaches_the_runs(tmp_path) -> None:
    text = (sw.STUDY_DIR / "configs" / "stage1d_25.yaml").read_text()
    text = text.replace("epochs: 192", "epochs: 1").replace("seeds: [200, 201]", "seeds: [200]")
    text = text.replace("d_model: 42, num_layers: 1, num_heads: 3", "d_model: 12, num_layers: 1, num_heads: 3")
    path = tmp_path / "s.yaml"
    path.write_text(text)
    stage = sw.load_stage(path)
    budget = tmp_path / "b.yaml"
    budget.write_text("total_cpu_hours: 1.0\nstages: {stage1: 1.0}\n")
    sw.run_stage(stage, workers=0, root=tmp_path / "r", budget_file=budget, data=load_study_data("search", 0.25))
    config = json.loads((sw.run_dir(stage, stage.arms[0], 200, tmp_path / "r") / "config.json").read_text())
    assert config["data"]["train_fraction"] == 0.25 and config["data"]["train_names"] == 5_764
    assert json.loads((tmp_path / "r" / stage.name / "stage.json").read_text())["train_fraction"] == 0.25


# ------------------------------------------------------------------ Kneser-Ney curve (1a)
def test_best_order_rule() -> None:
    assert s1.best_order({1: 2.8, 2: 2.4, 3: 2.1, 4: 2.0005, 5: 2.0}) == 4      # 4 is within 0.001 of 5
    assert s1.best_order({1: 2.8, 2: 2.4, 3: 2.1, 4: 2.01, 5: 2.0}) == 5
    assert s1.best_order({1: 2.0, 2: 2.0}) == 1


def test_kneser_ney_curve(vocab) -> None:
    out = s1.kneser_ney_curve(names(3000, 1), names(300, 2), vocab, orders=range(1, 4))
    assert [r["order"] for r in out["orders"]] == [1, 2, 3]
    nll = {r["order"]: r["nll"] for r in out["orders"]}
    assert out["gain_per_added_character"]["1->2"] == pytest.approx(nll[1] - nll[2])
    assert out["best_order"] == s1.best_order(nll)
    for r in out["orders"]:
        assert sum(r["by_position"]["count"]) == sum(len(x) + 1 for x in names(300, 2))
        assert 0.0 <= r["unseen_context_share"] <= 1.0


# ------------------------------------------------------------------ ensembles (1c)
def test_ensemble_curve_matches_the_evaluator(vocab) -> None:
    seqs = make_next_token_sequences(names(60, 3), vocab, max_len=16)
    models = [TransformerV2LanguageModel(vocab, TransformerV2Config(d_model=12, num_layers=1, num_heads=3),
                                         generator=make_generator(s)) for s in range(4)]
    with torch.no_grad():
        for i, m in enumerate(models):
            m.token_embedding.mul_(15 + 10 * i)
    per = [s1.target_log_probs(m, seqs) for m in models]
    logp, pos = torch.stack([p[0] for p in per]), per[0][1]
    out = s1.ensemble_curve(logp, pos, sizes=(1, 2, 4))
    singles = [evaluate(m, seqs)["nll"] for m in models]
    one = out["curve"][0]
    assert one["subsets"] == 4 and one["mean_nll"] == pytest.approx(sum(singles) / 4, rel=1e-12)
    assert one["min_nll"] == pytest.approx(min(singles), rel=1e-12)
    assert out["curve"][1]["subsets"] == 6 and out["curve"][2]["subsets"] == 1
    assert out["ensemble_nll"] == pytest.approx(evaluate_ensemble(models, seqs)["nll"], rel=1e-12)
    assert out["curve"][2]["mean_nll"] == pytest.approx(out["ensemble_nll"], rel=1e-12)
    assert out["gain"] == pytest.approx(out["mean_single_nll"] - out["ensemble_nll"], rel=1e-12)
    assert sum(out["ensemble_by_position"]["count"]) == seqs.num_targets
    assert sum(out["ensemble_by_position"]["sum"]) / seqs.num_targets == pytest.approx(out["ensemble_nll"], rel=1e-12)
    means = [r["mean_nll"] for r in out["curve"]]
    assert means == sorted(means, reverse=True)                          # larger ensembles are better on average


def test_offline_cpu_is_counted(tmp_path) -> None:
    budget = tmp_path / "b.yaml"
    budget.write_text("total_cpu_hours: 1.0\nstages: {stage1: 0.5}\n")
    s1._record(tmp_path, "stage1a_kneser_ney", 360.0, {"x": 1}, "kneser_ney.json")
    state = sw.ledger(sw._stage_budgets(tmp_path), tmp_path, budget)
    assert state["used_cpu_hours"]["stage1"] == pytest.approx(0.1)
