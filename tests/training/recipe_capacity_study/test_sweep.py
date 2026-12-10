"""Tests for ``training/recipe_capacity_study/sweep.py`` and ``run_lock.py`` (Stage 0 specification §6, §7)."""
from __future__ import annotations

import json
import random
import textwrap
from pathlib import Path

import pytest
import yaml

from training.recipe_capacity_study import sweep as sw
from training.recipe_capacity_study.run_lock import StudyLocked, study_lock
from training.recipe_capacity_study.splits import MAX_LEN, StudyData
from utils.data import make_next_token_sequences
from utils.vocabulary import Vocabulary

TINY_MODEL = {"d_model": 12, "num_layers": 1, "num_heads": 3}


@pytest.fixture(scope="module")
def tiny() -> StudyData:
    rng = random.Random(0)

    def names(n):
        return tuple("".join(rng.choice("abcdefghijklmnopqrstuvwxyz") for _ in range(rng.randint(2, 9)))
                     for _ in range(n))

    vocab = Vocabulary.from_names(["abcdefghijklmnopqrstuvwxyz"])
    train, sel = names(64), names(20)
    return StudyData(view="search", selection_name="inner_val", vocab=vocab, train_names=train, selection_names=sel,
                     train=make_next_token_sequences(list(train), vocab, max_len=MAX_LEN),
                     selection=make_next_token_sequences(list(sel), vocab, max_len=MAX_LEN))


def write_stage(tmp: Path, text: str) -> Path:
    path = tmp / "stage.yaml"
    path.write_text(textwrap.dedent(text))
    return path


def write_budget(tmp: Path, share: float, total: float) -> Path:
    path = tmp / "budget.yaml"
    path.write_text(yaml.safe_dump({"total_cpu_hours": total, "stages": {"stage2": share, "stage3": 0.0}}))
    return path


STAGE = """\
    stage: test_stage
    budget: stage2
    view: search
    seeds: [200, 201]
    base:
      model: {d_model: 12, num_layers: 1, num_heads: 3}
      recipe: {optimizer: adamw, epochs: 2, batch_size: 16}
    grid:
      recipe.lr: [0.003, 0.01, 0.03]
    rungs:
      fractions: [0.5, 1.0]
      keep: [1]
"""


# ------------------------------------------------------------------ declarations
def test_arms_expand_and_hash(tmp_path) -> None:
    stage = sw.load_stage(write_stage(tmp_path, STAGE))
    assert [a.recipe.lr for a in stage.arms] == [0.003, 0.01, 0.03]
    assert all(a.model.d_model == 12 and a.recipe.epochs == 2 for a in stage.arms)
    assert len({a.key for a in stage.arms}) == 3 and all(len(a.key) == 12 for a in stage.arms)
    assert sw.load_stage(write_stage(tmp_path, STAGE)).arms[0].key == stage.arms[0].key     # stable
    grid = sw.expand_arms({"model": TINY_MODEL, "recipe": {}},
                          {"recipe.lr": [1e-3, 2e-3], "model.dropout": [0.0, 0.1, 0.2]}, None)
    assert len(grid) == 6
    explicit = sw.expand_arms({"model": TINY_MODEL}, None, [{"recipe": {"lr": 0.01}}, {"model": {"dropout": 0.1}}])
    assert explicit[0].recipe.lr == 0.01 and explicit[1].model.dropout == 0.1 and explicit[1].model.d_model == 12


def test_declaration_errors(tmp_path) -> None:
    bad = [STAGE.replace("view: search", "view: test"),
           STAGE.replace("seeds: [200, 201]", "seeds: [200, 200]"),
           STAGE.replace("recipe.lr", "lr"),
           STAGE.replace("recipe.lr", "recipe.learning_rate"),
           STAGE.replace("fractions: [0.5, 1.0]", "fractions: [0.5, 0.9]"),
           STAGE.replace("keep: [1]", "keep: [1, 1]"),
           STAGE.replace("keep: [1]", "keep: [1.5]"),
           STAGE + "    extra: 1\n",
           STAGE.replace("grid:\n      recipe.lr: [0.003, 0.01, 0.03]", "grid:\n      recipe.lr: [0.003, 0.003]")]
    for text in bad:
        with pytest.raises(ValueError):
            sw.load_stage(write_stage(tmp_path, text))


def test_rungs_and_keep() -> None:
    assert sw.rung_epochs(48, (0.25, 0.5, 1.0)) == [12, 24, 48]
    assert sw.rung_epochs(30, None) == [30]
    assert sw.rung_epochs(3, (0.25, 0.5, 1.0)) == [1, 2, 3]
    assert sw.rung_epochs(1, (0.25, 0.5, 1.0)) == [1]
    assert sw.number_kept(18, 1 / 3) == 6 and sw.number_kept(6, 2) == 2 and sw.number_kept(1, 2) == 1
    assert sw.number_kept(4, 1 / 3) == 2


def test_budget_file_of_the_study() -> None:
    b = sw.load_budget()
    assert b["total"] == 45.0 and sum(b["shares"].values()) == pytest.approx(31.31)
    assert b["reserve"] == pytest.approx(13.69)                    # after the declared Stage 3–6 changes
    assert b["shares"]["stage3"] == 10.4 and b["shares"]["stage4"] == 7.2
    assert set(b["shares"]) == {f"stage{i}" for i in range(8)}


# ------------------------------------------------------------------ running (in this process)
def test_successive_halving_end_to_end(tiny, tmp_path) -> None:
    stage = sw.load_stage(write_stage(tmp_path, STAGE))
    root, budget = tmp_path / "results", write_budget(tmp_path, 1.0, 2.0)
    summary = sw.run_stage(stage, workers=0, root=root, budget_file=budget, data=tiny)
    first, last = summary["rungs"]
    assert [r["epoch"] for r in first] == [1, 1, 1] and len(last) == 1 and last[0]["epoch"] == 2
    winner = first[0]["arm"]                                       # best after rung 1 is promoted
    assert summary["winner"] == winner == last[0]["arm"]
    assert [r["mean_best_selection_nll"] for r in first] == sorted(r["mean_best_selection_nll"] for r in first)
    for arm in stage.arms:
        for seed in stage.seeds:
            folder = sw.run_dir(stage, arm, seed, root)
            epochs = [json.loads(l)["epoch"] for l in (folder / "history.jsonl").read_text().splitlines()]
            if arm.key == winner:
                assert epochs == [0, 1, 2] and json.loads((folder / "status.json").read_text())["status"] == "completed"
            else:
                assert epochs == [0, 1] and not (folder / "status.json").exists()
    assert json.loads((root / "test_stage" / "summary.json").read_text()) == summary
    ledger = json.loads((root / "ledger.json").read_text())
    assert ledger["used_cpu_hours"]["stage2"] > 0 and ledger["reserve_used_cpu_hours"] == 0
    # running again changes nothing: every run is finished or past its rung
    stamps = {p: p.stat().st_mtime_ns for p in root.rglob("history.jsonl")}
    again = sw.run_stage(stage, workers=0, root=root, budget_file=budget, data=tiny)
    assert again["winner"] == winner and {p: p.stat().st_mtime_ns for p in root.rglob("history.jsonl")} == stamps


def test_budget_is_enforced_and_reserve_recorded(tiny, tmp_path) -> None:
    stage = sw.load_stage(write_stage(tmp_path, STAGE))
    root = tmp_path / "results"
    exhausted = write_budget(tmp_path, 1e-12, 1e-12)               # no share, no reserve
    with pytest.raises(sw.BudgetExhausted):
        sw.run_stage(stage, workers=0, root=root, budget_file=exhausted, data=tiny)
    # exactly one run started before the share was found to be used
    started = [p for p in root.rglob("history.jsonl")]
    assert len(started) == 1
    with pytest.raises(sw.BudgetExhausted):                        # a reason does not help without reserve
        sw.run_stage(stage, workers=0, root=root, budget_file=exhausted, data=tiny, reserve_reason="test")
    with_reserve = write_budget(tmp_path, 1e-12, 1.0)
    with pytest.raises(sw.BudgetExhausted):                        # the reserve needs a stated reason
        sw.run_stage(stage, workers=0, root=root, budget_file=with_reserve, data=tiny)
    summary = sw.run_stage(stage, workers=0, root=root, budget_file=with_reserve, data=tiny,
                           reserve_reason="pilot overran")
    assert summary["complete"]
    ledger = json.loads((root / "ledger.json").read_text())
    assert ledger["reserve_used_cpu_hours"] > 0
    assert ledger["reserve_uses"] == [{"stage": "test_stage", "budget": "stage2", "reason": "pilot overran"}]


def test_changed_declaration_is_refused(tiny, tmp_path) -> None:
    root, budget = tmp_path / "results", write_budget(tmp_path, 1.0, 2.0)
    sw.run_stage(sw.load_stage(write_stage(tmp_path, STAGE)), workers=0, root=root, budget_file=budget, data=tiny)
    changed = sw.load_stage(write_stage(tmp_path, STAGE.replace("seeds: [200, 201]", "seeds: [200, 202]")))
    with pytest.raises(ValueError):
        sw.run_stage(changed, workers=0, root=root, budget_file=budget, data=tiny)


def test_lock_is_exclusive(tiny, tmp_path) -> None:
    root, budget = tmp_path / "results", write_budget(tmp_path, 1.0, 2.0)
    stage = sw.load_stage(write_stage(tmp_path, STAGE))
    with study_lock(root):
        with pytest.raises(StudyLocked):
            sw.run_stage(stage, workers=0, root=root, budget_file=budget, data=tiny)
        with pytest.raises(StudyLocked):
            with study_lock(root):
                pass
    assert not (root / ".runner.lock").exists()


def test_killed_run_resumes(tiny, tmp_path) -> None:
    """A run interrupted after one epoch (its rung or a crash) is resumed, not restarted."""
    root, budget = tmp_path / "results", write_budget(tmp_path, 1.0, 2.0)
    one = STAGE.replace("grid:\n      recipe.lr: [0.003, 0.01, 0.03]\n    rungs:\n      fractions: [0.5, 1.0]\n"
                        "      keep: [1]\n", "")
    stage = sw.load_stage(write_stage(tmp_path, one))
    arm = stage.arms[0]
    from training.recipe_capacity_study.recipe import train_run
    from models.attention.transformer_v2 import TransformerV2Config
    folder = sw.run_dir(stage, arm, 200, root)
    train_run(tiny, arm.model, arm.recipe, 200, folder, stop_epoch=1)
    first = (folder / "history.jsonl").read_text().splitlines()[:2]
    sw.run_stage(stage, workers=0, root=root, budget_file=budget, data=tiny)
    rows = (folder / "history.jsonl").read_text().splitlines()
    assert rows[:2] == first and len(rows) == 3


# ------------------------------------------------------------------ running (worker processes)
def test_parallel_workers_match_a_single_process(tmp_path) -> None:
    """Two spawned single-thread workers on the real search view give the same records as the
    in-process runner (one epoch of a tiny model)."""
    text = STAGE.replace("epochs: 2", "epochs: 1").replace("seeds: [200, 201]", "seeds: [200]")
    text = text.replace("rungs:\n      fractions: [0.5, 1.0]\n      keep: [1]\n", "")
    stage = sw.load_stage(write_stage(tmp_path, text))
    budget = write_budget(tmp_path, 1.0, 2.0)
    a = sw.run_stage(stage, workers=2, root=tmp_path / "a", budget_file=budget)
    import torch
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        b = sw.run_stage(stage, workers=0, root=tmp_path / "b", budget_file=budget)
    finally:
        torch.set_num_threads(threads)
    assert a["rungs"] == b["rungs"]
    for arm in stage.arms:
        ra = json.loads((sw.run_dir(stage, arm, 200, tmp_path / "a") / "history.jsonl").read_text().splitlines()[-1])
        rb = json.loads((sw.run_dir(stage, arm, 200, tmp_path / "b") / "history.jsonl").read_text().splitlines()[-1])
        assert ra["param_sha256"] == rb["param_sha256"]


def test_timing_report(tiny, tmp_path) -> None:
    root, budget = tmp_path / "results", write_budget(tmp_path, 1.0, 2.0)
    stage = sw.load_stage(write_stage(tmp_path, STAGE))
    sw.run_stage(stage, workers=0, root=root, budget_file=budget, data=tiny)
    rows = sw.timing(stage, root)
    assert [r["arm"] for r in rows] == [a.key for a in stage.arms]
    assert all(r["parameters"] == 2_424 and r["cpu_seconds_per_epoch"] > 0 for r in rows)
    assert sorted(r["epochs"] for r in rows) == [2, 2, 4]          # losers: 1 epoch × 2 seeds; winner: 2 × 2


def test_study_stage_files_are_valid() -> None:
    for path in sorted((sw.STUDY_DIR / "configs").glob("stage*.yaml")):
        stage = sw.load_stage(path)
        assert stage.budget in sw.load_budget()["shares"]
    timing = sw.load_stage(sw.STUDY_DIR / "configs" / "stage0_timing.yaml")
    from models.attention.transformer_v2 import parameter_count
    assert sorted(parameter_count(a.model) for a in timing.arms) == \
        [23_604, 122_570, 470_498, 480_340, 480_830, 954_380]
    assert all(a.model.d_k == 14 for a in timing.arms)
