"""Tests for Stage 7 (``STAGE7_SPEC.md``): the attribution arms and paths, the breakdowns and samples."""
from __future__ import annotations

import json
import random

import pytest
import torch

from models.attention.transformer_v2 import TransformerV2Config, TransformerV2LanguageModel
from training.recipe_capacity_study import stage6 as s6
from training.recipe_capacity_study import stage7 as s7
from training.recipe_capacity_study import sweep as sw
from training.recipe_capacity_study.splits import load_study_data
from utils.reproducibility import make_generator

CONFIGS = sw.STUDY_DIR / "configs"


def test_stage7_arms() -> None:
    stage = sw.load_stage(CONFIGS / "stage7.yaml")
    assert stage.view == "confirmation" and stage.seeds == (0, 1, 2) and stage.budget == "stage7"
    a1, a2, a3 = (a.as_dict() for a in stage.arms)
    # A1: Stage 3's 8 × 70 with weight decay 0.1 (stage3_checks:ad77dd7328da), EMA added (= Stage 4's base check)
    assert stage.arms[0].key == "006c4a307378"
    no_ema = json.loads(json.dumps(a1))
    del no_ema["recipe"]["ema_decay"]
    checks = {a.key: a.as_dict() for a in sw.load_stage(CONFIGS / "stage3_checks.yaml").arms}
    assert checks["ad77dd7328da"] == no_ema
    f2, f1 = (a.as_dict() for a in sw.load_stage(CONFIGS / "stage6.yaml").arms)
    # A2 differs from F1 only in the architecture
    assert a2["recipe"] == f1["recipe"]
    assert {k for k in a2["model"] if a2["model"][k] != f1["model"][k]} == {"norm", "ffn", "positions"}
    # A3 differs from F2 only in the recipe (dropout counts as recipe), which is the baseline's (Stage 1d)
    assert {k for k in a3["model"] if a3["model"][k] != f2["model"][k]} == {"dropout"} and a3["model"]["dropout"] == 0.0
    baseline = sw.load_stage(CONFIGS / "stage1d_100.yaml").arms[0].as_dict()["recipe"]
    assert {**baseline, "ema_decay": 0.999} == a3["recipe"]


def _fake(tmp_path, a3_status="completed"):
    """Run records for stage6 (F1, F2) and stage7 (A1–A3) and B's published metadata."""
    root, pub = tmp_path / "results", tmp_path / "published"
    rng = random.Random(0)
    scores = {}
    def write(stage, key, arm, label, raw, ema, status="completed"):
        for s in range(10 if stage == "stage6" else 3):
            run = root / stage / key / f"seed_{s}"
            run.mkdir(parents=True)
            r, e = raw + rng.gauss(0, 0.002), ema + rng.gauss(0, 0.002)
            scores.setdefault(label, []).append((r, e))
            (run / "status.json").write_text(json.dumps({"status": status, "best_selection_nll": r,
                                                         "best_ema_selection_nll": e}))
    stage6 = {"f2": {"model": {"num_layers": 8, "d_model": 70}}, "f1": {"model": {"num_layers": 1, "d_model": 42}}}
    stage7 = {"a1": {"model": {"num_layers": 8, "norm": "layernorm"}, "recipe": {"optimizer": "adamw"}},
              "a2": {"model": {"num_layers": 1, "norm": "rmsnorm"}, "recipe": {"optimizer": "adamw"}},
              "a3": {"model": {"num_layers": 8, "norm": "rmsnorm"}, "recipe": {"optimizer": "sgd"}}}
    for stage, arms in (("stage6", stage6), ("stage7", stage7)):
        (root / stage).mkdir(parents=True)
        (root / stage / "stage.json").write_text(json.dumps({"arms": arms, "budget": stage}))
    write("stage6", "f2", None, "F2", 1.955, 1.929)
    write("stage6", "f1", None, "F1", 2.022, 2.021)
    write("stage7", "a1", None, "A1", 1.952, 1.938)
    write("stage7", "a2", None, "A2", 2.020, 2.019)
    write("stage7", "a3", None, "A3", 2.10, 2.09, status=a3_status)
    for s in range(3):
        d = pub / "final" / "gpt2_style" / f"seed_{s}"
        d.mkdir(parents=True)
        (d / "metadata.json").write_text(json.dumps({"best_dev_nll": 2.031 + 0.001 * s}))
    return root, pub, scores


def test_attribution_paths(tmp_path) -> None:
    root, pub, sc = _fake(tmp_path)
    out = s7.attribution(root, pub)
    fwd = out["forward"]
    assert sum(fwd[p]["mean"] for p in ("recipe", "size", "architecture", "EMA")) == pytest.approx(out["total"]["mean"])
    assert out["total"]["mean"] == pytest.approx(statistics_mean([2.031, 2.032, 2.033]) - statistics_mean([e for _, e in sc["F2"][:3]]))
    assert fwd["EMA"]["mean"] == pytest.approx(out["reverse"]["EMA"]["mean"])            # the same two points
    assert out["reverse"]["recipe"]["mean"] == pytest.approx(
        statistics_mean([e for _, e in sc["A3"]]) - statistics_mean([e for _, e in sc["F2"][:3]]))
    assert out["reverse"]["architecture"]["per_seed"] == pytest.approx(
        [a[1] - f[1] for a, f in zip(sc["A1"], sc["F2"][:3])])


def test_a_diverged_run_is_reported_not_scored(tmp_path) -> None:
    root, pub, _ = _fake(tmp_path, a3_status="failed_diverged")
    out = s7.attribution(root, pub)
    assert out["reverse"]["recipe"]["mean"] is None and out["path_difference"]["recipe"] is None
    assert out["forward"]["recipe"]["mean"] is not None


def statistics_mean(v):
    return sum(v) / len(v)


def test_paired_groups_partition() -> None:
    g = torch.Generator().manual_seed(0)
    a, b = torch.rand(4, 500, generator=g, dtype=torch.float64), torch.rand(4, 500, generator=g, dtype=torch.float64)
    names = torch.arange(500) // 5
    pos = torch.arange(500) % 5
    groups = {str(i): pos == i for i in range(5)}
    out = s7.paired_groups(a, b, names, groups)
    allg = s7.paired_groups(a, b, names, {"all": torch.ones(500, dtype=torch.bool)})["all"]
    assert sum(v["targets"] for v in out.values()) == 500
    assert sum(v["mean"] * v["targets"] for v in out.values()) / 500 == pytest.approx(allg["mean"])
    assert allg["mean"] == pytest.approx(float((a - b).mean()))
    assert allg["se_name"] > 0 and allg["names"] == 100


def test_dev_targets_and_frequency_order() -> None:
    data = load_study_data("confirmation")
    t = s7.dev_targets(data)
    assert len(t["rows"]) == data.selection.num_targets
    assert int((t["positions"] == 0).sum()) == len(data.selection_names)          # one first target per name
    labels, d = s7.frequency_labels(data)
    assert torch.equal(d["dev_targets"], data.selection.targets[data.selection.mask])
    assert len(labels) == data.selection.num_targets and "unseen" in set(labels)


def test_test_by_length_reproduces_stage6(tmp_path) -> None:
    rng = random.Random(3)
    chars = [rng.randint(3, 13) for _ in range(200)]
    per_name = {arm: [[c * rng.uniform(1.8, 2.2) for c in chars] for _ in range(10)] for arm in ("B", "F2")}
    (tmp_path / s6.OUT).mkdir()
    (tmp_path / s6.OUT / "test_result.json").write_text(json.dumps({"name_chars": chars, "per_name": per_name}))
    out = s7.test_by_length(tmp_path)
    assert sum(v["names"] for v in out["by_length"].values()) == 200
    for arm in ("B", "F2"):
        total = sum(v[arm] * sum(c for c in chars if min(c - 1, s7.LENGTH_POOL) == (int(k[:-1]) if k.endswith("+") else int(k)))
                    for k, v in out["by_length"].items())
        assert total / sum(chars) == pytest.approx(out["overall"][arm])


def test_sampling_is_reproducible() -> None:
    data = load_study_data("confirmation")
    m = TransformerV2LanguageModel(data.vocab, TransformerV2Config(d_model=12, num_layers=1, num_heads=3),
                                   generator=make_generator(0)).eval()
    one = [d.text for d in m.generate(50, generator=make_generator(s7.SAMPLE_SEED))]
    two = [d.text for d in m.generate(50, generator=make_generator(s7.SAMPLE_SEED))]
    assert one == two and all(set(n) <= set("abcdefghijklmnopqrstuvwxyz") for n in one)
