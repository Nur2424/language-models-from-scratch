"""Tests for ``training/recipe_capacity_study/stage4.py`` (``STAGE4_SPEC.md`` §4)."""
from __future__ import annotations

import math

import pytest

from models.attention.transformer_v2 import parameter_count
from training.recipe_capacity_study import stage4 as s4
from training.recipe_capacity_study import sweep as sw


def arms(base, bundle, no_norm, no_ffn, no_pos, h2, h10, ema_shift=-0.004):
    def a(raw, ema=True):
        return {"raw": raw, "ema": [x + ema_shift for x in raw] if ema else None, "model": {}}
    return {"base": a(base, ema=False), "norm+ffn+positions": a(bundle), "ffn+positions": a(no_norm),
            "norm+positions": a(no_ffn), "norm+ffn": a(no_pos), "2 heads": a(h2), "10 heads": a(h10)}


def test_paired_difference() -> None:
    r = s4.paired([1.0, 2.0], [0.5, 1.0])
    assert r["mean"] == pytest.approx(0.75) and r["se"] == pytest.approx(0.25) and r["margin"] == pytest.approx(0.5)


def test_rules() -> None:
    out = s4.decide(arms(base=[1.950, 1.955], bundle=[1.945, 1.948],
                         no_norm=[1.9452, 1.9483],      # removing RMSNorm changes nothing → dropped
                         no_ffn=[1.955, 1.958],         # removing SwiGLU hurts by 0.010 → kept
                         no_pos=[1.952, 1.954],         # removing RoPE hurts by 0.0065, SE 0.0005 → kept
                         h2=[1.960, 1.966], h10=[1.940, 1.944]))
    assert out["complete"]
    assert not out["removal"]["norm"]["kept"] and out["removal"]["ffn"]["kept"] and out["removal"]["positions"]["kept"]
    assert out["carried_forward"] == "ffn+positions" and out["carried_forward_measured"]
    assert not out["heads_vs_base"]["2 heads"]["adopted"] and out["heads_vs_base"]["10 heads"]["adopted"]
    assert out["ema"]["runs"] == 12 and out["ema"]["mean"] == pytest.approx(-0.004)
    assert out["ema"]["se"] == pytest.approx(0.0, abs=1e-12) and out["ema"]["adopted"]


def test_nothing_kept_carries_the_base() -> None:
    same = [1.95, 1.951]
    out = s4.decide(arms(same, same, same, same, same, same, same, ema_shift=0.001))
    assert out["carried_forward"] == "base" and out["carried_forward_measured"] and not out["ema"]["adopted"]


def test_incomplete() -> None:
    a = arms([1.95, 1.95], *([[1.95, 1.95]] * 6))
    a["2 heads"]["raw"] = None
    assert s4.decide(a)["complete"] is False


def test_stage4_file() -> None:
    stage = sw.load_stage(s4.STAGE_FILE)
    assert stage.budget == "stage4" and stage.seeds == (200, 201) and len(stage.arms) == 6
    labels = [s4._label(a.as_dict()["model"]) for a in stage.arms]
    assert labels == ["norm+ffn+positions", "ffn+positions", "norm+positions", "norm+ffn", "2 heads", "10 heads"]
    for a in stage.arms:
        assert (a.model.num_layers, a.model.d_model, a.model.dropout) == (8, 70, 0.1)
        assert (a.recipe.lr, a.recipe.weight_decay, a.recipe.batch_size, a.recipe.ema_decay) == (0.002, 0.1, 64, 0.999)
    assert parameter_count(stage.arms[0].model) == 476_280
    base = sw.load_stage(sw.STUDY_DIR / "configs" / "stage3_checks.yaml")
    assert s4.BASE[1] in {a.key for a in base.arms}


def test_amended_choice() -> None:
    out = s4.choose_between([1.933, 1.934], [1.926, 1.927])
    assert out["chosen"] == "bundle" and out["difference_bundle_minus_base"] == pytest.approx(-0.007)
    near = s4.choose_between([1.9270, 1.9272], [1.9261, 1.9262])        # 0.001 apart: the base is kept
    assert near["lower"] == "bundle" and near["chosen"] == "base"
    assert s4.choose_between([1.920, 1.921], [1.926, 1.927])["chosen"] == "base"


def test_base_ema_file_is_stage3_base_plus_ema() -> None:
    check = sw.load_stage(s4.BASE_EMA_FILE).arms[0].as_dict()
    stage3 = next(a for a in sw.load_stage(sw.STUDY_DIR / "configs" / "stage3_checks.yaml").arms if a.key == s4.BASE[1])
    expected = stage3.as_dict()
    expected["recipe"]["ema_decay"] = 0.999
    assert check == expected
