"""Stage 4 of the recipe and capacity study: architectural refinements (``STAGE4_SPEC.md``).

    python3 -m training.recipe_capacity_study.stage4 summary
    python3 -m training.recipe_capacity_study.stage4 choose      # §7: the configuration for Stage 6

Applies the decision rules of §4 to the runs of ``configs/stage4.yaml`` and the base runs from
Stage 3. Every comparison is paired by seed; its SE is the SE of the per-seed differences.
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path
from typing import Any

from training.recipe_capacity_study import sweep as sw
from utils.io import atomic_write_json, read_json

STAGE_FILE = sw.STUDY_DIR / "configs" / "stage4.yaml"
BASE = ("stage3_checks", "ad77dd7328da")
FLOOR = 0.003
COMPONENTS = {"norm": ("layernorm", "rmsnorm"), "ffn": ("gelu", "swiglu"), "positions": ("learned", "rope")}


def _status(folder: Path) -> dict[str, Any] | None:
    path = folder / "status.json"
    if not path.is_file():
        return None
    s = read_json(path)
    return s if s["status"] == "completed" else None


def paired(a: list[float], b: list[float]) -> dict[str, Any]:
    """Mean and SE of the per-seed differences a − b."""
    d = [x - y for x, y in zip(a, b)]
    se = statistics.stdev(d) / math.sqrt(len(d)) if len(d) > 1 else math.inf
    return {"mean": statistics.fmean(d), "se": se, "per_seed": d, "margin": max(FLOOR, 2 * se)}


def _label(model: dict[str, Any]) -> str:
    on = [k for k, (off, on_) in COMPONENTS.items() if model.get(k, off) == on_]
    if model.get("num_heads", 5) != 5:
        return f"{model['num_heads']} heads"
    return "+".join(on) if on else "base"


def collect(root: Path = sw.RESULTS, stage_file: Path = STAGE_FILE) -> dict[str, dict[str, Any]]:
    """label → {"raw": [per seed], "ema": [per seed or None], "model": config}"""
    stage = sw.load_stage(stage_file)
    arms: dict[str, dict[str, Any]] = {}
    base_dir = root / BASE[0] / BASE[1]
    raw = [_status(base_dir / f"seed_{s}") for s in stage.seeds]
    arms["base"] = {"raw": [r["best_selection_nll"] for r in raw] if all(raw) else None, "ema": None,
                    "model": read_json(root / BASE[0] / "stage.json")["arms"][BASE[1]]["model"]}
    for arm in stage.arms:
        sts = [_status(sw.run_dir(stage, arm, s, root)) for s in stage.seeds]
        done = all(sts)
        model = arm.as_dict()["model"]
        arms[_label(model)] = {"key": arm.key, "model": model,
                               "raw": [x["best_selection_nll"] for x in sts] if done else None,
                               "ema": [x.get("best_ema_selection_nll") for x in sts] if done else None}
    return arms


def decide(arms: dict[str, dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {"scores": {k: (None if v["raw"] is None else statistics.fmean(v["raw"]))
                                      for k, v in arms.items()}}
    bundle_label = "norm+ffn+positions"
    if any(v["raw"] is None for v in arms.values()):
        out["complete"] = False
        return out
    out["complete"] = True
    bundle = arms[bundle_label]["raw"]
    out["bundle_vs_base"] = paired(bundle, arms["base"]["raw"])
    kept, removal = [], {}
    for comp in COMPONENTS:
        without = "+".join(c for c in COMPONENTS if c != comp)
        r = paired(arms[without]["raw"], bundle)            # > 0: removing the component hurts
        r["kept"] = r["mean"] > r["margin"]
        removal[comp] = r
        if r["kept"]:
            kept.append(comp)
    out["removal"] = removal
    carried = "+".join(c for c in COMPONENTS if c in kept) or "base"
    out["carried_forward"] = carried
    out["carried_forward_measured"] = carried in arms
    heads = {}
    for h in ("2 heads", "10 heads"):
        r = paired(arms[h]["raw"], arms["base"]["raw"])     # < 0: better than 5 heads
        r["adopted"] = -r["mean"] > r["margin"]
        heads[h] = r
    out["heads_vs_base"] = heads
    diffs = [e - r for v in arms.values() if v["ema"] for e, r in zip(v["ema"], v["raw"])]
    se = statistics.stdev(diffs) / math.sqrt(len(diffs))
    out["ema"] = {"mean": statistics.fmean(diffs), "se": se, "runs": len(diffs), "margin": max(FLOOR, 2 * se),
                  "adopted": -statistics.fmean(diffs) > max(FLOOR, 2 * se)}
    return out


def summary(root: Path = sw.RESULTS) -> dict[str, Any]:
    out = decide(collect(root))
    if out.get("complete"):
        atomic_write_json(root / "stage4" / "decisions.json", out)
    out["stage4_cpu_hours"] = sw.write_ledger(root)["used_cpu_hours"].get("stage4")
    return out


# =================================================================== §7 amendment
BASE_EMA_FILE = sw.STUDY_DIR / "configs" / "stage4_base_ema.yaml"
NEAR_TIE = 0.002


def choose_between(base_ema: list[float], bundle_ema: list[float]) -> dict[str, Any]:
    """§7: the lower mean EMA score wins; within max(0.002, SE of the lower one) the base is kept."""
    def se(v: list[float]) -> float:
        return statistics.stdev(v) / math.sqrt(len(v))
    scores = {"base": statistics.fmean(base_ema), "bundle": statistics.fmean(bundle_ema)}
    lower = min(scores, key=lambda k: (scores[k], k != "base"))
    margin = max(NEAR_TIE, se(base_ema if lower == "base" else bundle_ema))
    chosen = "base" if scores["base"] <= scores[lower] + margin else lower
    return {"scores": scores, "lower": lower, "margin": margin, "difference_bundle_minus_base":
            scores["bundle"] - scores["base"], "chosen": chosen}


def choose(root: Path = sw.RESULTS) -> dict[str, Any]:
    check = sw.load_stage(BASE_EMA_FILE)
    arm = check.arms[0]
    base = [_status(sw.run_dir(check, arm, s, root)) for s in check.seeds]
    if not all(base):
        return {"complete": False}
    stage = sw.load_stage(STAGE_FILE)
    bundle_arm = next(a for a in stage.arms if _label(a.as_dict()["model"]) == "norm+ffn+positions")
    bundle = [_status(sw.run_dir(stage, bundle_arm, s, root)) for s in stage.seeds]
    out = choose_between([b["best_ema_selection_nll"] for b in base], [b["best_ema_selection_nll"] for b in bundle])
    # the check trains exactly like Stage 3's base, so its raw scores must reproduce Stage 3's
    stage3 = [_status(root / BASE[0] / BASE[1] / f"seed_{s}") for s in check.seeds]
    out["raw_scores_reproduce_stage3"] = [b["best_selection_nll"] for b in base] == \
        [b["best_selection_nll"] for b in stage3]
    out["chosen_config"] = (arm if out["chosen"] == "base" else bundle_arm).as_dict()
    out["complete"] = True
    atomic_write_json(root / check.name / "choice.json", out)
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Stage 4: architectural refinements")
    parser.add_argument("command", choices=("summary", "choose"))
    args = parser.parse_args(argv)
    out = summary() if args.command == "summary" else choose()
    print(json.dumps(out, indent=2, default=lambda x: None))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
