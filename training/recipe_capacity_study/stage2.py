"""Stage 2 of the recipe and capacity study: the recipe at the baseline's size (``STAGE2_SPEC.md``).

Commands (run from the repository root)::

    python3 -m training.recipe_capacity_study.stage2 budget                      # E from the pilot (§1)
    python3 -m training.recipe_capacity_study.stage2 select <stage file> [--include STAGE[:ARM] …]
                                                         [--reference STAGE[:ARM] …]
    python3 -m training.recipe_capacity_study.stage2 summary

``select`` ranks a block's arms by the rule of §3. ``--include`` adds arms of earlier stages as
candidates (a block's repeat of an earlier winner, which is not trained again); ``--reference``
adds arms that are shown but cannot win (the SGD reference from Stage 1d).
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

PILOT_FILE = sw.STUDY_DIR / "configs" / "stage2_pilot.yaml"
FLOOR, NEAR_TIE = 0.001, 0.002


def _se(values: list[float]) -> float:
    return statistics.stdev(values) / math.sqrt(len(values)) if len(values) > 1 else 0.0


# =================================================================== §1 epoch budget
def epoch_budget(curves: list[list[float]], cap: int) -> dict[str, Any]:
    """``curves[s][e − 1]``: seed s's selection NLL at epoch e. Returns E by the rule of §1."""
    n = min(len(c) for c in curves)
    if n == 0:
        raise ValueError("the pilot has no finished epochs")
    means = [statistics.fmean(c[e] for c in curves) for e in range(n)]
    e_min = min(range(n), key=lambda e: (means[e], e)) + 1
    se = _se([c[e_min - 1] for c in curves])
    eps = max(FLOOR, se)
    E = min(e for e in range(1, n + 1) if means[e - 1] <= means[e_min - 1] + eps)
    return {"E": E, "e_min": e_min, "min_mean_nll": means[e_min - 1], "se_at_min": se, "epsilon": eps,
            "epsilon_from_se": se > FLOOR, "still_improving_at_cap": e_min == cap, "epochs_seen": n,
            "complete": n == cap, "mean_curve": means,
            "review_needed": se > FLOOR or e_min == cap}


def pilot_budget(root: Path = sw.RESULTS, pilot_file: Path = PILOT_FILE) -> dict[str, Any]:
    stage = sw.load_stage(pilot_file)
    arm = stage.arms[0]
    curves = []
    for seed in stage.seeds:
        rows = [r for r in sw._history(sw.run_dir(stage, arm, seed, root)) if r["epoch"] >= 1]
        curves.append([r["selection_nll"] for r in sorted(rows, key=lambda r: r["epoch"])])
    out = epoch_budget(curves, arm.recipe.epochs)
    atomic_write_json(root / stage.name / "budget.json", out)
    return out


# =================================================================== §3 selection
def _parse(spec: str) -> tuple[str, str | None]:
    stage, _, arm = spec.partition(":")
    return stage, (arm or None)


def _external_arms(spec: str, root: Path) -> list[tuple[str, dict[str, Any], list[Path]]]:
    """(key, configuration, run folders) for the arms of an earlier stage (or one arm of it)."""
    stage, only = _parse(spec)
    meta = read_json(root / stage / "stage.json")
    out = []
    for key, config in meta["arms"].items():
        if only is None or key == only:
            out.append((f"{stage}:{key}", config, [root / stage / key / f"seed_{s}" for s in meta["seeds"]]))
    if only is not None and not out:
        raise ValueError(f"{spec}: no such arm")
    return out


def _best(folder: Path) -> float:
    return sw.best_up_to(folder, 10 ** 9)


def simplicity(config: dict[str, Any]) -> tuple:
    """Order of preference within a near tie (§3): constant schedule, lower dropout, lower weight
    decay, batch 32, smaller learning rate."""
    r, m = config["recipe"], config["model"]
    return (r["schedule"] != "constant", m.get("dropout", 0.0), r["weight_decay"], r["batch_size"] != 32, r["lr"])


def select(candidates: list[tuple[str, dict[str, Any], list[Path]]],
           references: list[tuple[str, dict[str, Any], list[Path]]] = (),
           preference: Any = None) -> dict[str, Any]:
    """Rank and choose by §3. ``preference`` orders the arms inside a near tie (default:
    :func:`simplicity`, Stage 2's order; Stage 3 declares its own)."""
    preference = preference or simplicity
    rows = []
    for eligible, group in ((True, candidates), (False, references)):
        for key, config, folders in group:
            values = [_best(f) for f in folders]
            score = math.inf if any(math.isinf(v) for v in values) else statistics.fmean(values)
            rows.append({"arm": key, "eligible": eligible, "score": score, "per_seed": values,
                         "se": _se(values) if math.isfinite(score) else None, "config": config})
    rows.sort(key=lambda r: (r["score"], not r["eligible"]))
    eligible = [r for r in rows if r["eligible"] and math.isfinite(r["score"])]
    if not eligible:
        return {"ranking": rows, "winner": None}
    best = eligible[0]
    margin = max(NEAR_TIE, best["se"])
    tied = [r for r in eligible if r["score"] <= best["score"] + margin]
    winner = min(tied, key=lambda r: preference(r["config"]))
    return {"ranking": rows, "lowest": best["arm"], "margin": margin, "near_tie": [r["arm"] for r in tied],
            "winner": winner["arm"], "winner_score": winner["score"], "winner_config": winner["config"]}


def select_stage(stage_file: Path, include: list[str] = (), reference: list[str] = (),
                 root: Path = sw.RESULTS, preference: Any = None) -> dict[str, Any]:
    stage = sw.load_stage(stage_file)
    own = [(a.key, a.as_dict(), [sw.run_dir(stage, a, s, root) for s in stage.seeds]) for a in stage.arms]
    cands = own + [x for spec in include for x in _external_arms(spec, root)]
    refs = [x for spec in reference for x in _external_arms(spec, root)]
    out = select(cands, refs, preference)
    out.update({"stage": stage.name, "include": list(include), "reference": list(reference)})
    atomic_write_json(root / stage.name / "selection.json", out)
    return out


def summary(root: Path = sw.RESULTS) -> dict[str, Any]:
    out: dict[str, Any] = {}
    if (root / "stage2_pilot" / "budget.json").is_file():
        b = read_json(root / "stage2_pilot" / "budget.json")
        out["pilot"] = {k: b[k] for k in ("E", "e_min", "min_mean_nll", "epsilon", "review_needed")}
    for sel in sorted(root.glob("stage2_*/selection.json")):
        s = read_json(sel)
        out[s["stage"]] = {"winner": s["winner"], "winner_score": s.get("winner_score"),
                           "ranking": [(r["arm"], r["score"]) for r in s["ranking"]]}
    out["ledger"] = {k: v for k, v in sw.write_ledger(root).items() if k in ("used_cpu_hours",)}
    return out


def _print(obj: Any) -> None:
    print(json.dumps(obj, indent=2, default=lambda x: None))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Stage 2: recipe at the baseline's size")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("budget")
    p = sub.add_parser("select")
    p.add_argument("config")
    p.add_argument("--include", action="append", default=[])
    p.add_argument("--reference", action="append", default=[])
    sub.add_parser("summary")
    args = parser.parse_args(argv)
    if args.command == "budget":
        out = pilot_budget()
        _print({k: v for k, v in out.items() if k != "mean_curve"})
    elif args.command == "select":
        out = select_stage(Path(args.config), args.include, args.reference)
        _print({"winner": out["winner"], "winner_score": out.get("winner_score"), "near_tie": out.get("near_tie"),
                "ranking": [{"arm": r["arm"], "eligible": r["eligible"], "score": r["score"], "se": r["se"],
                             "lr": r["config"]["recipe"]["lr"], "schedule": r["config"]["recipe"]["schedule"],
                             "optimizer": r["config"]["recipe"]["optimizer"],
                             "weight_decay": r["config"]["recipe"]["weight_decay"],
                             "dropout": r["config"]["model"].get("dropout"),
                             "batch_size": r["config"]["recipe"]["batch_size"]} for r in out["ranking"]]})
    else:
        _print(summary())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
