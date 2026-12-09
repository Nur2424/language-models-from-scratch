"""Stage 3 of the recipe and capacity study: capacity × regularisation (``STAGE3_SPEC.md``).

Commands (run from the repository root)::

    python3 -m training.recipe_capacity_study.stage3 select <stage file> [--include …] [--reference …]
    python3 -m training.recipe_capacity_study.stage3 capacity        # the capacity table (§8)
    python3 -m training.recipe_capacity_study.stage3 reproduce STAGE_A STAGE_B
    python3 -m training.recipe_capacity_study.stage3 summary

``select`` uses the selection rule of Stage 2 with the near-tie preference declared for Stage 3
(§7): lower dropout, then the learning rate closest to the grid centre on a log scale, then the
lower rate. ``reproduce`` compares the records of every arm two stages share (same configuration
and seed): they must be identical apart from timings.
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path
from typing import Any

from models.attention.transformer_v2 import TransformerV2Config, parameter_count
from training.recipe_capacity_study import stage2 as s2
from training.recipe_capacity_study import sweep as sw
from utils.io import read_json

LR_CENTRE = 2e-3
REFERENCE_LINES = {"sgd_baseline": 2.0391, "kneser_ney_order_5": 2.0206, "stage2_recipe": 2.0163}


def preference(config: dict[str, Any]) -> tuple:
    """Order inside a near tie (§7)."""
    lr = config["recipe"]["lr"]
    return (config["model"].get("dropout", 0.0), abs(math.log(lr / LR_CENTRE)), lr)


def select_stage(stage_file: Path, include=(), reference=(), root: Path = sw.RESULTS) -> dict[str, Any]:
    return s2.select_stage(stage_file, include, reference, root, preference=preference)


# =================================================================== capacity table (§8)
def size_row(stage_name: str, root: Path = sw.RESULTS) -> dict[str, Any] | None:
    """One row for a stage that has a selection: its winner's size, scores and cost."""
    sel_path = root / stage_name / "selection.json"
    if not sel_path.is_file():
        return None
    sel = read_json(sel_path)
    config = sel["winner_config"]
    model = TransformerV2Config(**config["model"])
    stage_of_winner, _, key = sel["winner"].rpartition(":")
    folder = root / (stage_of_winner or stage_name) / key
    per_seed, train = [], []
    for run in sorted(folder.glob("seed_*")):
        status = read_json(run / "status.json") if (run / "status.json").is_file() else None
        if status and status["status"] == "completed":
            per_seed.append(status["best_selection_nll"])
            train.append(status["train_nll_at_best"])
    summary = read_json(root / stage_name / "summary.json") if (root / stage_name / "summary.json").is_file() else {}
    mean = statistics.fmean(per_seed) if per_seed else None
    return {"stage": stage_name, "shape": f"{model.num_layers} x {model.d_model}", "heads": model.num_heads,
            "parameters": parameter_count(model), "winner": sel["winner"],
            "lr": config["recipe"]["lr"], "dropout": model.dropout,
            "best_inner_val_nll": mean, "per_seed": per_seed,
            "train_nll_at_best": statistics.fmean(train) if train else None,
            "gap": (mean - statistics.fmean(train)) if per_seed else None,
            "cpu_hours": summary.get("cpu_hours"),
            "versus": {k: (None if mean is None else mean - v) for k, v in REFERENCE_LINES.items()}}


def capacity(root: Path = sw.RESULTS) -> list[dict[str, Any]]:
    rows = [size_row(p.parent.name, root) for p in sorted(root.glob("stage3_*/selection.json"))]
    return sorted((r for r in rows if r), key=lambda r: r["parameters"])


# =================================================================== reproducibility check (§4)
def _rows(folder: Path) -> list[dict[str, Any]]:
    return [{k: v for k, v in r.items() if k not in ("cpu_seconds", "wall_seconds")} for r in sw._history(folder)]


def reproduce(stage_a: str, stage_b: str, root: Path = sw.RESULTS) -> dict[str, Any]:
    """Every run (same arm key and seed) present in both stages: compare their records over the
    epochs both reached. They must be identical apart from timings."""
    out = []
    for run_a in sorted((root / stage_a).glob("*/seed_*")):
        run_b = root / stage_b / run_a.parent.name / run_a.name
        if not run_b.is_dir():
            continue
        a, b = _rows(run_a), _rows(run_b)
        n = min(len(a), len(b))
        out.append({"arm": run_a.parent.name, "seed": run_a.name, "epochs_compared": n - 1,
                    "identical": n > 1 and a[:n] == b[:n]})
    return {"stage_a": stage_a, "stage_b": stage_b, "runs": out,
            "all_identical": bool(out) and all(r["identical"] for r in out)}


def summary(root: Path = sw.RESULTS) -> dict[str, Any]:
    ledger = sw.write_ledger(root)
    return {"capacity": capacity(root), "reference_lines": REFERENCE_LINES,
            "stage3_cpu_hours": ledger["used_cpu_hours"].get("stage3"),
            "total_cpu_hours": ledger["total_used_cpu_hours"]}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Stage 3: capacity × regularisation")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("select")
    p.add_argument("config")
    p.add_argument("--include", action="append", default=[])
    p.add_argument("--reference", action="append", default=[])
    sub.add_parser("capacity")
    r = sub.add_parser("reproduce")
    r.add_argument("stage_a")
    r.add_argument("stage_b")
    sub.add_parser("summary")
    args = parser.parse_args(argv)
    if args.command == "select":
        out = select_stage(Path(args.config), args.include, args.reference)
        print(json.dumps({"winner": out["winner"], "winner_score": out.get("winner_score"),
                          "near_tie": out.get("near_tie"),
                          "ranking": [{"arm": x["arm"], "eligible": x["eligible"], "score": x["score"], "se": x["se"],
                                       "lr": x["config"]["recipe"]["lr"], "dropout": x["config"]["model"].get("dropout")}
                                      for x in out["ranking"]]}, indent=2))
    elif args.command == "capacity":
        print(json.dumps(capacity(), indent=2))
    elif args.command == "reproduce":
        print(json.dumps(reproduce(args.stage_a, args.stage_b), indent=2))
    else:
        print(json.dumps(summary(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
