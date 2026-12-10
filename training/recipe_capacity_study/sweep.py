"""Sweep runner and compute ledger for the recipe and capacity study (Stage 0 specification §6).

A stage is declared in a YAML file under ``training/recipe_capacity_study/configs/`` before it
runs. The file names the budget share it draws on, the data view, the seeds, the arms (a base
configuration and a grid of values, or an explicit list) and, optionally, successive-halving rungs::

    stage: stage2_block1          # folder name under results/experiments/recipe_capacity_study/
    budget: stage2                # key in configs/budget.yaml
    view: search                  # search | confirmation
    seeds: [200, 201]
    base:
      model: {d_model: 42, num_layers: 1, num_heads: 3}
      recipe: {optimizer: adamw, schedule: constant, epochs: 30}
    grid:                         # every combination of these values
      recipe.lr: [0.001, 0.002]
    rungs:                        # optional: successive halving (plan decision D11)
      fractions: [0.25, 0.5, 1.0] # rung epochs as fractions of each arm's epoch budget
      keep: [0.3333333333, 2]     # after each rung but the last: a fraction (< 1) or a count

Every run is (stage, arm, seed); the arm's configuration hash names its folder:
``<stage>/<arm-hash>/seed_<s>/``. Rungs train with the full-length schedule; promotion resumes
the same run. The ranking at a rung is the mean over seeds of each run's best selection-set NLL
up to the rung epoch; a failed run ranks last.

Usage::

    python3 -m training.recipe_capacity_study.sweep plan  training/recipe_capacity_study/configs/<stage>.yaml
    python3 -m training.recipe_capacity_study.sweep run   training/recipe_capacity_study/configs/<stage>.yaml --workers 4
    python3 -m training.recipe_capacity_study.sweep run   training/recipe_capacity_study/configs/<stage>.yaml --use-reserve "<reason>"
    python3 -m training.recipe_capacity_study.sweep ledger
    python3 -m training.recipe_capacity_study.sweep timing training/recipe_capacity_study/configs/<stage>.yaml
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import multiprocessing as mp
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable

import yaml

from models.attention.transformer_v2 import TransformerV2Config
from training.recipe_capacity_study.recipe import FINISHED, Recipe, recipe_dict, run_status, train_run
from training.recipe_capacity_study.run_lock import study_lock
from training.recipe_capacity_study.splits import VIEWS, StudyData, load_study_data
from utils.io import atomic_write_json, read_json
from utils.paths import REPO_ROOT

STUDY_DIR = Path(__file__).resolve().parent
RESULTS = REPO_ROOT / "results" / "experiments" / "recipe_capacity_study"
BUDGET_FILE = STUDY_DIR / "configs" / "budget.yaml"


class BudgetExhausted(RuntimeError):
    """A stage's share of the compute budget (and any reserve allowed) is used up."""


# =================================================================== stage declarations
@dataclass(frozen=True)
class Arm:
    model: TransformerV2Config
    recipe: Recipe

    def as_dict(self) -> dict[str, Any]:
        return {"model": asdict(self.model), "recipe": recipe_dict(self.recipe)}

    @property
    def key(self) -> str:
        """Short SHA-256 of the canonical configuration: the arm's folder name."""
        text = json.dumps(self.as_dict(), sort_keys=True)
        return hashlib.sha256(text.encode()).hexdigest()[:12]


@dataclass(frozen=True)
class Stage:
    name: str
    budget: str
    view: str
    seeds: tuple[int, ...]
    arms: tuple[Arm, ...]
    fractions: tuple[float, ...] | None
    keep: tuple[float, ...] | None
    file_sha256: str
    train_fraction: float = 1.0
    tokenizer: str | None = None                  # Stage 5: "<kind>_<size>", from TOKENIZER_DIR


def _set(tree: dict[str, Any], dotted: str, value: Any) -> None:
    head, _, key = dotted.partition(".")
    if head not in ("model", "recipe") or not key or "." in key:
        raise ValueError(f"grid keys must look like 'model.<field>' or 'recipe.<field>', got {dotted!r}")
    tree[head][key] = value


def _arm(spec: dict[str, Any]) -> Arm:
    try:
        return Arm(model=TransformerV2Config(**spec.get("model", {})), recipe=Recipe(**spec.get("recipe", {})))
    except TypeError as exc:
        raise ValueError(f"unknown field in an arm: {exc}") from exc


def expand_arms(base: dict[str, Any] | None, grid: dict[str, list[Any]] | None,
                arms: list[dict[str, Any]] | None) -> tuple[Arm, ...]:
    """The arms of a stage: base × grid, plus any explicit arms (each also merged over base)."""
    base = base or {}
    out: list[Arm] = []
    if grid:
        keys = list(grid)
        for values in itertools.product(*(grid[k] for k in keys)):
            tree = {"model": dict(base.get("model", {})), "recipe": dict(base.get("recipe", {}))}
            for k, v in zip(keys, values):
                _set(tree, k, v)
            out.append(_arm(tree))
    for spec in arms or []:
        out.append(_arm({"model": {**base.get("model", {}), **spec.get("model", {})},
                         "recipe": {**base.get("recipe", {}), **spec.get("recipe", {})}}))
    if not out and base:
        out.append(_arm(base))
    keys = [a.key for a in out]
    if len(set(keys)) != len(keys):
        raise ValueError("two arms of the stage have the same configuration")
    if not out:
        raise ValueError("the stage declares no arms")
    return tuple(out)


def load_stage(path: str | Path) -> Stage:
    path = Path(path)
    raw_text = path.read_text()
    raw = yaml.safe_load(raw_text)
    known = {"stage", "budget", "view", "seeds", "base", "grid", "arms", "rungs", "train_fraction", "tokenizer"}
    if not isinstance(raw, dict) or set(raw) - known:
        raise ValueError(f"{path}: unknown keys {sorted(set(raw or {}) - known)}")
    for key in ("stage", "budget", "view", "seeds"):
        if key not in raw:
            raise ValueError(f"{path}: missing '{key}'")
    if raw["view"] not in VIEWS:
        raise ValueError(f"{path}: view must be one of {VIEWS}")
    seeds = tuple(raw["seeds"])
    if not seeds or len(set(seeds)) != len(seeds) or not all(isinstance(s, int) and s >= 0 for s in seeds):
        raise ValueError(f"{path}: seeds must be distinct non-negative ints")
    fractions = keep = None
    if raw.get("rungs"):
        fractions = tuple(float(f) for f in raw["rungs"]["fractions"])
        keep = tuple(raw["rungs"]["keep"])
        if not fractions or fractions[-1] != 1.0 or any(not 0 < a < b for a, b in zip(fractions, fractions[1:])) \
                or not 0 < fractions[0] <= 1:
            raise ValueError(f"{path}: rung fractions must increase within (0, 1] and end at 1.0")
        if len(keep) != len(fractions) - 1 or any(not (0 < k < 1 or (isinstance(k, int) and k >= 1)) for k in keep):
            raise ValueError(f"{path}: keep needs one entry per rung but the last: a fraction in (0, 1) or a count")
    fraction = raw.get("train_fraction", 1.0)
    if isinstance(fraction, bool) or not isinstance(fraction, (int, float)) or not 0 < fraction <= 1:
        raise ValueError(f"{path}: train_fraction must be in (0, 1]")
    tokenizer = raw.get("tokenizer")
    if tokenizer is not None and (raw["view"] != "search" or fraction != 1.0):
        raise ValueError(f"{path}: a tokenizer is used only on the full search view")
    return Stage(name=str(raw["stage"]), budget=str(raw["budget"]), view=raw["view"], seeds=seeds,
                 arms=expand_arms(raw.get("base"), raw.get("grid"), raw.get("arms")), fractions=fractions,
                 keep=keep, file_sha256=hashlib.sha256(raw_text.encode()).hexdigest(),
                 train_fraction=float(fraction), tokenizer=tokenizer)


def rung_epochs(epochs: int, fractions: tuple[float, ...] | None) -> list[int]:
    """Rung epochs of an arm: round(fraction · E), at least 1, strictly increasing, ending at E."""
    if fractions is None:
        return [epochs]
    out: list[int] = []
    for f in fractions:
        e = max(1, round(f * epochs))
        if out and e <= out[-1]:
            e = out[-1] + 1
        out.append(min(e, epochs))
    out[-1] = epochs
    return sorted(set(out))


def number_kept(n: int, keep: float) -> int:
    """How many arms survive a rung: ⌈keep · n⌉ for a fraction, min(keep, n) for a count."""
    return max(1, math.ceil(keep * n)) if keep < 1 else min(int(keep), n)


# =================================================================== reading run records
def run_dir(stage: Stage, arm: Arm, seed: int, root: Path = RESULTS) -> Path:
    return root / stage.name / arm.key / f"seed_{seed}"


def _history(path: Path) -> list[dict[str, Any]]:
    file = path / "history.jsonl"
    if not file.is_file():
        return []
    return [json.loads(line) for line in file.read_text().splitlines() if line.strip()]


def best_up_to(path: Path, epoch: int) -> float:
    """Best selection-set NLL of a run over epochs 1 … ``epoch``; +inf for a failed or missing run."""
    status = run_status(path)
    if status is not None and status != "completed":
        return math.inf
    values = [r["selection_nll"] for r in _history(path) if 1 <= r["epoch"] <= epoch and "selection_nll" in r]
    return min(values) if values else math.inf


def cpu_seconds(path: Path) -> float:
    """CPU time of one run: the sum over its finished epochs (the one-off clean train evaluation at
    the end of a run is not counted; it is one evaluation pass)."""
    return sum(float(r.get("cpu_seconds") or 0.0) for r in _history(path))


def stage_cpu_seconds(name: str, root: Path = RESULTS) -> float:
    """Training CPU time of a stage's runs, plus any recorded work without training runs
    (``<stage>/offline_cpu.json``: Kneser-Ney fits, ensemble evaluations)."""
    folder = root / name
    if not folder.is_dir():
        return 0.0
    offline = read_json(folder / "offline_cpu.json")["cpu_seconds"] if (folder / "offline_cpu.json").is_file() else 0.0
    return sum(cpu_seconds(p) for p in folder.glob("*/seed_*")) + float(offline)


# =================================================================== the ledger
def load_budget(path: Path = BUDGET_FILE) -> dict[str, Any]:
    raw = yaml.safe_load(path.read_text())
    shares = {k: float(v) for k, v in raw["stages"].items()}
    total = float(raw["total_cpu_hours"])
    if sum(shares.values()) > total:
        raise ValueError("stage shares exceed the total budget")
    return {"total": total, "shares": shares, "reserve": total - sum(shares.values())}


def ledger(stage_budgets: dict[str, str], root: Path = RESULTS, budget_file: Path = BUDGET_FILE) -> dict[str, Any]:
    """CPU-hours used per budget key, from the run records; reserve use = use beyond the shares.

    ``stage_budgets`` maps each stage folder to its budget key (recorded in ``<stage>/stage.json``)."""
    budget = load_budget(budget_file)
    used = {k: 0.0 for k in budget["shares"]}
    for folder, key in stage_budgets.items():
        used[key] = used.get(key, 0.0) + stage_cpu_seconds(folder, root) / 3600
    over = {k: max(0.0, used[k] - budget["shares"].get(k, 0.0)) for k in used}
    reserve_used = sum(over.values())
    return {"total_cpu_hours": budget["total"], "shares": budget["shares"], "used_cpu_hours": used,
            "reserve_cpu_hours": budget["reserve"], "reserve_used_cpu_hours": reserve_used,
            "reserve_left_cpu_hours": budget["reserve"] - reserve_used,
            "total_used_cpu_hours": sum(used.values())}


def _stage_budgets(root: Path) -> dict[str, str]:
    out = {}
    for meta in root.glob("*/stage.json"):
        out[meta.parent.name] = read_json(meta)["budget"]
    return out


def write_ledger(root: Path = RESULTS, budget_file: Path = BUDGET_FILE) -> dict[str, Any]:
    state = ledger(_stage_budgets(root), root, budget_file)
    uses = read_json(root / "ledger.json").get("reserve_uses", []) if (root / "ledger.json").is_file() else []
    state["reserve_uses"] = uses
    atomic_write_json(root / "ledger.json", state)
    return state


def check_budget(stage: Stage, reserve_reason: str | None, root: Path = RESULTS,
                 budget_file: Path = BUDGET_FILE) -> None:
    """Raise :class:`BudgetExhausted` if the stage may not start another run. A run started on the
    reserve records the stated reason in the ledger (once per stage and reason)."""
    state = ledger({**_stage_budgets(root), stage.name: stage.budget}, root, budget_file)
    if stage.budget not in state["shares"]:
        raise ValueError(f"unknown budget key {stage.budget!r}")
    left = state["shares"][stage.budget] - state["used_cpu_hours"][stage.budget]
    if left > 0:
        return
    if reserve_reason is None:
        raise BudgetExhausted(f"{stage.budget} has used its {state['shares'][stage.budget]} CPU-hours; "
                              f"continuing needs --use-reserve \"<reason>\"")
    if state["reserve_left_cpu_hours"] <= 0:
        raise BudgetExhausted("the reserve is used up: the study's 45 CPU-hours are spent")
    record_reserve_use(stage, reserve_reason, root)


def record_reserve_use(stage: Stage, reason: str, root: Path = RESULTS) -> None:
    path = root / "ledger.json"
    state = read_json(path) if path.is_file() else {}
    uses = state.get("reserve_uses", [])
    if not any(u["stage"] == stage.name and u["reason"] == reason for u in uses):
        uses.append({"stage": stage.name, "budget": stage.budget, "reason": reason})
    state["reserve_uses"] = uses
    root.mkdir(parents=True, exist_ok=True)
    atomic_write_json(path, state)


# =================================================================== running
_WORKER_DATA: dict[tuple, StudyData] = {}
TOKENIZER_DIR = RESULTS / "stage5_tokenizers"


def load_data(view: str, fraction: float = 1.0, tokenizer: str | None = None,
              tokenizer_dir: Path | None = None) -> StudyData:
    if tokenizer is None:
        return load_study_data(view, fraction)
    from training.recipe_capacity_study.splits import load_token_view
    from training.recipe_capacity_study.tokenizers import TokenVocabulary
    path = (tokenizer_dir or TOKENIZER_DIR) / f"{tokenizer}.json"
    if not path.is_file():
        raise FileNotFoundError(f"{path} is missing: run `stage5 tokenizers` first")
    return load_token_view(TokenVocabulary.from_dict(read_json(path)["vocabulary"]), tokenizer)


def _worker_init(view: str, fraction: float = 1.0, tokenizer: str | None = None) -> None:
    import torch

    from utils.reproducibility import configure_determinism
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    configure_determinism(True)
    _WORKER_DATA[(view, fraction, tokenizer)] = load_data(view, fraction, tokenizer)


def _work(job: tuple[tuple[str, float, str | None], dict[str, Any], int, str, int]) -> dict[str, Any]:
    key, arm, seed, folder, stop = job
    out = train_run(_WORKER_DATA[key], TransformerV2Config(**arm["model"]), Recipe(**arm["recipe"]), seed,
                    Path(folder), stop_epoch=stop)
    return {"folder": folder, **out}


def _pending(stage: Stage, arms: list[Arm], epoch_of: Callable[[Arm], int], root: Path) -> list[tuple]:
    jobs = []
    for arm in arms:
        stop = epoch_of(arm)
        for seed in stage.seeds:
            folder = run_dir(stage, arm, seed, root)
            if run_status(folder) is not None:
                continue
            done = max((r["epoch"] for r in _history(folder)), default=0)
            if done >= stop:
                continue
            jobs.append(((stage.view, stage.train_fraction, stage.tokenizer), arm.as_dict(), seed, str(folder), stop))
    return jobs


def _execute(jobs: list[tuple], stage: Stage, workers: int, reserve_reason: str | None, root: Path,
             budget_file: Path, data: StudyData | None) -> None:
    """Run jobs, at most ``workers`` at a time, checking the budget before each start.
    ``workers = 0`` runs in this process (tests), with ``data`` given."""
    if workers == 0:
        key = (stage.view, stage.train_fraction, stage.tokenizer)
        _WORKER_DATA[key] = data if data is not None else load_data(*key)
        for job in jobs:
            check_budget(stage, reserve_reason, root, budget_file)
            _work(job)
        return
    ctx = mp.get_context("spawn")
    with ctx.Pool(workers, initializer=_worker_init, initargs=(stage.view, stage.train_fraction, stage.tokenizer),
                  maxtasksperchild=None) as pool:
        queue, running = list(jobs), []
        while queue or running:
            while queue and len(running) < workers:
                check_budget(stage, reserve_reason, root, budget_file)
                job = queue.pop(0)
                running.append(pool.apply_async(_work, (job,)))
            done = [r for r in running if r.ready()]
            for r in done:
                running.remove(r)
                r.get()                              # re-raises a worker's exception
            if not done:
                running[0].wait(1.0)


def rank(stage: Stage, arms: list[Arm], epoch_of: Callable[[Arm], int], root: Path = RESULTS
         ) -> list[tuple[float, Arm]]:
    """Arms sorted by the mean over seeds of their best selection NLL up to their rung epoch."""
    scored = []
    for arm in arms:
        values = [best_up_to(run_dir(stage, arm, s, root), epoch_of(arm)) for s in stage.seeds]
        scored.append((math.inf if any(math.isinf(v) for v in values) else sum(values) / len(values), arm))
    order = sorted(range(len(scored)), key=lambda i: (scored[i][0], i))      # ties: declaration order
    return [scored[i] for i in order]


def run_stage(stage: Stage, *, workers: int = 4, reserve_reason: str | None = None, root: Path = RESULTS,
              budget_file: Path = BUDGET_FILE, data: StudyData | None = None) -> dict[str, Any]:
    """Run (or resume) a whole stage, rung by rung; write ``<stage>/summary.json`` and the ledger."""
    if stage.budget == "stage6":                  # confirmation runs only after the pre-registration
        from training.recipe_capacity_study.stage6 import check_preregistration
        check_preregistration(root)
    folder = root / stage.name
    folder.mkdir(parents=True, exist_ok=True)
    meta = {"stage": stage.name, "budget": stage.budget, "view": stage.view, "seeds": list(stage.seeds),
            "fractions": None if stage.fractions is None else list(stage.fractions),
            "keep": None if stage.keep is None else list(stage.keep), "file_sha256": stage.file_sha256,
            "arms": {a.key: a.as_dict() for a in stage.arms}}
    if stage.train_fraction != 1.0:
        meta["train_fraction"] = stage.train_fraction
    if stage.tokenizer is not None:
        meta["tokenizer"] = stage.tokenizer
    meta_path = folder / "stage.json"
    if meta_path.is_file() and read_json(meta_path) != json.loads(json.dumps(meta)):
        raise ValueError(f"{folder} was started with a different stage declaration")
    with study_lock(root):
        atomic_write_json(meta_path, meta)
        for arm in stage.arms:
            atomic_write_json(folder / arm.key / "arm.json", arm.as_dict())
        alive = list(stage.arms)
        rungs = {a.key: rung_epochs(a.recipe.epochs, stage.fractions) for a in stage.arms}
        n_rungs = max(len(r) for r in rungs.values())
        history = []
        for i in range(n_rungs):
            def epoch_of(arm: Arm, i: int = i) -> int:
                r = rungs[arm.key]
                return r[min(i, len(r) - 1)]
            _execute(_pending(stage, alive, epoch_of, root), stage, workers, reserve_reason, root, budget_file, data)
            ranking = rank(stage, alive, epoch_of, root)
            history.append([{"arm": a.key, "epoch": epoch_of(a), "mean_best_selection_nll": s} for s, a in ranking])
            if i < n_rungs - 1:
                alive = [a for _, a in ranking[:number_kept(len(alive), stage.keep[i])]]
        summary = {"stage": stage.name, "complete": True, "rungs": history,
                   "winner": ranking[0][1].key, "winner_config": ranking[0][1].as_dict(),
                   "cpu_hours": stage_cpu_seconds(stage.name, root) / 3600}
        atomic_write_json(folder / "summary.json", summary)
        write_ledger(root, budget_file)
    return summary


def timing(stage: Stage, root: Path = RESULTS) -> list[dict[str, Any]]:
    """Per arm: parameters, and mean CPU and wall seconds per training epoch over its runs."""
    from models.attention.transformer_v2 import parameter_count

    out = []
    for arm in stage.arms:
        rows = [r for s in stage.seeds for r in _history(run_dir(stage, arm, s, root)) if r["epoch"] >= 1]
        n = len(rows)
        out.append({"arm": arm.key, "shape": f"{arm.model.num_layers} x {arm.model.d_model}",
                    "heads": arm.model.num_heads, "parameters": parameter_count(arm.model), "epochs": n,
                    "cpu_seconds_per_epoch": sum(r["cpu_seconds"] for r in rows) / n if n else None,
                    "wall_seconds_per_epoch": sum(r["wall_seconds"] for r in rows) / n if n else None})
    return out


# =================================================================== command line
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p_plan = sub.add_parser("plan", help="list a stage's arms and runs without training")
    p_plan.add_argument("config")
    p_run = sub.add_parser("run", help="run or resume a stage")
    p_run.add_argument("config")
    p_run.add_argument("--workers", type=int, default=4)
    p_run.add_argument("--use-reserve", dest="reserve", default=None, metavar="REASON")
    sub.add_parser("ledger", help="print CPU-hours used per stage and the reserve")
    p_time = sub.add_parser("timing", help="print seconds per epoch of each arm of a stage")
    p_time.add_argument("config")
    args = parser.parse_args(argv)

    if args.command == "ledger":
        print(json.dumps(write_ledger(), indent=2))
        return 0
    stage = load_stage(args.config)
    if args.command == "timing":
        for row in timing(stage):
            cpu, wall = row["cpu_seconds_per_epoch"], row["wall_seconds_per_epoch"]
            print(f"  {row['shape']:>9} ({row['heads']:>2} heads) {row['parameters']:>9,} params  "
                  + ("no finished epochs" if cpu is None else f"{cpu:6.1f} s CPU/epoch  {wall:6.1f} s wall/epoch"))
        return 0
    if args.command == "plan":
        print(f"stage {stage.name}: {len(stage.arms)} arms × {len(stage.seeds)} seeds, view {stage.view}, "
              f"budget {stage.budget}")
        for arm in stage.arms:
            print(f"  {arm.key}  epochs {rung_epochs(arm.recipe.epochs, stage.fractions)}  {json.dumps(arm.as_dict())}")
        return 0
    if args.workers < 1:
        parser.error("--workers must be at least 1")
    if args.reserve is not None and not args.reserve.strip():
        parser.error("--use-reserve needs a reason")
    try:
        summary = run_stage(stage, workers=args.workers, reserve_reason=args.reserve)
    except BudgetExhausted as exc:
        print(f"stopped: {exc}", file=sys.stderr)
        write_ledger()
        return 2
    print(json.dumps({k: summary[k] for k in ("stage", "winner", "cpu_hours")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
