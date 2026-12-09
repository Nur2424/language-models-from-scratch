"""Stage 1 of the recipe and capacity study: reference points (``STAGE1_SPEC.md``).

Commands (run from the repository root)::

    python3 -m training.recipe_capacity_study.stage1 kneser-ney     # 1a: orders 1–7 on the search view
    python3 -m training.recipe_capacity_study.stage1 ensembles      # 1c: published checkpoints on dev
    python3 -m training.recipe_capacity_study.sweep run training/recipe_capacity_study/configs/stage1d_<p>.yaml
    python3 -m training.recipe_capacity_study.stage1 summary        # every Stage 1 result in one view

1a and 1c train nothing; their CPU time is recorded in ``<folder>/offline_cpu.json`` and counted
by the ledger under the ``stage1`` share. 1d runs through the sweep runner. 1b was done in Stage 0.
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import time
from pathlib import Path
from typing import Any

import torch

from models.statistical.kneser_ney import MAX_ORDER, KneserNey
from training.recipe_capacity_study import sweep as sw
from training.recipe_capacity_study.evaluation import EVAL_BATCH_SIZE, _target_log_probs
from training.recipe_capacity_study.splits import load_study_data
from utils.data import NextTokenSequences
from utils.io import atomic_write_json, read_json
from utils.paths import REPO_ROOT

BUDGET_KEY = "stage1"
KN_STAGE, ENS_STAGE = "stage1a_kneser_ney", "stage1c_ensembles"
DATA_SIZE_FILES = ("stage1d_25.yaml", "stage1d_50.yaml", "stage1d_100.yaml")
PUBLISHED = REPO_ROOT / "results" / "experiments" / "transformer_study" / "final" / "gpt2_style"
ENSEMBLE_SIZES = (1, 2, 3, 5, 10)
NEAR_TIE = 0.001


def _check_budget(root: Path) -> None:
    state = sw.ledger(sw._stage_budgets(root), root)
    if state["used_cpu_hours"].get(BUDGET_KEY, 0.0) >= state["shares"][BUDGET_KEY]:
        raise sw.BudgetExhausted(f"{BUDGET_KEY} has used its {state['shares'][BUDGET_KEY]} CPU-hours")


def _record(root: Path, stage: str, cpu: float, result: dict[str, Any], name: str) -> None:
    folder = root / stage
    folder.mkdir(parents=True, exist_ok=True)
    atomic_write_json(folder / "stage.json", {"stage": stage, "budget": BUDGET_KEY})
    atomic_write_json(folder / name, result)
    atomic_write_json(folder / "offline_cpu.json", {"cpu_seconds": cpu})
    sw.write_ledger(root)


# =================================================================== 1a
def best_order(nll: dict[int, float]) -> int:
    """The order with the lowest NLL, preferring the lower order within ``NEAR_TIE`` of the best."""
    lowest = min(nll.values())
    return min(k for k, v in nll.items() if v <= lowest + NEAR_TIE)


def kneser_ney_curve(train_names, selection_names, vocab, orders=range(1, MAX_ORDER + 1)) -> dict[str, Any]:
    rows = []
    for n in orders:
        model = KneserNey.fit(train_names, vocab, n)
        ev = model.evaluate(selection_names)
        rows.append({"order": n, "nll": ev["nll"], "by_position": ev["by_position"],
                     "unseen_context_share": model.unseen_context_share(selection_names),
                     "contexts": model.num_contexts(), "fingerprint": model.fingerprint()})
    nll = {r["order"]: r["nll"] for r in rows}
    gains = {f"{k}->{k + 1}": nll[k] - nll[k + 1] for k in nll if k + 1 in nll}
    return {"orders": rows, "gain_per_added_character": gains, "best_order": best_order(nll)}


def run_kneser_ney(root: Path = sw.RESULTS) -> dict[str, Any]:
    with sw.study_lock(root):
        _check_budget(root)
        data = load_study_data("search")
        cpu0 = time.process_time()
        result = kneser_ney_curve(data.train_names, data.selection_names, data.vocab)
        result["data"] = data.fingerprint()
        _record(root, KN_STAGE, time.process_time() - cpu0, result, "kneser_ney.json")
    return result


# =================================================================== 1c
def target_log_probs(model: torch.nn.Module, seqs: NextTokenSequences) -> tuple[torch.Tensor, torch.Tensor]:
    """log p of every target (flattened over names and positions, float64) and its position."""
    was = model.training
    model.eval()
    lps, pos = [], []
    try:
        with torch.no_grad():
            for start in range(0, seqs.inputs.shape[0], EVAL_BATCH_SIZE):
                x = seqs.inputs[start:start + EVAL_BATCH_SIZE]
                y = seqs.targets[start:start + EVAL_BATCH_SIZE]
                m = seqs.mask[start:start + EVAL_BATCH_SIZE]
                lps.append(_target_log_probs(model, x, y)[m])
                pos.append(torch.arange(x.shape[1]).expand_as(x)[m])
    finally:
        model.train(was)
    return torch.cat(lps), torch.cat(pos)


def _by_position(nll: torch.Tensor, pos: torch.Tensor, T: int = 16) -> dict[str, list]:
    sums = torch.zeros(T, dtype=torch.float64).index_add_(0, pos, nll)
    counts = torch.zeros(T, dtype=torch.long).index_add_(0, pos, torch.ones_like(pos))
    return {"sum": sums.tolist(), "count": counts.tolist()}


def ensemble_curve(logp: torch.Tensor, pos: torch.Tensor, sizes=ENSEMBLE_SIZES) -> dict[str, Any]:
    """``logp`` [M, N]: each member's log-probability of every target. For each k, the NLL of every
    size-k subset's probability average; the mean, min and max over subsets."""
    M = logp.shape[0]
    rows = []
    for k in sizes:
        values = []
        for subset in itertools.combinations(range(M), k):
            lp = torch.logsumexp(logp[list(subset)], dim=0) - math.log(k)
            values.append(float(-lp.mean()))
        rows.append({"k": k, "subsets": len(values), "mean_nll": sum(values) / len(values),
                     "min_nll": min(values), "max_nll": max(values)})
    singles = -logp                                                        # [M, N]
    full = -(torch.logsumexp(logp, dim=0) - math.log(M))
    return {"curve": rows, "members": M,
            "mean_single_nll": float(singles.mean(dim=1).mean()), "ensemble_nll": float(full.mean()),
            "gain": float(singles.mean(dim=1).mean() - full.mean()),
            "mean_single_by_position": _by_position(singles.mean(dim=0), pos),
            "ensemble_by_position": _by_position(full, pos)}


def run_ensembles(root: Path = sw.RESULTS) -> dict[str, Any]:
    from models.attention.transformer import TransformerLanguageModel

    with sw.study_lock(root):
        _check_budget(root)
        data = load_study_data("confirmation")
        cpu0 = time.process_time()
        lps, pos = [], None
        for seed in range(10):
            model = TransformerLanguageModel.from_checkpoint(PUBLISHED / f"seed_{seed}" / "model_best.pt",
                                                             expected_vocab=data.vocab, expected_variant="gpt2_style")
            lp, pos = target_log_probs(model, data.selection)
            lps.append(lp)
        result = ensemble_curve(torch.stack(lps), pos)
        result["data"] = data.fingerprint()
        result["members_from"] = str(PUBLISHED.relative_to(REPO_ROOT))
        _record(root, ENS_STAGE, time.process_time() - cpu0, result, "ensembles.json")
    return result


# =================================================================== summary
def data_size_summary(root: Path = sw.RESULTS) -> list[dict[str, Any]]:
    rows = []
    for file in DATA_SIZE_FILES:
        stage = sw.load_stage(sw.STUDY_DIR / "configs" / file)
        arm = stage.arms[0]
        best, train, names = [], [], None
        for seed in stage.seeds:
            folder = sw.run_dir(stage, arm, seed, root)
            if (folder / "status.json").is_file():
                status = read_json(folder / "status.json")
                best.append(status["best_selection_nll"])
                train.append(status["train_nll_at_best"])
                names = read_json(folder / "config.json")["data"]["train_names"]
        rows.append({"train_fraction": stage.train_fraction, "train_names": names, "seeds_done": len(best),
                     "best_inner_val_nll": best, "mean": sum(best) / len(best) if best else None,
                     "train_nll_at_best": train,
                     "mean_gap": (sum(best) - sum(train)) / len(best) if best else None})
    return rows


def summary(root: Path = sw.RESULTS) -> dict[str, Any]:
    out: dict[str, Any] = {}
    if (root / KN_STAGE / "kneser_ney.json").is_file():
        kn = read_json(root / KN_STAGE / "kneser_ney.json")
        out["kneser_ney"] = {"nll": {r["order"]: r["nll"] for r in kn["orders"]},
                             "unseen_context_share": {r["order"]: r["unseen_context_share"] for r in kn["orders"]},
                             "gain_per_added_character": kn["gain_per_added_character"],
                             "best_order": kn["best_order"]}
    if (root / ENS_STAGE / "ensembles.json").is_file():
        ens = read_json(root / ENS_STAGE / "ensembles.json")
        out["ensembles"] = {k: ens[k] for k in ("curve", "mean_single_nll", "ensemble_nll", "gain")}
    out["data_size"] = data_size_summary(root)
    out["ledger"] = {k: v for k, v in sw.write_ledger(root).items() if k in ("used_cpu_hours", "total_used_cpu_hours")}
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Stage 1: reference points")
    parser.add_argument("command", choices=("kneser-ney", "ensembles", "summary"))
    args = parser.parse_args(argv)
    if args.command == "kneser-ney":
        result = run_kneser_ney()
        print(json.dumps({"nll": {r["order"]: round(r["nll"], 4) for r in result["orders"]},
                          "best_order": result["best_order"]}, indent=2))
    elif args.command == "ensembles":
        result = run_ensembles()
        print(json.dumps({"curve": result["curve"], "gain": result["gain"]}, indent=2))
    else:
        print(json.dumps(summary(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
