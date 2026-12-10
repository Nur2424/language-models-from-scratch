"""Stage 7 of the recipe and capacity study: attribution, loss breakdowns, samples (``STAGE7_SPEC.md``).

Commands (run from the repository root)::

    python3 -m training.recipe_capacity_study.sweep run training/recipe_capacity_study/configs/stage7.yaml
    python3 -m training.recipe_capacity_study.stage7 attribution   # both paths, dev, seeds 0–2
    python3 -m training.recipe_capacity_study.stage7 breakdowns    # F2 − B on dev; test by name length
    python3 -m training.recipe_capacity_study.stage7 samples       # 1,000 names from B, F1 and F2
    python3 -m training.recipe_capacity_study.stage7 summary

Everything here is exploratory. No model is evaluated on the test split: the test breakdown by name
length is computed from the per-name values Stage 6 stored, and ``samples`` only checks generated
names for membership in the split lists.
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch

from models.recurrent.rnn_diagnostics import _clustered
from training.recipe_capacity_study import stage6 as s6
from training.recipe_capacity_study import sweep as sw
from training.recipe_capacity_study.evaluation import _target_log_probs
from training.recipe_capacity_study.splits import load_study_data, standard_split
from training.wavenet_study import context_buckets as cb
from utils.data import make_context_windows
from utils.io import atomic_write_json, read_json
from utils.reproducibility import make_generator

STAGE = "stage7"                      # the sweep's folder: A1, A2, A3
OUT = "stage7_analysis"
ATTRIBUTION_SEEDS = (0, 1, 2)
BREAKDOWN_SEEDS = tuple(range(10))
POSITION_POOL = 9                     # positions 9 and more pooled
LENGTH_POOL = 10                      # lengths 10 and more pooled
SAMPLES = 1000
SHOWN = 20
SAMPLE_SEED = 7


def _add_offline_cpu(root: Path, seconds: float) -> None:
    folder = root / OUT
    atomic_write_json(folder / "stage.json", {"stage": OUT, "budget": "stage7"})
    path = folder / "offline_cpu.json"
    before = read_json(path)["cpu_seconds"] if path.is_file() else 0.0
    atomic_write_json(path, {"cpu_seconds": before + seconds})
    sw.write_ledger(root)


def _mean_se(values: Sequence[float]) -> dict[str, float]:
    n = len(values)
    return {"mean": statistics.fmean(values), "se": statistics.stdev(values) / math.sqrt(n) if n > 1 else math.nan}


# =================================================================== attribution (§1)
def a_runs(root: Path) -> dict[str, dict[int, Path]]:
    """A1, A2, A3 run folders by seed, identified by their declared configuration."""
    meta = read_json(root / STAGE / "stage.json")
    out = {}
    for key, arm in meta["arms"].items():
        m, r = arm["model"], arm["recipe"]
        label = ("A3" if r["optimizer"] == "sgd" else "A2" if m["num_layers"] == 1
                 else "A1" if m["norm"] == "layernorm" else None)
        if label is None or label in out:
            raise SystemExit(f"stage7: unexpected arm {key}")
        out[label] = {s: root / STAGE / key / f"seed_{s}" for s in ATTRIBUTION_SEEDS}
    return out


def _score(run: Path, field: str) -> float | None:
    """A run's best dev NLL (raw: best_selection_nll; EMA: best_ema_selection_nll); None if it did
    not complete (a diverged run, for example)."""
    st = read_json(run / "status.json")
    return st[field] if st["status"] == "completed" else None


def points(root: Path = sw.RESULTS, published: Path = s6.PUBLISHED) -> dict[str, list[float | None]]:
    """Dev NLL of every attribution point, by seed 0–2."""
    f = s6._runs(root)
    a = a_runs(root)
    raw, ema = "best_selection_nll", "best_ema_selection_nll"
    return {
        "B": [read_json(published / "final" / "gpt2_style" / f"seed_{s}" / "metadata.json")["best_dev_nll"]
              for s in ATTRIBUTION_SEEDS],
        "F1": [_score(f["F1"][s], raw) for s in ATTRIBUTION_SEEDS],
        "A1_raw": [_score(a["A1"][s], raw) for s in ATTRIBUTION_SEEDS],
        "A1_ema": [_score(a["A1"][s], ema) for s in ATTRIBUTION_SEEDS],
        "A2": [_score(a["A2"][s], ema) for s in ATTRIBUTION_SEEDS],
        "A3": [_score(a["A3"][s], ema) for s in ATTRIBUTION_SEEDS],
        "F2_raw": [_score(f["F2"][s], raw) for s in ATTRIBUTION_SEEDS],
        "F2": [_score(f["F2"][s], ema) for s in ATTRIBUTION_SEEDS],
    }


FORWARD = (("recipe", "B", "F1"), ("size", "F1", "A1_raw"), ("architecture", "A1_raw", "F2_raw"),
           ("EMA", "F2_raw", "F2"))
REVERSE = (("EMA", "F2_raw"), ("architecture", "A1_ema"), ("size", "A2"), ("recipe", "A3"))


def _gain(before: list[float | None], after: list[float | None]) -> dict[str, Any]:
    """How much lower ``after`` is than ``before`` (positive = a gain), by seed; None where a run failed."""
    if any(v is None for v in (*before, *after)):
        return {"per_seed": None, "mean": None, "se": None, "note": "a run did not complete"}
    d = [b - a for b, a in zip(before, after, strict=True)]
    return {"per_seed": d, **_mean_se(d)}


def attribution(root: Path = sw.RESULTS, published: Path = s6.PUBLISHED) -> dict[str, Any]:
    p = points(root, published)
    forward = {part: _gain(p[a], p[b]) for part, a, b in FORWARD}
    reverse = {part: _gain(p[without], p["F2"]) for part, without in REVERSE}
    out = {"points": {k: {"per_seed": v, "mean": None if None in v else statistics.fmean(v)} for k, v in p.items()},
           "forward": forward, "reverse": reverse,
           "total": _gain(p["B"], p["F2"]),
           "path_difference": {part: (None if forward[part]["mean"] is None or reverse[part]["mean"] is None
                                      else reverse[part]["mean"] - forward[part]["mean"]) for part, _, _ in FORWARD}}
    atomic_write_json(root / OUT / "attribution.json", out)
    return out


# =================================================================== breakdowns (§2)
def per_target(model: torch.nn.Module, seqs: Any, batch_size: int = 1024) -> torch.Tensor:
    """NLL of every valid target, float64 [targets], rows in name order then position."""
    out = []
    with torch.no_grad():
        for start in range(0, seqs.inputs.shape[0], batch_size):
            x, y = seqs.inputs[start:start + batch_size], seqs.targets[start:start + batch_size]
            out.append(-_target_log_probs(model, x, y)[seqs.mask[start:start + batch_size]])
    return torch.cat(out)


def paired_groups(a: torch.Tensor, b: torch.Tensor, names: torch.Tensor,
                  groups: dict[str, torch.Tensor]) -> dict[str, dict[str, Any]]:
    """``a``, ``b``: [seeds, targets]. Per group: the mean of a − b over its targets (seed-averaged),
    the SE clustered by name and the seed SE, and how many seeds have a below b."""
    delta = (a - b).mean(0)
    out = {}
    for label, sel in groups.items():
        by_name: dict[int, list[float]] = {}
        for n, d in zip(names[sel].tolist(), delta[sel].tolist()):
            by_name.setdefault(n, []).append(d)
        c = _clustered(by_name)
        per_seed = [float((a[s] - b[s])[sel].mean()) for s in range(a.shape[0])]
        out[label] = {"targets": c["targets"], "names": c["names"], "mean": c["mean"], "se_name": c["se"],
                      "se_seed": _mean_se(per_seed)["se"], "seeds_a_lower": sum(v < 0 for v in per_seed),
                      "a_nll": float(a[:, sel].mean()), "b_nll": float(b[:, sel].mean())}
    return out


def dev_targets(data: Any) -> dict[str, torch.Tensor]:
    """Per dev target: its name's row, its position (characters read) and its name's length."""
    mask = data.selection.mask
    rows = torch.arange(mask.shape[0]).unsqueeze(1).expand_as(mask)[mask]
    pos = torch.arange(mask.shape[1]).unsqueeze(0).expand_as(mask)[mask]
    lengths = torch.tensor([len(n) for n in data.selection_names])[rows]
    return {"rows": rows, "positions": pos, "lengths": lengths}


def _ordinal_groups(values: torch.Tensor, pool: int, first: int = 0) -> dict[str, torch.Tensor]:
    out = {str(v): values == v for v in range(first, pool) if bool((values == v).any())}
    out[f"{pool}+"] = values >= pool
    return out


def frequency_labels(data: Any) -> tuple[list[str], dict[str, Any]]:
    """The WaveNet study's context-frequency category of every dev target (definitions from train and dev)."""
    train_w = make_context_windows(list(data.train_names), data.vocab, context_length=cb.CONTEXT_LENGTH)
    dev_w = make_context_windows(list(data.selection_names), data.vocab, context_length=cb.CONTEXT_LENGTH)
    definitions = cb.define_buckets(train_w, dev_w)
    assignment = cb.assign(definitions, dev_w, cb.count_train_contexts(train_w))
    return assignment["labels"]["frequency"], {"definition_sha256": definitions["definition_sha256"],
                                               "categories": definitions["frequency"]["categories"],
                                               "dev_targets": dev_w.targets}


def test_by_length(root: Path) -> dict[str, Any]:
    """F2 − B by name length on test, from Stage 6's stored per-name values (no test access)."""
    r = read_json(root / s6.OUT / "test_result.json")
    chars = r["name_chars"]
    lengths = [c - 1 for c in chars]
    keys = sorted({min(L, LENGTH_POOL) for L in lengths})
    out, check = {}, {}
    for arm in ("B", "F2"):
        check[arm] = [sum(v) / sum(chars) for v in r["per_name"][arm]]
    for k in keys:
        idx = [i for i, L in enumerate(lengths) if min(L, LENGTH_POOL) == k]
        c = sum(chars[i] for i in idx)
        per_arm = {arm: [sum(v[i] for i in idx) / c for v in r["per_name"][arm]] for arm in ("B", "F2")}
        d = [f - b for f, b in zip(per_arm["F2"], per_arm["B"], strict=True)]
        out[f"{k}+" if k == LENGTH_POOL else str(k)] = {
            "names": len(idx), "B": statistics.fmean(per_arm["B"]), "F2": statistics.fmean(per_arm["F2"]),
            "mean": statistics.fmean(d), "se_seed": _mean_se(d)["se"]}
    return {"by_length": out, "overall": {arm: statistics.fmean(v) for arm, v in check.items()}}


def breakdowns(root: Path = sw.RESULTS, published: Path = s6.PUBLISHED) -> dict[str, Any]:
    cpu0 = time.process_time()
    data = load_study_data("confirmation")
    f = s6._runs(root)
    seeds = BREAKDOWN_SEEDS
    b = torch.stack([per_target(s6.load_b(s, data.vocab, published), data.selection) for s in seeds])
    f2 = torch.stack([per_target(s6.load_f(f["F2"][i], data.vocab, "best_ema"), data.selection)
                      for i, _ in enumerate(seeds)])
    t = dev_targets(data)
    labels, freq_def = frequency_labels(data)
    if not torch.equal(freq_def.pop("dev_targets"), data.selection.targets[data.selection.mask]):
        raise SystemExit("context windows and dev sequences disagree on the order of targets")
    freq_groups = {c: torch.tensor([lab == c for lab in labels]) for c in ["unseen", *(
        x["id"] for x in freq_def["categories"] if x["id"] != "unseen")]}
    groups = {"position": _ordinal_groups(t["positions"], POSITION_POOL),
              "length": _ordinal_groups(t["lengths"], LENGTH_POOL, first=1),
              "frequency": freq_groups}
    out: dict[str, Any] = {"dev": {k: paired_groups(f2, b, t["rows"], g) for k, g in groups.items()},
                           "dev_all": paired_groups(f2, b, t["rows"], {"all": torch.ones_like(t["rows"], dtype=torch.bool)})["all"],
                           "frequency_definitions": freq_def, "test": test_by_length(root)}
    atomic_write_json(root / OUT / "breakdowns.json", out)
    _add_offline_cpu(root, time.process_time() - cpu0)
    return out


# =================================================================== samples (§3)
def samples(root: Path = sw.RESULTS, published: Path = s6.PUBLISHED) -> dict[str, Any]:
    cpu0 = time.process_time()
    data = load_study_data("confirmation")
    main = standard_split()
    train, held_out = set(main.train), set(main.dev) | set(main.test)        # membership only
    f = s6._runs(root)
    models = {"B": s6.load_b(0, data.vocab, published), "F1": s6.load_f(f["F1"][0], data.vocab, "best"),
              "F2": s6.load_f(f["F2"][0], data.vocab, "best_ema")}
    out = {}
    for arm, model in models.items():
        drawn = model.generate(SAMPLES, generator=make_generator(SAMPLE_SEED))
        names = [d.text for d in drawn if d.finished]
        novel = [n for n in names if n not in train]
        out[arm] = {"shown": [d.text for d in drawn[:SHOWN]], "finished": len(names),
                    "novel_share": len(novel) / len(names) if names else None,
                    "novel_in_dev_or_test_share": (sum(n in held_out for n in novel) / len(novel)) if novel else None,
                    "mean_length": statistics.fmean(len(n) for n in names) if names else None}
    out["reference"] = {"mean_length_train": statistics.fmean(len(n) for n in main.train), "seed": SAMPLE_SEED}
    atomic_write_json(root / OUT / "samples.json", out)
    _add_offline_cpu(root, time.process_time() - cpu0)
    return out


def summary(root: Path = sw.RESULTS) -> dict[str, Any]:
    out = {}
    for name in ("attribution", "breakdowns", "samples"):
        path = root / OUT / f"{name}.json"
        out[name] = read_json(path) if path.is_file() else "not run"
    if isinstance(out["breakdowns"], dict):
        out["breakdowns"].pop("frequency_definitions", None)
    out["stage7_cpu_hours"] = sw.write_ledger(root)["used_cpu_hours"].get("stage7")
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Stage 7: attribution, loss breakdowns and samples")
    parser.add_argument("command", choices=("attribution", "breakdowns", "samples", "summary"))
    args = parser.parse_args(argv)
    fn = {"attribution": attribution, "breakdowns": breakdowns, "samples": samples, "summary": summary}[args.command]
    with sw.study_lock(sw.RESULTS):
        print(json.dumps(fn(), indent=2, default=lambda x: None))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
