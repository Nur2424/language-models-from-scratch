"""Stage 6 of the recipe and capacity study: confirmation and the final test (``STAGE6_SPEC.md``).

Commands, in order (run from the repository root)::

    python3 -m training.recipe_capacity_study.stage6 preregister   # records the specification's hash, once
    python3 -m training.recipe_capacity_study.sweep run training/recipe_capacity_study/configs/stage6.yaml
    python3 -m training.recipe_capacity_study.stage6 kneser_ney    # order 5 refitted on train
    python3 -m training.recipe_capacity_study.stage6 dev           # every arm on dev (S5)
    python3 -m training.recipe_capacity_study.stage6 freeze        # hashes; no test access
    python3 -m training.recipe_capacity_study.stage6 test          # the only test evaluation, once
    python3 -m training.recipe_capacity_study.stage6 summary       # C1–C2 with Holm, S1–S4

Every command checks that ``STAGE6_SPEC.md`` still has its pre-registered hash. ``test`` is the only
code of the study that reads the test split.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch

from models.attention.transformer import TransformerLanguageModel
from models.attention.transformer_v2 import TransformerV2Config, TransformerV2LanguageModel
from models.statistical.kneser_ney import KneserNey
from training.recipe_capacity_study import sweep as sw
from training.recipe_capacity_study.evaluation import _target_log_probs, per_name_nll
from training.recipe_capacity_study.splits import MAX_LEN, load_study_data, standard_split
from utils.checkpoint import load_checkpoint
from utils.data import file_sha256, make_next_token_sequences
from utils.io import atomic_write_json, read_json
from utils.paths import REPO_ROOT
from utils.reproducibility import make_generator

SPEC = sw.STUDY_DIR / "STAGE6_SPEC.md"
STAGE = "stage6"                       # the sweep's folder: F1 and F2 runs
OUT = "stage6_final"                   # pre-registration, KN, dev, freeze and test records
PUBLISHED = REPO_ROOT / "results" / "experiments" / "transformer_study"
SEEDS = tuple(range(10))
KN_ORDER = 5
SESOI = 0.01
ALPHA = 0.025                          # one-sided; equal to requiring the two-sided 95% interval below −0.01
GATE = 1e-10                           # B must reproduce its published test NLL to this (absolute)
DEV_TOLERANCE = 1e-9                   # relative; recomputed dev NLL against the run record
BOOTSTRAP = 10_000
BOOTSTRAP_SEED = 6
CODE_FILES = (
    "models/attention/transformer.py", "models/attention/transformer_v2.py", "models/statistical/kneser_ney.py",
    "training/recipe_capacity_study/stage6.py", "training/recipe_capacity_study/evaluation.py",
    "training/recipe_capacity_study/splits.py", "training/recipe_capacity_study/recipe.py",
    "utils/data.py", "utils/vocabulary.py", "utils/checkpoint.py",
)
F1_SHAPE = (1, 42)
F2_SHAPE = (8, 70)


# =================================================================== pre-registration
def preregister(root: Path = sw.RESULTS, spec: Path = SPEC) -> dict[str, Any]:
    text = spec.read_text()
    if "\nStatus: approved." not in text:
        raise SystemExit(f"{spec.name} is not marked approved")
    path = root / OUT / "preregistration.json"
    if path.exists():
        raise SystemExit(f"{path} exists: Stage 6 is already pre-registered")
    out = {"spec": spec.name, "spec_sha256": file_sha256(spec)}
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "x") as fh:
        json.dump(out, fh, indent=1)
    atomic_write_json(root / OUT / "stage.json", {"stage": OUT, "budget": "stage6"})
    return out


def check_preregistration(root: Path = sw.RESULTS, spec: Path = SPEC) -> str:
    path = root / OUT / "preregistration.json"
    if not path.is_file():
        raise SystemExit("Stage 6 is not pre-registered: run 'stage6 preregister' first")
    recorded = read_json(path)["spec_sha256"]
    if file_sha256(spec) != recorded:
        raise SystemExit(f"{spec.name} changed since its pre-registration")
    return recorded


def _add_offline_cpu(root: Path, seconds: float) -> None:
    path = root / OUT / "offline_cpu.json"
    before = read_json(path)["cpu_seconds"] if path.is_file() else 0.0
    atomic_write_json(path, {"cpu_seconds": before + seconds})
    sw.write_ledger(root)


# =================================================================== loading the arms
def _runs(root: Path) -> dict[str, list[Path]]:
    """F1 and F2 run folders by seed, found by shape in the sweep's stage declaration."""
    meta = read_json(root / STAGE / "stage.json")
    out: dict[str, list[Path]] = {}
    for key, arm in meta["arms"].items():
        shape = (arm["model"]["num_layers"], arm["model"]["d_model"])
        label = {F1_SHAPE: "F1", F2_SHAPE: "F2"}[shape]
        out[label] = [root / STAGE / key / f"seed_{s}" for s in SEEDS]
    if set(out) != {"F1", "F2"}:
        raise SystemExit("stage6 must declare exactly the F1 and F2 arms")
    return out


def load_f(run: Path, vocab: Any, kind: str) -> TransformerV2LanguageModel:
    """A trained F run's best checkpoint: kind "best" (raw weights) or "best_ema"."""
    cfg = read_json(run / "config.json")
    model = TransformerV2LanguageModel(vocab, TransformerV2Config(**cfg["model"]), generator=make_generator(0))
    model.load_state_dict(load_checkpoint(run / f"model_{kind}.pt", expected_kind="best")["model_state"])
    return model.eval()


def load_b(seed: int, vocab: Any, published: Path = PUBLISHED) -> TransformerLanguageModel:
    return TransformerLanguageModel.from_checkpoint(published / "final" / "gpt2_style" / f"seed_{seed}" / "model_best.pt",
                                                    expected_vocab=vocab, expected_variant="gpt2_style").eval()


def checkpoints(root: Path, published: Path = PUBLISHED) -> dict[str, list[Path]]:
    """Every checkpoint the test pass uses, by arm."""
    runs = _runs(root)
    return {"B": [published / "final" / "gpt2_style" / f"seed_{s}" / "model_best.pt" for s in SEEDS],
            "F1": [r / "model_best.pt" for r in runs["F1"]],
            "F1_ema": [r / "model_best_ema.pt" for r in runs["F1"]],
            "F2": [r / "model_best_ema.pt" for r in runs["F2"]]}


def _rel(p: Path) -> str:
    """A path relative to the repository when it lies inside it (records stay portable)."""
    try:
        return str(p.resolve().relative_to(REPO_ROOT))
    except ValueError:
        return str(p.resolve())


def kn_counts_sha256(kn: KneserNey) -> str:
    """SHA-256 of the fitted counts and discounts, in a canonical order."""
    body = {"order": kn.order, "discounts": [list(d) for d in kn.discounts[1:]],
            "adjusted": [sorted((list(h), sorted(ws.items())) for h, ws in kn.adjusted[k].items())
                         for k in range(1, kn.order + 1)]}
    return hashlib.sha256(json.dumps(body, separators=(",", ":")).encode()).hexdigest()


def fit_kn(names: Sequence[str], vocab: Any) -> KneserNey:
    return KneserNey.fit(list(names), vocab, KN_ORDER)


def kn_per_name(kn: KneserNey, names: Sequence[str]) -> torch.Tensor:
    """−log P(name) under Kneser-Ney for every name (its letters and the final EOS), float64."""
    bos, eos = kn.vocab.bos_id, kn.vocab.eos_id
    out = []
    for name in names:
        history, total = [bos], 0.0
        for w in kn.vocab.encode(name) + [eos]:
            total -= math.log(kn.distribution(history)[w])
            history.append(w)
        out.append(total)
    return torch.tensor(out, dtype=torch.float64)


def ensemble_per_name(models: Sequence[torch.nn.Module], seqs: Any, batch_size: int = 1024) -> torch.Tensor:
    """−log of the members' mean probability of each name, float64 [N]. The average is taken per
    target, as in ``evaluate_ensemble``, so the per-name sums add up to its NLL."""
    out = []
    with torch.no_grad():
        for start in range(0, seqs.inputs.shape[0], batch_size):
            x, y = seqs.inputs[start:start + batch_size], seqs.targets[start:start + batch_size]
            lp = torch.stack([_target_log_probs(m, x, y) for m in models])
            nll = -(torch.logsumexp(lp, dim=0) - math.log(len(models)))
            out.append((nll * seqs.mask[start:start + batch_size]).sum(1))
    return torch.cat(out)


# =================================================================== Kneser-Ney and dev
def kneser_ney(root: Path = sw.RESULTS, spec: Path = SPEC) -> dict[str, Any]:
    check_preregistration(root, spec)
    cpu0 = time.process_time()
    data = load_study_data("confirmation")
    kn = fit_kn(data.train_names, data.vocab)
    out = {"order": KN_ORDER, "fingerprint": kn.fingerprint(), "counts_sha256": kn_counts_sha256(kn),
           "dev": kn.evaluate(list(data.selection_names))["nll"]}
    atomic_write_json(root / OUT / "kneser_ney.json", out)
    _add_offline_cpu(root, time.process_time() - cpu0)
    return out


def _chars(names: Sequence[str]) -> int:
    return sum(len(n) + 1 for n in names)


def dev(root: Path = sw.RESULTS, spec: Path = SPEC, published: Path = PUBLISHED) -> dict[str, Any]:
    """Every arm on dev (S5). F runs are checked against their recorded best dev NLL."""
    check_preregistration(root, spec)
    cpu0 = time.process_time()
    data = load_study_data("confirmation")
    runs = _runs(root)
    out: dict[str, Any] = {"B": [], "F1": [], "F1_ema": [], "F2": []}
    for s in SEEDS:
        out["B"].append(float(per_name_nll(load_b(s, data.vocab, published), data.selection).sum()) / _chars(data.selection_names))
    f2_models = []
    for label, kind, field in (("F1", "best", "best_selection_nll"), ("F1_ema", "best_ema", "best_ema_selection_nll"),
                               ("F2", "best_ema", "best_ema_selection_nll")):
        for run in runs[label[:2]]:
            status = read_json(run / "status.json")
            if status["status"] != "completed":
                raise SystemExit(f"{run}: status {status['status']!r}, not completed")
            model = load_f(run, data.vocab, kind)
            value = float(per_name_nll(model, data.selection).sum()) / _chars(data.selection_names)
            if abs(value - status[field]) > DEV_TOLERANCE * status[field]:
                raise SystemExit(f"{run}: dev NLL {value!r} differs from the recorded {status[field]!r}")
            out[label].append(value)
            if label == "F2":
                f2_models.append(model)
    out["E"] = float(ensemble_per_name(f2_models, data.selection).sum()) / _chars(data.selection_names)
    kn_path = root / OUT / "kneser_ney.json"
    out["KN"] = read_json(kn_path)["dev"] if kn_path.is_file() else None
    out["means"] = {k: (statistics.fmean(v) if isinstance(v, list) else v) for k, v in out.items()}
    atomic_write_json(root / OUT / "dev.json", out)
    _add_offline_cpu(root, time.process_time() - cpu0)
    return out["means"]


# =================================================================== freeze and the test pass
def freeze(root: Path = sw.RESULTS, spec: Path = SPEC, published: Path = PUBLISHED) -> dict[str, Any]:
    prereg = check_preregistration(root, spec)
    path = root / OUT / "freeze.json"
    if path.exists():
        raise SystemExit(f"{path} exists: Stage 6 is already frozen")
    for name in ("kneser_ney.json", "dev.json"):
        if not (root / OUT / name).is_file():
            raise SystemExit(f"run 'stage6 {name.split('.')[0]}' before the freeze")
    ckpts = {arm: [{"path": _rel(p), "sha256": file_sha256(p)} for p in paths]
             for arm, paths in checkpoints(root, published).items()}
    out = {"spec_sha256": prereg, "checkpoints": ckpts, "kneser_ney": read_json(root / OUT / "kneser_ney.json"),
           "code_sha256": {f: file_sha256(REPO_ROOT / f) for f in CODE_FILES},
           "published_result_sha256": file_sha256(published / "test_evaluation" / "result.json")}
    with open(path, "x") as fh:
        json.dump(out, fh, indent=1, sort_keys=True)
    return {"frozen": sum(len(v) for v in ckpts.values()), "spec_sha256": prereg}


def _verify_freeze(fz: dict[str, Any], published: Path) -> None:
    bad = [f for f, h in fz["code_sha256"].items() if file_sha256(REPO_ROOT / f) != h]
    if bad:
        raise SystemExit(f"code changed since the freeze: {bad}")
    if file_sha256(published / "test_evaluation" / "result.json") != fz["published_result_sha256"]:
        raise SystemExit("the published Transformer study result changed since the freeze")
    for arm, items in fz["checkpoints"].items():
        for c in items:
            if file_sha256(REPO_ROOT / c["path"]) != c["sha256"]:
                raise SystemExit(f"{arm}: {c['path']} changed since the freeze")


def test(root: Path = sw.RESULTS, spec: Path = SPEC, published: Path = PUBLISHED) -> dict[str, Any]:
    """The one test evaluation. Refuses a second time, a changed freeze or a failed B gate."""
    check_preregistration(root, spec)
    fpath, rpath = root / OUT / "freeze.json", root / OUT / "test_result.json"
    if not fpath.is_file():
        raise SystemExit("no freeze.json: run 'stage6 freeze' first")
    if rpath.exists():
        raise SystemExit("test_result.json exists: the test split has already been evaluated (one time only)")
    fz = read_json(fpath)
    _verify_freeze(fz, published)
    cpu0 = time.process_time()
    main = standard_split()
    data = load_study_data("confirmation")
    vocab, names = data.vocab, list(main.test)                       # the only place the test split is read
    unknown = vocab.unknown_chars(names)
    if unknown:
        raise SystemExit(f"test names contain characters outside the vocabulary: {dict(unknown)}")
    seqs = make_next_token_sequences(names, vocab, max_len=MAX_LEN)
    chars = _chars(names)
    pub = read_json(published / "test_evaluation" / "result.json")["per_seed"]["gpt2_style"]
    per_name: dict[str, list[list[float]]] = {}
    per_seed: dict[str, list[float]] = {}
    for s in SEEDS:                                                    # the B gate comes first
        v = per_name_nll(load_b(s, vocab, published), seqs)
        nll = float(v.sum()) / chars
        if abs(nll - pub[str(s)]["test_nll"]) > GATE or seqs.num_targets != pub[str(s)]["test_count"]:
            raise SystemExit(f"B gate: seed {s} test NLL {nll!r} differs from the published {pub[str(s)]['test_nll']!r}")
        per_name.setdefault("B", []).append(v.tolist())
        per_seed.setdefault("B", []).append(nll)
    f2_models = []
    for arm in ("F1", "F1_ema", "F2"):
        for c in fz["checkpoints"][arm]:
            run = REPO_ROOT / Path(c["path"]).parent
            model = load_f(run, vocab, "best" if arm == "F1" else "best_ema")
            v = per_name_nll(model, seqs)
            per_name.setdefault(arm, []).append(v.tolist())
            per_seed.setdefault(arm, []).append(float(v.sum()) / chars)
            if arm == "F2":
                f2_models.append(model)
    e = ensemble_per_name(f2_models, seqs)
    data_kn = fit_kn(data.train_names, vocab)
    if kn_counts_sha256(data_kn) != fz["kneser_ney"]["counts_sha256"]:
        raise SystemExit("the refitted Kneser-Ney counts differ from the frozen ones")
    kn = kn_per_name(data_kn, names)
    out = {"freeze_sha256": file_sha256(fpath), "test_names": len(names), "test_chars": chars,
           "name_chars": [len(n) + 1 for n in names],
           "per_seed": per_seed, "E": float(e.sum()) / chars, "KN": float(kn.sum()) / chars,
           "per_name": {**per_name, "E": [e.tolist()], "KN": [kn.tolist()]}}
    with open(rpath, "x") as fh:
        json.dump(out, fh)
    _add_offline_cpu(root, time.process_time() - cpu0)
    return {"per_seed_means": {k: statistics.fmean(v) for k, v in per_seed.items()}, "E": out["E"], "KN": out["KN"]}


# =================================================================== statistics (§3)
def paired(a: Sequence[float], b: Sequence[float]) -> dict[str, Any]:
    """a − b by seed: mean, SE, two-sided 95% t interval, and the one-sided p of H0: Δ ≥ −SESOI."""
    from scipy import stats
    d = [x - y for x, y in zip(a, b, strict=True)]
    n = len(d)
    mean, se = statistics.fmean(d), statistics.stdev(d) / math.sqrt(n)
    t975 = float(stats.t.ppf(0.975, n - 1))
    p = float(stats.t.cdf((mean + SESOI) / se, n - 1))
    return {"mean": mean, "se": se, "ci95": [mean - t975 * se, mean + t975 * se], "p_below_minus_sesoi": p,
            "seeds_better": sum(x < 0 for x in d), "n": n}


def holm(pvalues: dict[str, float], alpha: float = ALPHA) -> dict[str, dict[str, Any]]:
    """Holm's step-down procedure: adjusted p-values and rejections at family level ``alpha``."""
    order = sorted(pvalues, key=lambda k: (pvalues[k], k))
    m, out, running, stop = len(order), {}, 0.0, False
    for i, k in enumerate(order):
        running = max(running, min(1.0, (m - i) * pvalues[k]))
        reject = not stop and pvalues[k] <= alpha / (m - i)
        stop = stop or not reject
        out[k] = {"p": pvalues[k], "p_holm": running, "reject": bool(reject)}
    return out


def bootstrap(a: Sequence[float], b: Sequence[float], chars: Sequence[int], n: int = BOOTSTRAP,
              seed: int = BOOTSTRAP_SEED) -> dict[str, Any]:
    """Per-character difference Σa − Σb over Σ chars, with a 95% percentile interval from resampling
    names with replacement (fixed seed)."""
    a_t, b_t = torch.tensor(a, dtype=torch.float64), torch.tensor(b, dtype=torch.float64)
    c_t = torch.tensor(chars, dtype=torch.float64)
    point = float((a_t - b_t).sum() / c_t.sum())
    g = torch.Generator().manual_seed(seed)
    idx = torch.randint(len(a), (n, len(a)), generator=g)
    diffs = ((a_t - b_t)[idx].sum(1) / c_t[idx].sum(1)).sort().values
    lo, hi = diffs[int(0.025 * n)], diffs[int(0.975 * n) - 1]
    return {"mean": point, "ci95": [float(lo), float(hi)], "resamples": n, "seed": seed}


# §4, written before any run: (low, high) of each predicted difference (negative = the first arm is better)
PREDICTIONS = {"C1 (F2 − B)": (-0.12, -0.08), "C2 (F1 − B)": (-0.03, -0.01), "S1 (E − mean F2)": (-0.03, -0.01),
               "S2 (KN − B)": (-0.02, -0.005), "S2 (KN − F2)": (0.08, 0.11)}


def _seed_mean(rows: list[list[float]]) -> list[float]:
    return [statistics.fmean(col) for col in zip(*rows)]


def summary(root: Path = sw.RESULTS, spec: Path = SPEC) -> dict[str, Any]:
    check_preregistration(root, spec)
    out: dict[str, Any] = {}
    if (root / OUT / "dev.json").is_file():
        out["dev"] = read_json(root / OUT / "dev.json")["means"]
    rpath = root / OUT / "test_result.json"
    if not rpath.is_file():
        out["test"] = "not evaluated"
        return out
    r = read_json(rpath)
    ps, pn, chars = r["per_seed"], r["per_name"], r["name_chars"]
    c1, c2 = paired(ps["F2"], ps["B"]), paired(ps["F1"], ps["B"])
    h = holm({"C1": c1["p_below_minus_sesoi"], "C2": c2["p_below_minus_sesoi"]})
    out["test"] = {k: {"mean": statistics.fmean(v), "se": statistics.stdev(v) / math.sqrt(len(v))}
                   for k, v in ps.items()} | {"E": r["E"], "KN": r["KN"]}
    out["primary"] = {"C1 (F2 − B)": {**c1, **h["C1"]}, "C2 (F1 − B)": {**c2, **h["C2"]}}
    f2_mean, b_mean = _seed_mean(pn["F2"]), _seed_mean(pn["B"])
    out["secondary"] = {
        "S1 (E − mean F2)": bootstrap(pn["E"][0], f2_mean, chars),
        "S2 (KN − B)": bootstrap(pn["KN"][0], b_mean, chars),
        "S2 (KN − F2)": bootstrap(pn["KN"][0], f2_mean, chars),
        "S3 (F1 EMA − F1)": paired(ps["F1_ema"], ps["F1"]),
        "S4 (F2 − F1)": paired(ps["F2"], ps["F1"]),
    }
    found = {**out["primary"], **out["secondary"]}
    out["predictions"] = {k: {"range": list(r), "result": found[k]["mean"], "held": r[0] <= found[k]["mean"] <= r[1]}
                          for k, r in PREDICTIONS.items()}
    atomic_write_json(root / OUT / "summary.json", out)
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Stage 6: confirmation and the final test")
    parser.add_argument("command", choices=("preregister", "kneser_ney", "dev", "freeze", "test", "summary"))
    args = parser.parse_args(argv)
    fn = {"preregister": preregister, "kneser_ney": kneser_ney, "dev": dev, "freeze": freeze, "test": test,
          "summary": summary}[args.command]
    with sw.study_lock(sw.RESULTS):
        print(json.dumps(fn(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
