"""Stage 5 of the recipe and capacity study: tokenization (``STAGE5_SPEC.md``).

Commands (run from the repository root)::

    python3 -m training.recipe_capacity_study.stage5 tokenizers    # train and save the five tokenizers
    python3 -m training.recipe_capacity_study.sweep run training/recipe_capacity_study/configs/stage5a_<name>.yaml
    python3 -m training.recipe_capacity_study.stage5 secondary     # sum over all segmentations (§2)
    python3 -m training.recipe_capacity_study.stage5 lengths       # NLL per character by name length (§2)
    python3 -m training.recipe_capacity_study.stage5 summary       # Step A scores and the Step B decision (§3)

Scores are NLL per character on inner-val: a run's best token-level NLL × its number of targets ÷
Σ (letters + 1). Epochs are chosen by token-level NLL, which ranks them exactly as per-character
NLL does, since the number of characters is fixed.
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import time
from collections import Counter
from pathlib import Path
from typing import Any

import torch

from models.attention.transformer_v2 import TransformerV2Config, TransformerV2LanguageModel
from training.recipe_capacity_study import sweep as sw
from training.recipe_capacity_study import tokenizers as tk
from training.recipe_capacity_study.evaluation import per_char_all_segmentations, per_char_by_length, \
    per_char_canonical, per_name_nll
from training.recipe_capacity_study.splits import load_study_data, load_token_view
from utils.checkpoint import load_checkpoint
from utils.io import atomic_write_json, read_json
from utils.reproducibility import make_generator

TOKENIZERS = (("bpe", 64), ("bpe", 128), ("bpe", 256), ("unigram", 128), ("unigram", 256))
CHAR_STAGE = "stage5a_char"
BUDGET_KEY = "stage5"
FLOOR = 0.003
RARE = 10


def name_of(kind: str, size: int) -> str:
    return f"{kind}_{size}"


def token_stage(name: str) -> str:
    return f"stage5a_{name}"


# =================================================================== tokenizers (§1)
def tokenizer_statistics(vocab: tk.TokenVocabulary, train: tuple[str, ...], selection: tuple[str, ...]
                         ) -> dict[str, Any]:
    train_counts: Counter = Counter()
    for n in train:
        train_counts.update(vocab.encode(n))
    sel_tokens = [t for n in selection for t in vocab.encode(n)]
    letters_train, letters_sel = sum(map(len, train)), sum(map(len, selection))
    by_len: dict[int, list[int]] = {}
    for n in selection:
        by_len.setdefault(len(n), []).append(len(vocab.encode(n)))
    return {"size": vocab.num_classes, "learned_tokens": vocab.num_classes - 27,
            "tokens_per_name_train": sum(train_counts.values()) / len(train),
            "tokens_per_name_inner_val": len(sel_tokens) / len(selection),
            "letters_per_token_inner_val": letters_sel / len(sel_tokens),
            "letters_per_token_train": letters_train / sum(train_counts.values()),
            "rare_token_share_inner_val": sum(1 for t in sel_tokens if train_counts[t] < RARE) / len(sel_tokens),
            "max_tokens_per_name": max(len(vocab.encode(n)) for n in (*train, *selection)),
            "tokens_per_name_by_length": {k: statistics.fmean(v) for k, v in sorted(by_len.items())}}


def build_tokenizers(root: Path = sw.RESULTS) -> dict[str, Any]:
    folder = root / "stage5_tokenizers"
    with sw.study_lock(root):
        data = load_study_data("search")
        cpu0 = time.process_time()
        out = {}
        for kind, size in TOKENIZERS:
            vocab = tk.train(kind, data.train_names, size)
            stats = tokenizer_statistics(vocab, data.train_names, data.selection_names)
            atomic_write_json(folder / f"{name_of(kind, size)}.json",
                              {"vocabulary": vocab.to_dict(), "sha256": vocab.sha256(), "statistics": stats,
                               "trained_on": data.fingerprint()["train_sha256"]})
            out[name_of(kind, size)] = stats
        atomic_write_json(folder / "stage.json", {"stage": "stage5_tokenizers", "budget": BUDGET_KEY})
        atomic_write_json(folder / "offline_cpu.json", {"cpu_seconds": time.process_time() - cpu0})
        sw.write_ledger(root)
    return out


# =================================================================== Step A scores (§3)
def _runs(stage_name: str, root: Path) -> list[Path]:
    meta = read_json(root / stage_name / "stage.json")
    (key,) = meta["arms"]
    return [root / stage_name / key / f"seed_{s}" for s in meta["seeds"]]


def per_char_scores(run: Path) -> dict[str, float] | None:
    """Best raw and best EMA inner-val NLL of a finished run, per character."""
    st_path = run / "status.json"
    if not st_path.is_file() or read_json(st_path)["status"] != "completed":
        return None
    st, cfg = read_json(st_path), read_json(run / "config.json")["data"]
    scale = cfg["selection_targets"] / cfg.get("selection_chars", cfg["selection_targets"])
    return {"raw": st["best_selection_nll"] * scale, "ema": st["best_ema_selection_nll"] * scale}


def _paired(a: list[float], b: list[float]) -> dict[str, Any]:
    d = [x - y for x, y in zip(a, b)]
    se = statistics.stdev(d) / math.sqrt(len(d))
    return {"mean": statistics.fmean(d), "se": se, "margin": max(FLOOR, 2 * se), "per_seed": d}


def step_a(root: Path = sw.RESULTS) -> dict[str, Any]:
    arms = {"char": CHAR_STAGE, **{name_of(k, s): token_stage(name_of(k, s)) for k, s in TOKENIZERS}}
    scores: dict[str, Any] = {}
    for label, stage in arms.items():
        if not (root / stage / "stage.json").is_file():
            scores[label] = None
            continue
        per = [per_char_scores(r) for r in _runs(stage, root)]
        scores[label] = None if not all(per) else {
            "ema": [p["ema"] for p in per], "raw": [p["raw"] for p in per],
            "mean_ema": statistics.fmean(p["ema"] for p in per), "mean_raw": statistics.fmean(p["raw"] for p in per)}
    out: dict[str, Any] = {"scores": scores, "complete": all(v is not None for v in scores.values())}
    if not out["complete"]:
        return out
    vs_char = {k: _paired(v["ema"], scores["char"]["ema"]) for k, v in scores.items() if k != "char"}
    best = min(vs_char, key=lambda k: scores[k]["mean_ema"])
    out["versus_char"] = vs_char
    out["best_tokenizer"] = best
    out["step_b"] = -vs_char[best]["mean"] > vs_char[best]["margin"]
    return out


# =================================================================== secondary metric (§2)
def _model_from(run: Path, vocab: Any, kind: str = "best_ema") -> TransformerV2LanguageModel:
    cfg = read_json(run / "config.json")
    model = TransformerV2LanguageModel(vocab, TransformerV2Config(**cfg["model"]), generator=make_generator(0))
    model.load_state_dict(load_checkpoint(run / f"model_{kind}.pt", expected_kind="best")["model_state"])
    return model.eval()


def secondary(root: Path = sw.RESULTS) -> dict[str, Any]:
    with sw.study_lock(root):
        cpu0 = time.process_time()
        out = {}
        for kind, size in TOKENIZERS:
            name = name_of(kind, size)
            vocab = tk.TokenVocabulary.from_dict(read_json(root / "stage5_tokenizers" / f"{name}.json")["vocabulary"])
            data = load_token_view(vocab, name)
            rows = []
            for run in _runs(token_stage(name), root):
                model = _model_from(run, vocab)
                rows.append({"seed": run.name, "canonical": per_char_canonical(model, data.selection, data.selection_names),
                             **per_char_all_segmentations(model, data.selection_names, vocab)})
            out[name] = rows
        folder = root / "stage5_secondary"
        atomic_write_json(folder / "secondary.json", out)
        atomic_write_json(folder / "stage.json", {"stage": "stage5_secondary", "budget": BUDGET_KEY})
        atomic_write_json(folder / "offline_cpu.json", {"cpu_seconds": time.process_time() - cpu0})
        sw.write_ledger(root)
    return out


LENGTH_POOL = 10    # lengths 10 and above are pooled: few inner-val names each


def lengths(root: Path = sw.RESULTS) -> dict[str, Any]:
    """Per-character NLL (best EMA weights) by name length, seed-averaged, and each tokenizer minus
    characters, paired by seed. Lengths from LENGTH_POOL up are pooled."""
    with sw.study_lock(root):
        cpu0 = time.process_time()
        arms: dict[str, tuple[Any, Any]] = {"char": (None, CHAR_STAGE)}
        arms.update({name_of(k, s): (k, token_stage(name_of(k, s))) for k, s in TOKENIZERS})
        per_arm: dict[str, list[dict[int, dict[str, float]]]] = {}
        for label, (kind, stage) in arms.items():
            if kind is None:
                data = load_study_data("search")
                vocab = data.vocab
            else:
                vocab = tk.TokenVocabulary.from_dict(read_json(root / "stage5_tokenizers" / f"{label}.json")["vocabulary"])
                data = load_token_view(vocab, label)
            rows = []
            for run in _runs(stage, root):
                nll = per_name_nll(_model_from(run, vocab), data.selection)
                by_len = per_char_by_length(nll, data.selection_names)
                pooled = {L: v for L, v in by_len.items() if L < LENGTH_POOL}
                tail = [(v["nll"] * v["names"] * (L + 1), v["names"] * (L + 1), v["names"])
                        for L, v in by_len.items() if L >= LENGTH_POOL]
                if tail:
                    pooled[LENGTH_POOL] = {"nll": sum(t[0] for t in tail) / sum(t[1] for t in tail),
                                           "names": sum(t[2] for t in tail)}
                rows.append(pooled)
            per_arm[label] = rows
        out: dict[str, Any] = {"pooled_from": LENGTH_POOL, "arms": {}, "versus_char": {}}
        for label, rows in per_arm.items():
            out["arms"][label] = {L: {"nll": statistics.fmean(r[L]["nll"] for r in rows), "names": rows[0][L]["names"]}
                                  for L in rows[0]}
            if label != "char":
                out["versus_char"][label] = {L: statistics.fmean(r[L]["nll"] - c[L]["nll"]
                                                                 for r, c in zip(rows, per_arm["char"]))
                                             for L in rows[0]}
        folder = root / "stage5_lengths"
        atomic_write_json(folder / "lengths.json", out)
        atomic_write_json(folder / "stage.json", {"stage": "stage5_lengths", "budget": BUDGET_KEY})
        atomic_write_json(folder / "offline_cpu.json", {"cpu_seconds": time.process_time() - cpu0})
        sw.write_ledger(root)
    return out


def summary(root: Path = sw.RESULTS) -> dict[str, Any]:
    out = step_a(root)
    if (root / "stage5_tokenizers").is_dir():
        out["tokenizers"] = {p.stem: read_json(p)["statistics"] for p in sorted((root / "stage5_tokenizers").glob("*_*.json"))
                             if p.stem not in ("stage", "offline_cpu")}
    if (root / "stage5_secondary" / "secondary.json").is_file():
        out["secondary"] = read_json(root / "stage5_secondary" / "secondary.json")
    if (root / "stage5_lengths" / "lengths.json").is_file():
        out["lengths"] = read_json(root / "stage5_lengths" / "lengths.json")
    if out.get("complete"):
        atomic_write_json(root / CHAR_STAGE / "step_a.json", {k: out[k] for k in ("scores", "versus_char",
                                                                                   "best_tokenizer", "step_b")})
    out["stage5_cpu_hours"] = sw.write_ledger(root)["used_cpu_hours"].get(BUDGET_KEY)
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Stage 5: tokenization")
    parser.add_argument("command", choices=("tokenizers", "secondary", "lengths", "summary"))
    args = parser.parse_args(argv)
    fn = {"tokenizers": build_tokenizers, "secondary": secondary, "lengths": lengths, "summary": summary}[args.command]
    print(json.dumps(fn(), indent=2, default=lambda x: None))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
