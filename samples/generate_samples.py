"""Generate names from the repository's best single model, for browsing.

The model is F2 of the recipe and capacity study, seed 0: an 8-layer Transformer of width 70 with
RMSNorm, SwiGLU and rotary positions, evaluated with the moving average of its weights (test NLL of
the ten seeds: 1.9333). Its checkpoint is published, so nothing is downloaded or trained here.

Usage (from the repository root)::

    python3 -m samples.generate_samples        # writes samples/out/: *.csv, summary.json and two .txt lists

Every setting draws ``SAMPLES`` names with its own fixed generator seed, so the same command always
gives the same names. Each CSV has one row per distinct name:

    name, count (how often it was drawn), length, status, nll_per_char

``status`` says where the name occurs in the dataset: ``new`` (nowhere in data/names.txt),
``train`` (in the training split, which the model learned from), or ``dev`` / ``test`` (only in a
held-out split, so the model "found" a real name it never saw). ``nll_per_char`` is −log P(name)
under the model at temperature 1, divided by letters + 1: low values are typical names, high
values unusual ones. Rows are sorted by status (new first), then alphabetically. Samples that
reached 15 characters without ending, and the rare empty sample (the end token drawn first), are
counted in the summary but not listed.

Two lists for browsing are written alongside, combining all settings:
``all_new_names.txt`` (every distinct new name, with the settings it was drawn in) and
``found_real_names.txt`` (real names drawn that occur only in dev or test).
"""
from __future__ import annotations

import csv
import json
import math
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from models.attention.transformer_v2 import TransformerV2Config, TransformerV2LanguageModel  # noqa: E402
from training.recipe_capacity_study.splits import standard_split  # noqa: E402
from utils.checkpoint import load_checkpoint  # noqa: E402
from utils.reproducibility import make_generator  # noqa: E402
from utils.vocabulary import Vocabulary  # noqa: E402

RUN = REPO / "results" / "experiments" / "recipe_capacity_study" / "stage6" / "19b98b775a7e" / "seed_0"
OUT = Path(__file__).resolve().parent / "out"
SAMPLES = 2000

# (file stem, temperature, top_k, top_p, generator seed); a lower temperature gives safer, more
# common names, a higher one stranger names; top-k and top-p cut off the unlikely characters.
SETTINGS = (
    ("temperature_0.6", 0.6, None, None, 1),
    ("temperature_0.8", 0.8, None, None, 2),
    ("temperature_1.0", 1.0, None, None, 3),
    ("temperature_1.2", 1.2, None, None, 4),
    ("temperature_1.4", 1.4, None, None, 5),
    ("top_k_5", 1.0, 5, None, 6),
    ("top_p_0.9", 1.0, None, 0.9, 7),
)


def load_model(run: Path = RUN) -> tuple[TransformerV2LanguageModel, Vocabulary]:
    """F2 seed 0 with its moving-average weights, and the training split's vocabulary."""
    vocab = Vocabulary.from_names(standard_split().train)
    cfg = json.loads((run / "config.json").read_text())["model"]
    model = TransformerV2LanguageModel(vocab, TransformerV2Config(**cfg), generator=make_generator(0))
    model.load_state_dict(load_checkpoint(run / "model_best_ema.pt", expected_kind="best")["model_state"])
    return model.eval(), vocab


def nll_per_char(model: TransformerV2LanguageModel, vocab: Vocabulary, names: list[str]) -> dict[str, float]:
    """−log P(name) / (letters + 1) under the model at temperature 1, for distinct names."""
    out = {}
    with torch.no_grad():
        for name in names:
            ids = vocab.encode(name)
            x = torch.tensor([[vocab.bos_id, *ids]])
            y = torch.tensor([*ids, vocab.eos_id])
            out[name] = float(F.cross_entropy(model(x)[0], y, reduction="sum")) / (len(name) + 1)
    return out


def status_of(name: str, splits: Any) -> str:
    for label, names in (("train", splits["train"]), ("dev", splits["dev"]), ("test", splits["test"])):
        if name in names:
            return label
    return "new"


ORDER = {"new": 0, "dev": 1, "test": 2, "train": 3}
NUMBER_WORDS = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight", 9: "nine"}


def write_lists(found: dict[str, dict[str, str]], out: Path) -> None:
    """``found`` maps each setting (in order) to {name: status}. Writes the two browsing lists."""
    new: dict[str, list[str]] = {}
    real: set[str] = set()
    for stem, statuses in found.items():
        for name, status in statuses.items():
            if status == "new":
                new.setdefault(name, []).append(stem)
            elif status in ("dev", "test"):
                real.add(name)
    n = len(found)
    with open(out / "all_new_names.txt", "w") as fh:
        fh.write(f"{len(new)} distinct new names (not anywhere in data/names.txt), "
                 f"from all {NUMBER_WORDS.get(n, str(n))} settings.\n")
        fh.write("Format: name    settings it was drawn in\n\n")
        for name in sorted(new):
            fh.write(f"{name:<18}{', '.join(new[name])}\n")
    with open(out / "found_real_names.txt", "w") as fh:
        fh.write(f"{len(real)} real names the model generated without ever seeing them (only in dev or test).\n\n")
        for name in sorted(real):
            fh.write(f"{name}\n")


def generate(model: TransformerV2LanguageModel, vocab: Vocabulary, n: int = SAMPLES,
             settings: tuple = SETTINGS, out: Path = OUT) -> dict[str, Any]:
    split = standard_split()
    splits = {"train": set(split.train), "dev": set(split.dev), "test": set(split.test)}
    out.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {"model": "F2 seed 0 (recipe and capacity study), moving-average weights",
                               "checkpoint": str(RUN.relative_to(REPO)) + "/model_best_ema.pt",
                               "samples_per_setting": n, "settings": {}}
    statuses: dict[str, dict[str, str]] = {}
    for stem, temperature, top_k, top_p, seed in settings:
        drawn = model.generate(n, generator=make_generator(seed), temperature=temperature, top_k=top_k, top_p=top_p)
        finished = Counter(s.text for s in drawn if s.finished and s.text)
        empty = sum(1 for s in drawn if s.finished and not s.text)
        nll = nll_per_char(model, vocab, list(finished))
        rows = sorted(((name, finished[name], len(name), status_of(name, splits), nll[name]) for name in finished),
                      key=lambda r: (ORDER[r[3]], r[0]))
        with open(out / f"{stem}.csv", "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["name", "count", "length", "status", "nll_per_char"])
            for name, count, length, status, v in rows:
                w.writerow([name, count, length, status, f"{v:.3f}"])
        statuses[stem] = {name: status for name, _, _, status, _ in rows}
        by_status = Counter()
        for name, count, _, status, _ in rows:
            by_status[status] += count
        total = sum(finished.values())
        summary["settings"][stem] = {
            "temperature": temperature, "top_k": top_k, "top_p": top_p, "generator_seed": seed,
            "finished": total, "empty": empty, "unfinished": n - total - empty, "distinct": len(finished),
            "share_new": by_status["new"] / total if total else math.nan,
            "share_in_training": by_status["train"] / total if total else math.nan,
            "share_only_in_dev_or_test": (by_status["dev"] + by_status["test"]) / total if total else math.nan,
            "mean_length": sum(len(s.text) for s in drawn if s.finished and s.text) / total if total else math.nan}
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    write_lists(statuses, out)
    return summary


def main() -> int:
    model, vocab = load_model()
    summary = generate(model, vocab)
    for stem, s in summary["settings"].items():
        print(f"{stem:>16}: {s['distinct']:>5} distinct names, {s['share_new']:.0%} new, "
              f"{s['share_in_training']:.0%} in training, mean length {s['mean_length']:.1f}")
    print(f"written to {OUT.relative_to(REPO)}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
