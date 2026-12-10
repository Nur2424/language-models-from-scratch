"""Tests for samples/generate_samples.py: reproducible samples, correct flags and scores."""
import csv
import json

import pytest

from models.attention.transformer_v2 import TransformerV2Config, TransformerV2LanguageModel
from samples import generate_samples as gs
from training.recipe_capacity_study.evaluation import per_name_nll
from training.recipe_capacity_study.splits import MAX_LEN, standard_split
from utils.data import make_next_token_sequences
from utils.reproducibility import make_generator
from utils.vocabulary import Vocabulary


@pytest.fixture(scope="module")
def small():
    vocab = Vocabulary.from_names(standard_split().train)
    model = TransformerV2LanguageModel(vocab, TransformerV2Config(d_model=12, num_layers=1, num_heads=3),
                                       generator=make_generator(0)).eval()
    return model, vocab


def test_files_are_reproducible_and_valid(small, tmp_path):
    model, vocab = small
    settings = (("t1", 1.0, None, None, 3), ("k5", 1.0, 5, None, 4))
    a = gs.generate(model, vocab, n=200, settings=settings, out=tmp_path / "a")
    b = gs.generate(model, vocab, n=200, settings=settings, out=tmp_path / "b")
    assert a == b
    for stem in ("t1", "k5"):
        assert (tmp_path / "a" / f"{stem}.csv").read_bytes() == (tmp_path / "b" / f"{stem}.csv").read_bytes()
        rows = list(csv.DictReader(open(tmp_path / "a" / f"{stem}.csv")))
        s = a["settings"][stem]
        assert sum(int(r["count"]) for r in rows) == s["finished"] and len(rows) == s["distinct"]
        assert s["finished"] + s["empty"] + s["unfinished"] == 200
        assert all(r["name"] and set(r["name"]) <= set("abcdefghijklmnopqrstuvwxyz") for r in rows)
        assert [gs.ORDER[r["status"]] for r in rows] == sorted(gs.ORDER[r["status"]] for r in rows)
    assert json.loads((tmp_path / "a" / "summary.json").read_text()) == json.loads(json.dumps(a))
    # the browsing lists agree with the CSV files
    new, real = {}, set()
    for stem in ("t1", "k5"):
        for r in csv.DictReader(open(tmp_path / "a" / f"{stem}.csv")):
            if r["status"] == "new":
                new.setdefault(r["name"], []).append(stem)
            elif r["status"] in ("dev", "test"):
                real.add(r["name"])
    lines = (tmp_path / "a" / "all_new_names.txt").read_text().splitlines()
    assert lines[0].startswith(f"{len(new)} distinct new names") and "two settings" in lines[0]
    assert [ln.split()[0] for ln in lines[3:]] == sorted(new)
    assert all(ln[18:] == ", ".join(new[ln.split()[0]]) for ln in lines[3:])
    found = (tmp_path / "a" / "found_real_names.txt").read_text().splitlines()
    assert found[2:] == sorted(real) and found[0].startswith(f"{len(real)} real names")


def test_status_flags():
    split = standard_split()
    splits = {"train": set(split.train), "dev": set(split.dev), "test": set(split.test)}
    assert gs.status_of(split.train[0], splits) == "train"
    assert gs.status_of(split.dev[0], splits) == "dev"
    assert gs.status_of(split.test[0], splits) == "test"
    assert gs.status_of("qqqzzzxx", splits) == "new"


def test_nll_per_char_matches_the_evaluation(small):
    model, vocab = small
    names = ["emma", "olivia", "zxq"]
    got = gs.nll_per_char(model, vocab, names)
    seqs = make_next_token_sequences(names, vocab, max_len=MAX_LEN)
    want = per_name_nll(model, seqs)
    for i, n in enumerate(names):
        assert got[n] == pytest.approx(float(want[i]) / (len(n) + 1), rel=1e-6)


@pytest.mark.skipif(not (gs.RUN / "model_best_ema.pt").exists(), reason="published checkpoint not present")
def test_the_published_model_loads_with_its_recorded_dev_score():
    model, vocab = gs.load_model()
    from training.recipe_capacity_study.splits import load_study_data
    data = load_study_data("confirmation")
    nll = float(per_name_nll(model, data.selection).sum()) / sum(len(n) + 1 for n in data.selection_names)
    recorded = json.loads((gs.RUN / "status.json").read_text())["best_ema_selection_nll"]
    assert nll == pytest.approx(recorded, rel=1e-9)
