"""Tests for ``training/recipe_capacity_study/splits.py`` (Stage 0 specification §3)."""
from __future__ import annotations

from collections import Counter

import pytest
import yaml

from training.recipe_capacity_study import splits as sp
from utils.data import load_names
from utils.paths import REPO_ROOT
from utils.vocabulary import Vocabulary

# Recorded once from the code below; any change to the data or the split changes these.
SEARCH = {"train_names": 23_062, "train_targets": 164_297, "selection_names": 2_578, "selection_targets": 18_369,
          "train_sha256": "9947647f9a1992f151d1341d3494644917df33e4c141b0fe0fedb33e1c1a8c72",
          "selection_sha256": "3fd13ca2b5943ce2767fdabcdd403fe7e271d1eaab1fcd092161b8973a3b37e1"}
CONFIRMATION = {"train_names": 25_640, "train_targets": 182_666, "selection_names": 3_196, "selection_targets": 22_801,
                "train_sha256": "30fa8497368f27e62ba3230db2ef18250af94264826eb53e035b1b03a4bdf791",
                "selection_sha256": "34c52662522db31d9a7c7f962955ce6f2cd704bc4c41609463ed4003de09d624"}


@pytest.fixture(scope="module")
def main():
    return sp.standard_split()


@pytest.fixture(scope="module")
def search():
    return sp.load_study_data("search")


@pytest.fixture(scope="module")
def confirmation():
    return sp.load_study_data("confirmation")


def test_standard_split_matches_base_config(main) -> None:
    base = yaml.safe_load((REPO_ROOT / "configs" / "base.yaml").read_text())
    data = base["data"]
    assert tuple(data["split_fractions"]) == sp.SPLIT_FRACTIONS
    assert data["split_seed"] == sp.SPLIT_SEED and data["duplicate_policy"] == sp.DUPLICATE_POLICY
    assert main.sizes() == {"train": 25_640, "dev": 3_196, "test": 3_197}


def test_inner_split_partitions_the_training_split(main, search) -> None:
    inner = sp.inner_split(main.train)
    assert inner.test == ()
    assert Counter(inner.train) + Counter(inner.dev) == Counter(main.train)      # exactly the training split
    assert not set(inner.train) & set(inner.dev)                                 # no repeated name is cut
    assert not (set(inner.train) | set(inner.dev)) & (set(main.dev) | set(main.test))
    assert search.train_names == inner.train and search.selection_names == inner.dev
    distinct = len(set(main.train))
    assert len(set(inner.dev)) == round(0.1 * distinct)


def test_views_are_recorded_and_deterministic(search, confirmation) -> None:
    for data, expected in ((search, SEARCH), (confirmation, CONFIRMATION)):
        fp = data.fingerprint()
        assert {k: fp[k] for k in expected} == expected
    assert sp.load_study_data("search").fingerprint() == search.fingerprint()
    assert search.fingerprint()["inner_seed"] == sp.INNER_SEED and confirmation.fingerprint()["inner_seed"] is None


def test_confirmation_view_is_the_published_split(main, confirmation) -> None:
    assert confirmation.train_names == main.train and confirmation.selection_names == main.dev
    assert confirmation.selection_name == "dev"


def test_vocabulary_is_the_full_training_vocabulary(main, search, confirmation) -> None:
    vocab = Vocabulary.from_names(main.train)
    assert search.vocab == vocab == confirmation.vocab and vocab.num_classes == 27
    for data in (search, confirmation):
        assert data.train.inputs.shape[1] == data.selection.inputs.shape[1] == 16
        assert data.train.num_targets == sum(len(n) + 1 for n in data.train_names)


def test_test_split_is_never_returned(main, search, confirmation) -> None:
    test = set(main.test)
    for data in (search, confirmation):
        assert not test & (set(data.train_names) | set(data.selection_names))
    with pytest.raises(ValueError):
        sp.load_study_data("test")


def test_inner_seed_is_derived_and_differs() -> None:
    from utils.reproducibility import derive_seed
    assert sp.INNER_SEED == derive_seed(42, "inner_split") and sp.INNER_SEED != sp.SPLIT_SEED
    assert len(load_names()) == 32_033
