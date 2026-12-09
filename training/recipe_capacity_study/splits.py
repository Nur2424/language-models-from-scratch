"""Data for the recipe and capacity study (Stage 0 specification §3).

Two views of the same data, both built from the repository's standard split (seed 42, 0.8/0.1/0.1,
duplicate copies kept together):

* **search**: the training split is split again, 90/10 over distinct names with the same grouping,
  into train-inner and inner-val. Every screening run trains on train-inner and selects on inner-val.
* **confirmation**: the full training split and dev, used only from Stage 6 on.

The vocabulary is always built from the full training split, so it is the 27-symbol vocabulary of
every earlier study. The test split is never returned by this module.
"""
from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass, field
from typing import Any

from utils.data import NextTokenSequences, Splits, check_vocab_coverage, load_names, make_next_token_sequences, \
    split_names
from utils.reproducibility import derive_seed
from utils.vocabulary import Vocabulary

SPLIT_SEED = 42
SPLIT_FRACTIONS = (0.8, 0.1, 0.1)
DUPLICATE_POLICY = "group"
INNER_FRACTIONS = (0.9, 0.1, 0.0)
INNER_SEED = derive_seed(SPLIT_SEED, "inner_split")
DATA_SIZE_SEED = derive_seed(SPLIT_SEED, "data_size")
MAX_LEN = 16
VIEWS = ("search", "confirmation")


def names_sha256(names: tuple[str, ...]) -> str:
    """Order-sensitive SHA-256 of a list of names, one per line."""
    return hashlib.sha256("\n".join(names).encode()).hexdigest()


@dataclass(frozen=True)
class StudyData:
    """One view of the data: the names and sequences to train on and to select on."""

    view: str
    selection_name: str
    vocab: Vocabulary
    train_names: tuple[str, ...]
    selection_names: tuple[str, ...]
    train: NextTokenSequences = field(repr=False)
    selection: NextTokenSequences = field(repr=False)
    train_fraction: float = 1.0

    def fingerprint(self) -> dict[str, Any]:
        extra = {} if self.train_fraction == 1.0 else {"train_fraction": self.train_fraction}
        return {**extra, "view": self.view, "selection": self.selection_name,
                "split_seed": SPLIT_SEED, "inner_seed": INNER_SEED if self.view == "search" else None,
                "train_names": len(self.train_names), "train_targets": self.train.num_targets,
                "selection_names": len(self.selection_names), "selection_targets": self.selection.num_targets,
                "train_sha256": names_sha256(self.train_names),
                "selection_sha256": names_sha256(self.selection_names)}


def standard_split() -> Splits:
    """The repository's standard train/dev/test split, unchanged."""
    return split_names(load_names(), fractions=SPLIT_FRACTIONS, seed=SPLIT_SEED, duplicate_policy=DUPLICATE_POLICY)


def inner_split(train: tuple[str, ...]) -> Splits:
    """train-inner (``.train``) and inner-val (``.dev``) from the training split; ``.test`` is empty."""
    return split_names(list(train), fractions=INNER_FRACTIONS, seed=INNER_SEED, duplicate_policy=DUPLICATE_POLICY)


def nested_subset(names: tuple[str, ...], fraction: float) -> tuple[str, ...]:
    """A random ``fraction`` of the distinct names, every copy of a name kept together, in the
    original order. Subsets of different fractions are nested: one fixed shuffle (seed
    ``DATA_SIZE_SEED``) of the sorted distinct names, of which each fraction takes a prefix."""
    if not 0.0 < fraction <= 1.0:
        raise ValueError(f"fraction must be in (0, 1], got {fraction}")
    if fraction == 1.0:
        return names
    distinct = sorted(set(names))
    random.Random(DATA_SIZE_SEED).shuffle(distinct)
    keep = set(distinct[:max(1, round(fraction * len(distinct)))])
    return tuple(n for n in names if n in keep)


def load_study_data(view: str, train_fraction: float = 1.0) -> StudyData:
    """One view; ``train_fraction < 1`` trains on a nested subset of its training names (Stage 1d)."""
    if view not in VIEWS:
        raise ValueError(f"view must be one of {VIEWS}, got {view!r}")
    main = standard_split()
    main.assert_disjoint()
    vocab = Vocabulary.from_names(main.train)
    if view == "search":
        inner = inner_split(main.train)
        inner.assert_disjoint()
        check_vocab_coverage(vocab, inner)
        train, selection, name = inner.train, inner.dev, "inner_val"
    else:
        train, selection, name = main.train, main.dev, "dev"
    train = nested_subset(train, float(train_fraction))
    return StudyData(view=view, selection_name=name, vocab=vocab, train_names=train, selection_names=selection,
                     train=make_next_token_sequences(list(train), vocab, max_len=MAX_LEN),
                     selection=make_next_token_sequences(list(selection), vocab, max_len=MAX_LEN),
                     train_fraction=float(train_fraction))
