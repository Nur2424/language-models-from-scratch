"""Tests for ``training/recipe_capacity_study/tokenizers.py`` (``STAGE5_SPEC.md`` §1, §4)."""
from __future__ import annotations

import itertools
import math
import random

import pytest

from training.recipe_capacity_study import tokenizers as tk


def names(n: int, seed: int, alphabet: str = "abcde") -> list[str]:
    rng = random.Random(seed)
    return ["".join(rng.choice(alphabet) for _ in range(rng.randint(1, 8))) for _ in range(n)]


def test_bpe_hand_example() -> None:
    # pairs over ["abab", "abab", "abc"]: ab 5, ba 2, bc 1 → merge (a, b) first; then "abab" = [ab, ab]:
    # pairs (ab, ab) 2, (ab, c) 1 → merge (ab, ab) → "abab"
    v = tk.train_bpe(["abab", "abab", "abc"], 30)
    assert v.merges == (("a", "b"), ("ab", "ab"))                          # then no pair occurs twice: stop
    assert v.tokens[27:] == ("ab", "abab") and v.num_classes == 29
    assert [v.tokens[i] for i in v.encode("abab")] == ["abab"]
    assert [v.tokens[i] for i in v.encode("abc")] == ["ab", "c"]
    assert [v.tokens[i] for i in v.encode("bab")] == ["b", "ab"]


def test_bpe_ties_go_to_the_smallest_pair() -> None:
    v = tk.train_bpe(["cd", "cd", "ab", "ab"], 28)
    assert v.merges == (("a", "b"),)


@pytest.mark.parametrize("kind,size", [("bpe", 40), ("bpe", 60), ("unigram", 40), ("unigram", 60), ("char", 27)])
def test_lossless_and_interface(kind, size) -> None:
    train = names(400, 1)
    v = tk.train(kind, train, size)
    assert v.num_classes == len(v.tokens) <= size and v.pad_id == v.num_classes and v.bos_id == v.eos_id == 0
    for n in names(200, 2, "abcdefghijklmnopqrstuvwxyz"):                 # letters never seen in training too
        ids = v.encode(n)
        assert v.decode(ids) == n and all(1 <= i < v.num_classes for i in ids)
    assert tk.TokenVocabulary.from_dict(v.to_dict()) == v and len(v.sha256()) == 64
    with pytest.raises(ValueError):
        v.encode("Ab")
    with pytest.raises(ValueError):
        v.encode("")


def test_vocabulary_validation() -> None:
    with pytest.raises(ValueError):
        tk.TokenVocabulary(kind="bpe", tokens=("x", *tk.LETTERS))
    with pytest.raises(ValueError):
        tk.TokenVocabulary(kind="bpe", tokens=(*tk.BASE, "ab", "ab"))
    with pytest.raises(ValueError):
        tk.TokenVocabulary(kind="unigram", tokens=tk.BASE, log_probs=(0.0,))


def test_unigram_em_increases_the_likelihood() -> None:
    history: list[float] = []
    tk.train_unigram(names(500, 3), 45, history=history)
    first = history[:5]                                                    # the first EM phase: fixed vocabulary
    assert all(b >= a - 1e-6 for a, b in zip(first, first[1:])) and first[-1] > first[0]


def brute_segmentations(name: str, vocab: set[str]) -> list[list[str]]:
    out = []
    for cuts in itertools.product([0, 1], repeat=len(name) - 1):
        pieces, start = [], 0
        for i, c in enumerate(cuts, start=1):
            if c:
                pieces.append(name[start:i])
                start = i
        pieces.append(name[start:])
        if all(p in vocab for p in pieces):
            out.append(pieces)
    return out


def test_viterbi_and_enumeration_against_brute_force() -> None:
    v = tk.train_unigram(names(500, 4), 60)
    lp = {t: x for t, x in zip(v.tokens[1:], v.log_probs[1:])}
    for n in names(60, 5):
        brute = brute_segmentations(n, set(lp))
        best = max(brute, key=lambda seg: sum(lp[p] for p in seg))
        score, pieces = tk.viterbi(n, lp)
        assert score == pytest.approx(sum(lp[p] for p in best), abs=1e-12)
        assert [v.tokens[i] for i in v.encode(n)] == pieces
        segs = v.segmentations(n)
        assert sorted(tuple(v.tokens[i] for i in s) for s in segs) == sorted(tuple(s) for s in brute)
        assert v.encode(n) in segs
    assert v.segmentations("abcdeabcde", limit=3) is None or len(v.segmentations("abcdeabcde", limit=3)) <= 3


def test_forward_backward_posteriors() -> None:
    lp = {"a": math.log(0.5), "b": math.log(0.3), "ab": math.log(0.2)}
    z, posts = tk._forward_backward("ab", lp, 2)
    p_split, p_whole = 0.5 * 0.3, 0.2
    assert z == pytest.approx(math.log(p_split + p_whole))
    post = dict(((t, round(p, 12)) for t, p in posts))
    assert post["ab"] == pytest.approx(p_whole / (p_split + p_whole))
    assert post["a"] == pytest.approx(p_split / (p_split + p_whole))
