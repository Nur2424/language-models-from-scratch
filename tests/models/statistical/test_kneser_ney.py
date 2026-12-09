"""Tests for ``models/statistical/kneser_ney.py`` (spec ``kneser_ney_spec.md`` §13)."""
from __future__ import annotations

import itertools
import math
import random
from fractions import Fraction

import pytest

from models.statistical.kneser_ney import FALLBACK_DISCOUNTS, KneserNey
from tests.models.statistical.kneser_ney_reference import ReferenceKN
from utils.vocabulary import Vocabulary

A, B, C, EOS, BOS = 1, 2, 3, 0, 0
HAND = ["ab", "ab", "ab", "a", "ba", "abb", "b", "c", "c", "c"]


@pytest.fixture(scope="module")
def vocab() -> Vocabulary:
    return Vocabulary.from_names(["abcdefghijklmnopqrstuvwxyz"])


def corpus(seed: int, n: int = 300, alphabet: str = "abcd") -> list[str]:
    rng = random.Random(seed)
    return ["".join(rng.choice(alphabet) for _ in range(rng.randint(1, 6))) for _ in range(n)]


# ------------------------------------------------------------------ §13.1 general
def test_validation(vocab) -> None:
    for order in (0, 8, 2.0, True):
        with pytest.raises(ValueError):
            KneserNey.fit(["ab"], vocab, order)
    with pytest.raises(ValueError):
        KneserNey.fit(["aB"], vocab, 2)
    m = KneserNey.fit(HAND, vocab, 2)
    with pytest.raises(ValueError):
        m.evaluate(["a1"])
    with pytest.raises(ValueError):
        m.distribution([27])


def test_determinism_and_fingerprint(vocab) -> None:
    a, b = KneserNey.fit(corpus(1), vocab, 4), KneserNey.fit(corpus(1), vocab, 4)
    assert a.fingerprint() == b.fingerprint() and a.adjusted == b.adjusted
    assert a.distribution([A, B, C]) == b.distribution([A, B, C])
    assert a.fingerprint()["order"] == 4 and len(a.fingerprint()["ngrams_per_order"]) == 4


def test_evaluate_format(vocab) -> None:
    m = KneserNey.fit(corpus(2), vocab, 3)
    names = corpus(3, 40)
    out = m.evaluate(names)
    assert out["count"] == sum(len(x) + 1 for x in names) == sum(out["by_position"]["count"])
    assert math.fsum(out["by_position"]["sum"]) == pytest.approx(out["sum"], rel=1e-12)
    assert out["nll"] == pytest.approx(out["sum"] / out["count"], rel=1e-15)
    assert out["by_position"]["count"][0] == 40 and len(out["by_position"]["sum"]) == 16
    direct = -sum(math.log(m.prob([BOS] + [vocab.stoi[c] for c in x[:t]], ([vocab.stoi[c] for c in x] + [EOS])[t]))
                  for x in names for t in range(len(x) + 1))
    assert out["sum"] == pytest.approx(direct, rel=1e-12)


def test_short_context_is_left_padded(vocab) -> None:
    m = KneserNey.fit(corpus(4), vocab, 4)
    assert m.distribution([A]) == m.distribution([BOS, BOS, A])
    assert m.distribution([]) == m.distribution([BOS, BOS, BOS])
    assert m.distribution([C, C, A, B]) == m.distribution([C, A, B])      # only the last n − 1 count


# ------------------------------------------------------------------ §13.2 mathematics
def test_hand_computed_example(vocab) -> None:
    """Order 2 on ten names; every number below is counted and computed by hand (see comments)."""
    m = KneserNey.fit(HAND, vocab, 2)
    # bigram counts: after BOS a 5, b 2, c 3; after a: b 4, EOS 2; after b: EOS 5, a 1, b 1; after c: EOS 3
    assert m.adjusted[2] == {(BOS,): {A: 5, B: 2, C: 3}, (A,): {B: 4, EOS: 2},
                             (B,): {EOS: 5, A: 1, B: 1}, (C,): {EOS: 3}}
    # continuation counts (distinct left neighbours): a {BOS, b} 2, b {BOS, a, b} 3, EOS {a, b, c} 3, c {BOS} 1
    assert m.adjusted[1] == {(): {A: 2, B: 3, EOS: 3, C: 1}}
    # order 2 count-of-counts m1..m4 = 2, 2, 2, 1: Y = 1/3, D = (1/3, 1, 7/3)
    assert m.discounts[2] == pytest.approx((1 / 3, 1.0, 7 / 3), abs=1e-15) and not m.fallback[2]
    # order 1 has m4 = 0: KenLM's fallback discounts
    assert m.discounts[1] == FALLBACK_DISCOUNTS and m.fallback[1]
    # P1: γ1 = (0.5·1 + 1·1 + 1.5·2)/9 = 1/2; P1(a) = (2 − 1)/9 + 1/54 = 7/54, P1(b) = P1(EOS) = 10/54,
    # P1(c) = 4/54, any other letter 1/54
    p1 = {A: Fraction(7, 54), B: Fraction(10, 54), EOS: Fraction(10, 54), C: Fraction(4, 54)}
    uni = m._distribution(1, ())                              # the order-1 level of the model
    for w in range(27):
        assert uni[w] == pytest.approx(float(p1.get(w, Fraction(1, 54))), abs=1e-15)
    # P2(· | a): total 6, γ = (1·1 + 7/3·1)/6 = 5/9
    gamma = Fraction(5, 9)
    expected = {B: (4 - Fraction(7, 3)) / 6 + gamma * p1[B], EOS: Fraction(1, 6) + gamma * p1[EOS],
                A: gamma * p1[A], C: gamma * p1[C]}
    dist = m.distribution([A])
    for w, value in expected.items():
        assert dist[w] == pytest.approx(float(value), abs=1e-15)
    assert dist[5] == pytest.approx(float(gamma / 54), abs=1e-15)


@pytest.mark.parametrize("order", range(1, 8))
def test_distributions_are_normalised(vocab, order) -> None:
    m = KneserNey.fit(corpus(5, 2000, "abcdef"), vocab, order)
    symbols = list(range(27))
    if order <= 3:
        contexts = list(itertools.product(symbols, repeat=order - 1))
    else:
        rng = random.Random(order)
        seen = list(m.totals[order])
        contexts = [rng.choice(seen) for _ in range(1000)] + \
                   [tuple(rng.choice(symbols) for _ in range(order - 1)) for _ in range(1000)]
    for h in contexts:
        dist = m.distribution(list(h))
        assert abs(math.fsum(dist) - 1.0) < 1e-12 and min(dist) > 0


@pytest.mark.parametrize("order", range(1, 6))
def test_matches_the_independent_reference(vocab, order) -> None:
    for seed in (6, 7):
        names = corpus(seed, 120, "abc")
        m, ref = KneserNey.fit(names, vocab, order), ReferenceKN(names, vocab, order)
        for k in range(1, order + 1):
            assert m.discounts[k] == pytest.approx(ref.discounts(k), abs=1e-15)
        contexts = {h for h, _ in ref.events}
        for h in contexts:
            dist = m.distribution(list(h))
            for w in range(27):
                assert dist[w] == pytest.approx(ref.p(order, h, w), abs=1e-12)


def test_continuation_counts_and_bos_rule(vocab) -> None:
    m = KneserNey.fit(["ab", "cb", "cb", "b"], vocab, 3)
    # order 2, "a b": left neighbours of (a, b) in trigrams: BOS only → 1
    assert m.adjusted[2][(A,)][B] == 1
    # order 2, "BOS b": begins with BOS, so its raw count: b is name-initial once ("b")
    assert m.adjusted[2][(BOS,)][B] == 1
    # order 2, "c b": raw count 2 but one distinct left neighbour (BOS) → 1
    assert m.adjusted[2][(C,)][B] == 1
    # order 1, b: distinct left neighbours {a, c, BOS} → 3
    assert m.adjusted[1][()][B] == 3
    # highest order keeps raw counts
    assert m.adjusted[3][(BOS, C)][B] == 2


def test_unseen_context_backs_off_exactly(vocab) -> None:
    m = KneserNey.fit(corpus(8, 500, "abc"), vocab, 4)
    unseen = (24, 25, 26)                                     # x y z never occur in "abc" names
    assert unseen not in m.totals[4] and (25, 26) not in m.totals[3]
    assert m.distribution(list(unseen)) == m._distribution(2, (26,)) == m._distribution(1, ())


def test_discounts_on_real_scale_data(vocab) -> None:
    m = KneserNey.fit(corpus(9, 5000, "abcdefgh"), vocab, 5)
    for k in range(2, 6):
        d1, d2, d3 = m.discounts[k]
        assert 0 < d1 < 1 and 0 < d2 < 2 and 0 < d3 < 3


# ------------------------------------------------------------------ §13.3 behaviour
def test_order_one_is_close_to_letter_frequencies(vocab) -> None:
    names = corpus(10, 3000, "abcde")
    m = KneserNey.fit(names, vocab, 1)
    counts = {w: 0 for w in range(27)}
    for x in names:
        for ch in x:
            counts[vocab.stoi[ch]] += 1
        counts[EOS] += 1
    total = sum(counts.values())
    for w in (A, B, EOS):
        assert m.distribution([])[w] == pytest.approx(counts[w] / total, abs=0.01)
