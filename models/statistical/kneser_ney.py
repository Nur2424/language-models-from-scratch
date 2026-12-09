"""Interpolated modified Kneser-Ney character n-gram model (specification: ``kneser_ney_spec.md``).

Chen & Goodman (1999), interpolated form with three discounts per order computed from
count-of-counts: nothing is tuned on held-out data. The context of a target is the last n − 1
symbols of BOS^(n−1) followed by the name so far; the 27 outcomes are the letters and EOS.

Lower orders use continuation counts (the number of distinct left neighbours), except for n-grams
that begin with BOS, which keep their raw counts because only padding can precede them (the
SRILM/KenLM convention). Pure Python; no language-modelling library.
"""
from __future__ import annotations

import hashlib
import math
from collections import Counter, defaultdict
from collections.abc import Sequence
from typing import Any

from utils.vocabulary import Vocabulary

MAX_ORDER = 7
MAX_LEN = 16          # positions reported, as in the study's evaluation (BOS + 15 characters)


class KneserNey:
    """A fitted model; build it with :meth:`fit`."""

    def __init__(self) -> None:  # use KneserNey.fit
        self.vocab: Vocabulary
        self.order: int
        self.adjusted: list[dict[tuple[int, ...], dict[int, int]]]   # [k] context → {w: a_k(hw)}
        self.totals: list[dict[tuple[int, ...], int]]                # [k] context → Σ_w a_k(hw)
        self.discounts: list[tuple[float, float, float]]             # [k] (D1, D2, D3+); [0] unused
        self.fallback: list[bool]                                    # [k] fallback discounts used
        self.names_sha256: str
        self._cache: list[dict[tuple[int, ...], list[float]]]

    # ------------------------------------------------------------ fitting (§4)
    @classmethod
    def fit(cls, names: Sequence[str], vocab: Vocabulary, order: int) -> KneserNey:
        if isinstance(order, bool) or not isinstance(order, int) or not 1 <= order <= MAX_ORDER:
            raise ValueError(f"order must be an int in 1 … {MAX_ORDER}, got {order!r}")
        unknown = vocab.unknown_chars(names)
        if unknown:
            raise ValueError(f"names contain symbols outside the vocabulary: {sorted(unknown)}")
        self = cls.__new__(cls)
        self.vocab, self.order = vocab, order
        n, bos, eos = order, vocab.bos_id, vocab.eos_id
        raw: list[Counter] = [Counter() for _ in range(n + 1)]          # [k] (h, w) → c(hw), |h| = k − 1
        for name in names:
            ids = vocab.encode(name)
            padded = [bos] * (n - 1) + ids
            targets = ids + [eos]
            for t, w in enumerate(targets):
                full = tuple(padded[t:t + n - 1])                       # the n − 1 symbols before w
                for k in range(1, n + 1):
                    raw[k][(full[n - k:], w)] += 1
        self.adjusted = [dict() for _ in range(n + 1)]
        self.totals = [dict() for _ in range(n + 1)]
        self.discounts = [(0.0, 0.0, 0.0)]
        self.fallback = [False]
        continuation: list[Counter] = [Counter() for _ in range(n + 1)]
        for k in range(1, n):                                           # N1+(•hw) from order k + 1
            for (h, w) in raw[k + 1]:
                continuation[k][(h[1:], w)] += 1
        for k in range(1, n + 1):
            table: dict[tuple[int, ...], dict[int, int]] = defaultdict(dict)
            for (h, w), c in raw[k].items():
                if k == n or (h and h[0] == bos):
                    table[h][w] = c                                     # raw count
                else:
                    table[h][w] = continuation[k][(h, w)]
            self.adjusted[k] = dict(table)
            self.totals[k] = {h: sum(ws.values()) for h, ws in table.items()}
            d, fallback = _discounts(k, [a for ws in table.values() for a in ws.values()])
            self.discounts.append(d)
            self.fallback.append(fallback)
        self.names_sha256 = hashlib.sha256("\n".join(names).encode()).hexdigest()
        self._cache = [dict() for _ in range(n + 1)]
        return self

    # ------------------------------------------------------------ probabilities (§4.1)
    def _distribution(self, k: int, h: tuple[int, ...]) -> list[float]:
        K = self.vocab.num_classes
        if k == 0:
            return [1.0 / K] * K
        cached = self._cache[k].get(h)
        if cached is not None:
            return cached
        lower = self._distribution(k - 1, h[1:])
        total = self.totals[k].get(h, 0)
        if total == 0:
            dist = lower
        else:
            d1, d2, d3 = self.discounts[k]
            counts = self.adjusted[k][h]
            n1 = sum(1 for a in counts.values() if a == 1)
            n2 = sum(1 for a in counts.values() if a == 2)
            n3 = len(counts) - n1 - n2
            gamma = (d1 * n1 + d2 * n2 + d3 * n3) / total
            dist = [gamma * p for p in lower]
            for w, a in counts.items():
                d = d1 if a == 1 else d2 if a == 2 else d3
                dist[w] += max(a - d, 0.0) / total
        self._cache[k][h] = dist
        return dist

    def distribution(self, context: Sequence[int]) -> list[float]:
        """P(· | context) over the 27 outcomes; only the last n − 1 symbols are used, and a shorter
        context is left-padded with BOS."""
        n = self.order
        h = tuple(context)[-(n - 1):] if n > 1 else ()
        h = (self.vocab.bos_id,) * (n - 1 - len(h)) + h
        if any(not 0 <= s < self.vocab.num_classes for s in h):
            raise ValueError(f"context symbols must be in 0 … {self.vocab.num_classes - 1}")
        return self._distribution(n, h)

    def prob(self, context: Sequence[int], w: int) -> float:
        return self.distribution(context)[w]

    # ------------------------------------------------------------ evaluation (§4.4)
    def evaluate(self, names: Sequence[str]) -> dict[str, Any]:
        """NLL per character over every target (EOS included), with per-position sums and counts."""
        unknown = self.vocab.unknown_chars(names)
        if unknown:
            raise ValueError(f"names contain symbols outside the vocabulary: {sorted(unknown)}")
        sums, counts = [0.0] * MAX_LEN, [0] * MAX_LEN
        bos, eos = self.vocab.bos_id, self.vocab.eos_id
        for name in names:
            ids = self.vocab.encode(name)
            if len(ids) + 1 > MAX_LEN:
                raise ValueError(f"name {name!r} is longer than {MAX_LEN - 1} characters")
            history = [bos]
            for t, w in enumerate(ids + [eos]):
                sums[t] += -math.log(self.distribution(history)[w])
                counts[t] += 1
                history.append(w)
        total, n = math.fsum(sums), sum(counts)
        return {"nll": total / n, "sum": total, "count": n, "by_position": {"sum": sums, "count": counts}}

    # ------------------------------------------------------------ diagnostics (§12)
    def num_contexts(self, k: int | None = None) -> int:
        return len(self.totals[self.order if k is None else k])

    def unseen_context_share(self, names: Sequence[str]) -> float:
        """Share of the targets of ``names`` whose highest-order context never occurs in training."""
        n, bos, eos = self.order, self.vocab.bos_id, self.vocab.eos_id
        seen = unseen = 0
        for name in names:
            ids = self.vocab.encode(name)
            padded = [bos] * (n - 1) + ids
            for t in range(len(ids) + 1):
                h = tuple(padded[t:t + n - 1])
                if self.totals[n].get(h, 0):
                    seen += 1
                else:
                    unseen += 1
        return unseen / (seen + unseen)

    def fingerprint(self) -> dict[str, Any]:
        return {"order": self.order, "names_sha256": self.names_sha256,
                "ngrams_per_order": [sum(len(ws) for ws in self.adjusted[k].values()) for k in range(1, self.order + 1)],
                "discounts": [list(d) for d in self.discounts[1:]], "fallback": self.fallback[1:]}


FALLBACK_DISCOUNTS = (0.5, 1.0, 1.5)   # KenLM's --discount_fallback values


def _discounts(k: int, values: list[int]) -> tuple[tuple[float, float, float], bool]:
    """(D1, D2, D3+) of Chen & Goodman from the count-of-counts of the adjusted counts of order k,
    and whether the fallback was used.

    The estimate needs m1 … m4 > 0 and yields valid discounts (0 < D_j < j) on sparse orders. On a
    dense order (for names: the unigram level, where every count is large) it is undefined; then the
    fallback (0.5, 1.0, 1.5) of KenLM is used, and recorded. A dense order's distribution barely
    depends on its discounts, since every count is far larger than they are."""
    m = Counter(values)
    m1, m2, m3, m4 = (m.get(j, 0) for j in (1, 2, 3, 4))
    if min(m1, m2, m3, m4) > 0:
        y = m1 / (m1 + 2 * m2)
        d = (1 - 2 * y * m2 / m1, 2 - 3 * y * m3 / m2, 3 - 4 * y * m4 / m3)
        if 0 < d[0] < 1 and 0 < d[1] < 2 and 0 < d[2] < 3:
            return d, False
    return FALLBACK_DISCOUNTS, True
