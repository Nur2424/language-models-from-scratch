"""Independent reference implementation of interpolated modified Kneser-Ney (spec §13.2).

Written from the specification, not from ``kneser_ney.py``: it keeps the list of every
(context, target) event and recounts whatever it needs by scanning that list, then evaluates one
probability at a time by the recursive formula. Slow and simple; for small corpora only.
"""
from __future__ import annotations


def _events(names, vocab, n):
    out = []
    for name in names:
        ids = [vocab.stoi[ch] for ch in name]
        seq = [0] * (n - 1) + ids
        for t, w in enumerate(ids + [0]):
            out.append((tuple(seq[t:t + n - 1]), w))
    return out


class ReferenceKN:
    def __init__(self, names, vocab, n):
        self.n, self.K = n, vocab.num_classes
        self.events = _events(names, vocab, n)

    def raw(self, k, h, w):
        return sum(1 for (full, x) in self.events if x == w and full[self.n - k:] == h)

    def ngrams(self, k):
        return {(full[self.n - k:], x) for (full, x) in self.events}

    def adjusted(self, k, h, w):
        if k == self.n or (len(h) > 0 and h[0] == 0):
            return self.raw(k, h, w)
        return len({full[self.n - k - 1] for (full, x) in self.events
                    if x == w and full[self.n - k:] == h})

    def discounts(self, k):
        values = [self.adjusted(k, h, w) for (h, w) in self.ngrams(k)]
        m = [values.count(j) for j in (1, 2, 3, 4)]
        if all(x > 0 for x in m):
            y = m[0] / (m[0] + 2 * m[1])
            d = (1 - 2 * y * m[1] / m[0], 2 - 3 * y * m[2] / m[1], 3 - 4 * y * m[3] / m[2])
            if 0 < d[0] < 1 and 0 < d[1] < 2 and 0 < d[2] < 3:
                return d
        return (0.5, 1.0, 1.5)

    def p(self, k, h, w):
        if k == 0:
            return 1.0 / self.K
        counts = {x: self.adjusted(k, h, x) for x in range(self.K)}
        total = sum(counts.values())
        lower = self.p(k - 1, h[1:], w)
        if total == 0:
            return lower
        d = self.discounts(k)

        def disc(a):
            return 0.0 if a == 0 else d[0] if a == 1 else d[1] if a == 2 else d[2]

        gamma = sum(disc(a) for a in counts.values()) / total
        a = counts[w]
        return max(a - disc(a), 0.0) / total + gamma * lower
