"""Subword tokenizers for Stage 5 of the recipe and capacity study (``STAGE5_SPEC.md`` §1).

Both are written from scratch, without a tokenization library, and share one alphabet:
id 0 is the name boundary (".": BOS and EOS), ids 1–26 the letters a–z, learned tokens from 27 on,
and PAD = V. Every letter stays a token, so every name over a–z can be encoded.

* **BPE** (Sennrich et al., 2016): repeatedly merge the most frequent adjacent pair over the
  training names (counted with repetition; ties: the lexicographically smallest pair), never
  across a name boundary. Encoding applies the merges in learned order.
* **Unigram LM** (Kudo, 2018): a seed vocabulary of frequent substrings, expectation-maximisation
  over each name's segmentations (forward-backward), and pruning of the tokens whose removal
  costs the least likelihood. Encoding takes the most probable (Viterbi) segmentation.

``TokenVocabulary`` provides what Model 03 uses from a vocabulary (``num_classes``, ``pad_id``,
``bos_id``, ``eos_id``, ``decode``, ``to_dict``), plus ``encode`` and ``segmentations``.
"""
from __future__ import annotations

import hashlib
import json
import math
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

LETTERS = "abcdefghijklmnopqrstuvwxyz"
BOUNDARY = "."
BASE = (BOUNDARY, *LETTERS)                     # ids 0 … 26
KINDS = ("char", "bpe", "unigram")


@dataclass(frozen=True)
class TokenVocabulary:
    kind: str
    tokens: tuple[str, ...]                       # tokens[0] = ".", tokens[1:27] = a–z
    merges: tuple[tuple[str, str], ...] = ()      # BPE only, in learned order
    log_probs: tuple[float, ...] = ()             # Unigram LM only, aligned with tokens (0 for ".")
    _index: dict[str, int] = field(default_factory=dict, repr=False, compare=False, hash=False)

    def __post_init__(self) -> None:
        if self.kind not in KINDS:
            raise ValueError(f"kind must be one of {KINDS}")
        if self.tokens[:27] != BASE or len(set(self.tokens)) != len(self.tokens):
            raise ValueError("tokens must start with '.' and a–z, and be distinct")
        if self.kind == "unigram" and len(self.log_probs) != len(self.tokens):
            raise ValueError("a Unigram LM vocabulary needs one log-probability per token")
        self._index.update({t: i for i, t in enumerate(self.tokens)})

    # ------------------------------------------------------------ what Model 03 uses
    @property
    def num_classes(self) -> int:
        return len(self.tokens)

    @property
    def pad_id(self) -> int:
        return len(self.tokens)

    @property
    def bos_id(self) -> int:
        return 0

    @property
    def eos_id(self) -> int:
        return 0

    def decode(self, ids: Sequence[int], *, strip_bos: bool = False, stop_at_eos: bool = False) -> str:
        out = []
        for i in ids:
            if i == 0:
                if stop_at_eos:
                    break
                if strip_bos:
                    continue
            out.append(self.tokens[i])
        return "".join(out)

    def to_dict(self) -> dict[str, Any]:
        return {"kind": self.kind, "tokens": list(self.tokens), "merges": [list(m) for m in self.merges],
                "log_probs": list(self.log_probs)}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> TokenVocabulary:
        return cls(kind=d["kind"], tokens=tuple(d["tokens"]), merges=tuple(tuple(m) for m in d["merges"]),
                   log_probs=tuple(d["log_probs"]))

    def sha256(self) -> str:
        return hashlib.sha256(json.dumps(self.to_dict(), sort_keys=True).encode()).hexdigest()

    # ------------------------------------------------------------ encoding
    def _check(self, name: str) -> None:
        if not name or any(ch not in LETTERS for ch in name):
            raise ValueError(f"names must be non-empty strings over a–z, got {name!r}")

    def encode(self, name: str) -> list[int]:
        """The canonical segmentation of a name (without BOS or EOS)."""
        self._check(name)
        if self.kind == "char":
            pieces = list(name)
        elif self.kind == "bpe":
            pieces = bpe_encode(name, self.merges)
        else:
            pieces = viterbi(name, {t: lp for t, lp in zip(self.tokens[1:], self.log_probs[1:])})[1]
        return [self._index[p] for p in pieces]

    def segmentations(self, name: str, limit: int = 50_000) -> list[list[int]] | None:
        """Every split of the name into vocabulary tokens; None if there are more than ``limit``."""
        self._check(name)
        n = len(name)
        max_len = max(len(t) for t in self.tokens[1:])
        memo: dict[int, list[list[int]] | None] = {n: [[]]}

        def rest(i: int) -> list[list[int]] | None:
            if i in memo:
                return memo[i]
            out: list[list[int]] = []
            for j in range(i + 1, min(n, i + max_len) + 1):
                tid = self._index.get(name[i:j])
                if tid is None or tid == 0:
                    continue
                tails = rest(j)
                if tails is None:
                    memo[i] = None
                    return None
                out.extend([tid, *t] for t in tails)
                if len(out) > limit:
                    memo[i] = None
                    return None
            memo[i] = out
            return out

        return rest(0)


def char_vocabulary() -> TokenVocabulary:
    return TokenVocabulary(kind="char", tokens=BASE)


# =================================================================== BPE
def _merge(seq: list[str], pair: tuple[str, str]) -> list[str]:
    a, b = pair
    out, i = [], 0
    while i < len(seq):
        if i + 1 < len(seq) and seq[i] == a and seq[i + 1] == b:
            out.append(a + b)
            i += 2
        else:
            out.append(seq[i])
            i += 1
    return out


def train_bpe(names: Sequence[str], size: int) -> TokenVocabulary:
    """BPE with ``size`` tokens in total (stops early if no pair occurs at least twice)."""
    if size < 27:
        raise ValueError("size must be at least 27")
    counts = Counter(names)
    for n in counts:
        if not n or any(ch not in LETTERS for ch in n):
            raise ValueError(f"names must be non-empty strings over a–z, got {n!r}")
    seqs = {n: list(n) for n in counts}
    tokens, seen, merges = list(BASE), set(BASE), []
    while len(tokens) < size:
        pairs: Counter = Counter()
        for n, c in counts.items():
            s = seqs[n]
            for p in zip(s, s[1:]):
                pairs[p] += c
        if not pairs:
            break
        top = max(pairs.values())
        if top < 2:
            break
        pair = min(p for p, c in pairs.items() if c == top)
        merges.append(pair)
        for n in counts:
            seqs[n] = _merge(seqs[n], pair)
        joined = pair[0] + pair[1]
        if joined not in seen:
            seen.add(joined)
            tokens.append(joined)
    return TokenVocabulary(kind="bpe", tokens=tuple(tokens), merges=tuple(merges))


def bpe_encode(name: str, merges: Sequence[tuple[str, str]]) -> list[str]:
    """Apply the merges in learned order, as in training."""
    seq = list(name)
    for pair in merges:
        if len(seq) == 1:
            break
        seq = _merge(seq, pair)
    return seq


# =================================================================== Unigram LM
def _logsumexp(values: list[float]) -> float:
    m = max(values)
    if m == -math.inf:
        return -math.inf
    return m + math.log(sum(math.exp(v - m) for v in values))


def viterbi(name: str, log_probs: dict[str, float]) -> tuple[float, list[str]]:
    """The most probable segmentation of ``name`` and its log-probability."""
    n = len(name)
    max_len = max(len(t) for t in log_probs)
    best = [-math.inf] * (n + 1)
    back = [0] * (n + 1)
    best[0] = 0.0
    for j in range(1, n + 1):
        for i in range(max(0, j - max_len), j):
            lp = log_probs.get(name[i:j])
            if lp is not None and best[i] + lp > best[j]:
                best[j], back[j] = best[i] + lp, i
    pieces, j = [], n
    while j > 0:
        pieces.append(name[back[j]:j])
        j = back[j]
    return best[n], pieces[::-1]


def _forward_backward(name: str, log_probs: dict[str, float], max_len: int
                      ) -> tuple[float, list[tuple[str, float]]]:
    """log P(name) summed over segmentations, and the posterior count of every token occurrence."""
    n = len(name)
    alpha = [-math.inf] * (n + 1)
    alpha[0] = 0.0
    for j in range(1, n + 1):
        terms = [alpha[i] + log_probs[name[i:j]] for i in range(max(0, j - max_len), j) if name[i:j] in log_probs]
        alpha[j] = _logsumexp(terms) if terms else -math.inf
    beta = [-math.inf] * (n + 1)
    beta[n] = 0.0
    for i in range(n - 1, -1, -1):
        terms = [log_probs[name[i:j]] + beta[j] for j in range(i + 1, min(n, i + max_len) + 1)
                 if name[i:j] in log_probs]
        beta[i] = _logsumexp(terms) if terms else -math.inf
    z = alpha[n]
    posts = []
    for i in range(n):
        for j in range(i + 1, min(n, i + max_len) + 1):
            t = name[i:j]
            if t in log_probs:
                posts.append((t, math.exp(alpha[i] + log_probs[t] + beta[j] - z)))
    return z, posts


def em_round(counts: Counter, log_probs: dict[str, float]) -> tuple[dict[str, float], float]:
    """One EM round. Returns the new log-probabilities and the log-likelihood *before* the update."""
    max_len = max(len(t) for t in log_probs)
    expected: Counter = Counter()
    loglik = 0.0
    for name, c in counts.items():
        z, posts = _forward_backward(name, log_probs, max_len)
        loglik += c * z
        for t, p in posts:
            expected[t] += c * p
    total = sum(expected.values())
    new = {t: math.log(expected[t] / total) if expected[t] > 0 else -1e9 for t in log_probs}
    return new, loglik


def log_likelihood(counts: Counter, log_probs: dict[str, float]) -> float:
    max_len = max(len(t) for t in log_probs)
    return sum(c * _forward_backward(n, log_probs, max_len)[0] for n, c in counts.items())


def train_unigram(names: Sequence[str], size: int, *, seed_size: int = 2000, max_piece: int = 6,
                  em_rounds: int = 5, prune_fraction: float = 0.2, final_rounds: int = 2,
                  history: list[float] | None = None) -> TokenVocabulary:
    """Unigram LM with ``size`` tokens in total. ``history`` (if given) receives the
    log-likelihood measured before every EM update, in order."""
    if size < 27:
        raise ValueError("size must be at least 27")
    counts = Counter(names)
    for n in counts:
        if not n or any(ch not in LETTERS for ch in n):
            raise ValueError(f"names must be non-empty strings over a–z, got {n!r}")
    freq: Counter = Counter()
    for n, c in counts.items():
        for i in range(len(n)):
            for j in range(i + 1, min(len(n), i + max_piece) + 1):
                freq[n[i:j]] += c
    letters = {ch: freq.get(ch, 0) for ch in LETTERS}
    candidates = sorted((t for t, f in freq.items() if len(t) >= 2 and f >= 2), key=lambda t: (-freq[t], t))
    seed = candidates[:seed_size]
    total = sum(freq[t] for t in seed) + sum(letters.values()) + len(LETTERS)
    log_probs = {t: math.log(freq[t] / total) for t in seed}
    log_probs.update({ch: math.log((letters[ch] + 1) / total) for ch in LETTERS})   # +1: unseen letters stay usable

    def run(rounds: int) -> None:
        nonlocal log_probs
        for _ in range(rounds):
            log_probs, ll = em_round(counts, log_probs)
            if history is not None:
                history.append(ll)

    def prune_loss(t: str) -> float:
        """Likelihood lost if t is replaced by its best split into the other tokens (Viterbi
        frequency × log-probability difference), as in SentencePiece."""
        others = {k: v for k, v in log_probs.items() if k != t}
        alt, _ = viterbi(t, others)
        return viterbi_freq.get(t, 0.0) * (log_probs[t] - alt)

    run(em_rounds)
    target = size - 27
    while sum(1 for t in log_probs if len(t) >= 2) > target:
        viterbi_freq: Counter = Counter()
        for n, c in counts.items():
            for piece in viterbi(n, log_probs)[1]:
                viterbi_freq[piece] += c
        multi = [t for t in log_probs if len(t) >= 2]
        drop = max(1, min(len(multi) - target, int(prune_fraction * len(multi))))
        losses = sorted(multi, key=lambda t: (prune_loss(t), t))
        for t in losses[:drop]:
            del log_probs[t]
        run(final_rounds)
    run(final_rounds)
    multi = sorted((t for t in log_probs if len(t) >= 2), key=lambda t: (-log_probs[t], t))
    tokens = (*BASE, *multi)
    lps = (0.0, *(log_probs[ch] for ch in LETTERS), *(log_probs[t] for t in multi))
    return TokenVocabulary(kind="unigram", tokens=tokens, log_probs=lps)


def train(kind: str, names: Sequence[str], size: int) -> TokenVocabulary:
    if kind == "bpe":
        return train_bpe(names, size)
    if kind == "unigram":
        return train_unigram(names, size)
    if kind == "char":
        return char_vocabulary()
    raise ValueError(f"unknown tokenizer kind {kind!r}")
