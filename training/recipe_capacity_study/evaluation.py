"""Evaluation for the recipe and capacity study (Stage 0 specification §5).

NLL per character over every predicted target, the end-of-name token included, summed in float64,
with per-position sums and counts (position t = the number of characters read before the target;
0 = right after BOS). This is the computation of the earlier studies.

An ensemble averages the members' *probabilities* for each target; its NLL is −log of that mean,
computed as log-mean-exp of the members' log-probabilities.
"""
from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from utils.data import NextTokenSequences

MAX_LEN = 16
EVAL_BATCH_SIZE = 1024


def _result(sums: torch.Tensor, counts: torch.Tensor) -> dict[str, Any]:
    total, n = float(sums.sum()), int(counts.sum())
    return {"nll": total / n, "sum": total, "count": n,
            "by_position": {"sum": sums.tolist(), "count": counts.tolist()}}


def _target_log_probs(model: nn.Module, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """log p(target) for every row and position, [b, T], as float64 (padding positions hold junk).

    Computed in the model's precision by ``F.cross_entropy``, exactly as the Transformer study's
    ``evaluate``, so that published dev values are reproduced to the last bit (Stage 1b gate)."""
    nll = F.cross_entropy(model(x).transpose(1, 2), y.clamp(min=0), reduction="none")
    return -nll.double()


def evaluate(model: nn.Module, seqs: NextTokenSequences, batch_size: int = EVAL_BATCH_SIZE) -> dict[str, Any]:
    """Token-weighted NLL in evaluation mode; restores the model's mode afterwards."""
    return evaluate_ensemble([model], seqs, batch_size)


def evaluate_ensemble(models: Sequence[nn.Module], seqs: NextTokenSequences,
                      batch_size: int = EVAL_BATCH_SIZE) -> dict[str, Any]:
    """NLL of the probability average of ``models`` (one model: that model's NLL)."""
    if not models:
        raise ValueError("at least one model is needed")
    modes = [m.training for m in models]
    T = seqs.inputs.shape[1]
    sums = torch.zeros(T, dtype=torch.float64)
    counts = torch.zeros(T, dtype=torch.long)
    try:
        for m in models:
            m.eval()
        with torch.no_grad():
            for start in range(0, seqs.inputs.shape[0], batch_size):
                x = seqs.inputs[start:start + batch_size]
                y = seqs.targets[start:start + batch_size]
                mask = seqs.mask[start:start + batch_size]
                if len(models) == 1:
                    nll = -_target_log_probs(models[0], x, y)
                else:
                    stacked = torch.stack([_target_log_probs(m, x, y) for m in models])    # [M, b, T]
                    nll = -(torch.logsumexp(stacked, dim=0) - math.log(len(models)))
                sums += (nll * mask).sum(0)
                counts += mask.sum(0)
    finally:
        for m, mode in zip(models, modes):
            m.train(mode)
    out = _result(sums, counts)
    if out["count"] != seqs.num_targets:
        raise RuntimeError("evaluation did not cover every target")
    return out


# =================================================================== per character (Stage 5)
def per_char_canonical(model: nn.Module, seqs: NextTokenSequences, names: Sequence[str]) -> float:
    """NLL per character of the canonical segmentation: summed token NLL (EOS included) divided by
    Σ (letters + 1). For a character vocabulary this is the ordinary NLL."""
    return evaluate(model, seqs)["sum"] / sum(len(n) + 1 for n in names)


def per_char_all_segmentations(model: nn.Module, names: Sequence[str], vocab: Any,
                               limit: int = 50_000, batch_size: int = EVAL_BATCH_SIZE) -> dict[str, Any]:
    """NLL per character with P(name) summed over every segmentation into vocabulary tokens.

    Each segmentation is scored as its own sequence (the model's history differs between them),
    and the per-name probabilities are combined with log-sum-exp. Returns None as ``nll`` if any
    name has more than ``limit`` segmentations."""
    from utils.data import pad_sequences

    rows, counts = [], []
    for name in names:
        segs = vocab.segmentations(name, limit)
        if segs is None:
            return {"nll": None, "max_segmentations": None, "reason": f"{name!r} has more than {limit}"}
        counts.append(len(segs))
        rows.extend(segs)
    inputs, lengths = pad_sequences([[vocab.bos_id, *ids] for ids in rows], pad_value=vocab.pad_id, max_len=MAX_LEN)
    targets, _ = pad_sequences([[*ids, vocab.eos_id] for ids in rows], pad_value=-100, max_len=MAX_LEN)
    mask = torch.arange(inputs.shape[1]).unsqueeze(0) < lengths.unsqueeze(1)
    seq_logp = torch.empty(len(rows), dtype=torch.float64)
    was = model.training
    model.eval()
    try:
        with torch.no_grad():
            for start in range(0, len(rows), batch_size):
                x, y, m = (t[start:start + batch_size] for t in (inputs, targets, mask))
                seq_logp[start:start + batch_size] = (_target_log_probs(model, x, y) * m).sum(1)
    finally:
        model.train(was)
    per_name = torch.empty(len(names), dtype=torch.float64)
    start = 0
    for k, c in enumerate(counts):                                  # a name's segmentations are consecutive rows
        per_name[k] = torch.logsumexp(seq_logp[start:start + c], 0)
        start += c
    chars = sum(len(n) + 1 for n in names)
    return {"nll": float(-per_name.sum()) / chars, "max_segmentations": max(counts),
            "mean_segmentations": sum(counts) / len(counts)}


def per_name_nll(model: nn.Module, seqs: NextTokenSequences, batch_size: int = EVAL_BATCH_SIZE) -> torch.Tensor:
    """−log P(name) for every row of ``seqs`` (its canonical tokens and the final EOS), float64 [N]."""
    mode = model.training
    out = []
    try:
        model.eval()
        with torch.no_grad():
            for start in range(0, seqs.inputs.shape[0], batch_size):
                x, y = seqs.inputs[start:start + batch_size], seqs.targets[start:start + batch_size]
                out.append((-_target_log_probs(model, x, y) * seqs.mask[start:start + batch_size]).sum(1))
    finally:
        model.train(mode)
    return torch.cat(out)


def per_char_by_length(nll: torch.Tensor, names: Sequence[str]) -> dict[int, dict[str, float]]:
    """NLL per character (letters + 1) by name length, with the number of names of each length."""
    groups: dict[int, list[float]] = {}
    for v, n in zip(nll.tolist(), names):
        groups.setdefault(len(n), []).append(v)
    return {L: {"nll": sum(v) / (len(v) * (L + 1)), "names": len(v)} for L, v in sorted(groups.items())}
