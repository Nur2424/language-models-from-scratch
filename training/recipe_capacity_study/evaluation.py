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
