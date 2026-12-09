"""Independent float64 reference implementation of Model 03 (spec §13.2).

Written from the specification, not from ``transformer_v2.py``: explicit loops over names,
positions, heads and rotation pairs; its own softmax, norms, GELU, SiLU and rotary angles, using
only ``math`` for the scalar functions. It reads the model's parameters by name and its
configuration, nothing else. Dropout is not modelled: the reference is the evaluation-mode network.
"""
from __future__ import annotations

import math

import torch

EPS = 1e-5


def _ln(x: torch.Tensor, gamma: torch.Tensor, beta: torch.Tensor) -> torch.Tensor:
    n = x.numel()
    mean = sum(float(v) for v in x) / n
    var = sum((float(v) - mean) ** 2 for v in x) / n
    return torch.tensor([(float(v) - mean) / math.sqrt(var + EPS) for v in x], dtype=torch.float64) * gamma + beta


def _rms(x: torch.Tensor, gamma: torch.Tensor) -> torch.Tensor:
    n = x.numel()
    ms = sum(float(v) ** 2 for v in x) / n
    return torch.tensor([float(v) / math.sqrt(ms + EPS) for v in x], dtype=torch.float64) * gamma


def _gelu(x: torch.Tensor) -> torch.Tensor:
    c = math.sqrt(2.0 / math.pi)
    return torch.tensor([0.5 * z * (1.0 + math.tanh(c * (z + 0.044715 * z ** 3))) for z in x.tolist()],
                        dtype=torch.float64)


def _silu(x: torch.Tensor) -> torch.Tensor:
    return torch.tensor([z / (1.0 + math.exp(-z)) for z in x.tolist()], dtype=torch.float64)


def _rotate(x: torch.Tensor, p: int) -> torch.Tensor:
    """Rotate each pair (2i, 2i + 1) of one head's vector by the angle p · 10000^(−2i/d_k)."""
    dk = x.numel()
    out = x.clone()
    for i in range(dk // 2):
        a = p * 10000.0 ** (-2 * i / dk)
        c, s = math.cos(a), math.sin(a)
        x0, x1 = float(x[2 * i]), float(x[2 * i + 1])
        out[2 * i] = x0 * c - x1 * s
        out[2 * i + 1] = x0 * s + x1 * c
    return out


def reference_logits(model, inputs: torch.Tensor, positions: torch.Tensor | None = None) -> torch.Tensor:
    cfg = model.config
    P = {n: p.detach().to(torch.float64) for n, p in model.named_parameters()}
    E = P["token_embedding"]
    d, H, L = cfg.d_model, cfg.num_heads, cfg.num_layers
    dk = d // H
    pad = model.vocab.pad_id
    B, T = inputs.shape
    out = torch.zeros(B, T, E.shape[0], dtype=torch.float64)

    def norm(prefix: str, x: torch.Tensor) -> torch.Tensor:
        if cfg.norm == "layernorm":
            return _ln(x, P[f"{prefix}.gamma"], P[f"{prefix}.beta"])
        return _rms(x, P[f"{prefix}.gamma"])

    def lin(prefix: str, name: str, x: torch.Tensor) -> torch.Tensor:
        y = P[f"{prefix}.w_{name}"] @ x
        b = P.get(f"{prefix}.b_{name}")
        return y if b is None else y + b

    for b in range(B):
        ids = [0 if v == pad else v for v in inputs[b].tolist()]
        pos = list(range(T)) if positions is None else positions[b].tolist()
        if cfg.positions == "learned":
            h = [E[ids[t]] + P["position_embedding"][pos[t]] for t in range(T)]
        else:
            h = [E[ids[t]].clone() for t in range(T)]
        for layer in range(L):
            pre = f"blocks.{layer}"
            a_in = [norm(f"{pre}.ln_1", x) for x in h]
            q = [lin(pre, "q", x) for x in a_in]
            k = [lin(pre, "k", x) for x in a_in]
            v = [lin(pre, "v", x) for x in a_in]
            attn = []
            for t in range(T):
                heads = []
                for hd in range(H):
                    sl = slice(hd * dk, (hd + 1) * dk)
                    qt = q[t][sl] if cfg.positions == "learned" else _rotate(q[t][sl], pos[t])
                    ks = [k[s][sl] if cfg.positions == "learned" else _rotate(k[s][sl], pos[s]) for s in range(t + 1)]
                    scores = [sum(float(a) * float(c) for a, c in zip(qt, ks[s])) / math.sqrt(dk)
                              for s in range(t + 1)]
                    m = max(scores)
                    ex = [math.exp(s_ - m) for s_ in scores]
                    z = sum(ex)
                    heads.append(sum((e / z) * v[s][sl] for s, e in enumerate(ex)))
                attn.append(lin(pre, "o", torch.cat(heads)))

            def ffn(x: torch.Tensor) -> torch.Tensor:
                if cfg.ffn == "gelu":
                    return P[f"{pre}.w_2"] @ _gelu(P[f"{pre}.w_1"] @ x + P[f"{pre}.b_1"]) + P[f"{pre}.b_2"]
                return P[f"{pre}.w_d"] @ (_silu(P[f"{pre}.w_g"] @ x) * (P[f"{pre}.w_u"] @ x))

            u = [h[t] + attn[t] for t in range(T)]
            h = [u[t] + ffn(norm(f"{pre}.ln_2", u[t])) for t in range(T)]
        h = [norm("final_ln", x) for x in h]
        for t in range(T):
            out[b, t] = E @ h[t]
    return out
