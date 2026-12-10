"""Configurable decoder-only Transformer, Model 03 (specification: ``transformer_v2_spec.md``).

At its default options Model 03 is Model 02 (GPT-2 style: learned positions, pre-LayerNorm with a
final LayerNorm, GELU, biases, scaled residual initialisation, tied output). Four options, each one
well-defined change, can be switched on independently (spec §3):

* ``norm="rmsnorm"``: RMSNorm (Zhang & Sennrich, 2019) instead of LayerNorm;
* ``ffn="swiglu"``: SwiGLU feed-forward block (Shazeer, 2020), no biases, width round(8d/3);
* ``positions="rope"``: rotary positions (Su et al., 2021) instead of a learned table;
* ``dropout=p``: dropout on the attention weights and on each residual branch, with masks drawn
  only from the model's own dropout generator.

This file does not import ``transformer.py``, which is hash-pinned by the Transformer study's
freeze; equality with Model 02 at the defaults is checked by tests instead (spec §13.2). Every
computation is written out on tensors and autograd (spec §6).
"""
from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from utils.checkpoint import load_checkpoint, restore_model
from utils.generation import sample_next_token
from utils.reproducibility import make_generator
from utils.vocabulary import Vocabulary, VocabularyError

MAX_LEN = 16
NORMS = ("layernorm", "rmsnorm")
FFNS = ("gelu", "swiglu")
POSITIONS = ("learned", "rope")
NORM_EPS = 1e-5
INIT_STD, POS_STD = 0.02, 0.01
ROPE_BASE = 10_000.0
# What the model uses from a vocabulary (spec §5, as amended for Stage 5 token vocabularies)
VOCAB_INTERFACE = ("num_classes", "pad_id", "bos_id", "eos_id", "decode", "to_dict")


class IncompatibleCheckpointError(ValueError):
    """A checkpoint does not belong to this model class, configuration or vocabulary."""


# =================================================================== configuration (§9)
@dataclass(frozen=True)
class TransformerV2Config:
    """Architecture and dropout rate. Everything not listed is fixed (spec §3)."""

    d_model: int = 42
    num_layers: int = 1
    num_heads: int = 3
    max_len: int = MAX_LEN
    norm: str = "layernorm"
    ffn: str = "gelu"
    positions: str = "learned"
    dropout: float = 0.0

    def __post_init__(self) -> None:
        for name in ("d_model", "num_layers", "num_heads", "max_len"):
            v = getattr(self, name)
            if isinstance(v, bool) or not isinstance(v, int) or v < 1:
                raise ValueError(f"{name} must be a positive int, got {v!r}")
        if self.max_len != MAX_LEN:
            raise ValueError(f"max_len must be {MAX_LEN}, got {self.max_len}")
        if self.d_model % self.num_heads:
            raise ValueError(f"d_model ({self.d_model}) must be divisible by num_heads ({self.num_heads})")
        for name, allowed in (("norm", NORMS), ("ffn", FFNS), ("positions", POSITIONS)):
            if getattr(self, name) not in allowed:
                raise ValueError(f"{name} must be one of {allowed}, got {getattr(self, name)!r}")
        if self.positions == "rope" and self.d_k % 2:
            raise ValueError(f"rotary positions need an even head dimension, got d_k = {self.d_k}")
        p = self.dropout
        if isinstance(p, bool) or not isinstance(p, (int, float)) or not 0.0 <= float(p) < 1.0:
            raise ValueError(f"dropout must be a number in [0, 1), got {p!r}")
        object.__setattr__(self, "dropout", float(p))

    @property
    def d_k(self) -> int:
        return self.d_model // self.num_heads

    @property
    def d_ff(self) -> int:
        return 4 * self.d_model if self.ffn == "gelu" else round(8 * self.d_model / 3)


def parameter_count(config: TransformerV2Config, num_classes: int = 27) -> int:
    """Closed form of spec §4.3."""
    d, L = config.d_model, config.num_layers
    n = 2 * d if config.norm == "layernorm" else d
    ffn = 8 * d * d + 5 * d if config.ffn == "gelu" else 3 * d * config.d_ff
    block = 4 * d * d + 4 * d + ffn + 2 * n
    positions = config.max_len * d if config.positions == "learned" else 0
    return L * block + num_classes * d + positions + n


# =================================================================== shared computations (§4.2)
def causal_mask(T: int, device: torch.device | str = "cpu") -> torch.Tensor:
    """[T, T] bool, True where the key is in the future (s > t): those scores become −∞."""
    return torch.ones(T, T, dtype=torch.bool, device=device).triu(1)


def layer_norm(x: torch.Tensor, gamma: torch.Tensor, beta: torch.Tensor, eps: float) -> torch.Tensor:
    """LayerNorm over the last dimension, biased variance."""
    mu = x.mean(dim=-1, keepdim=True)
    var = (x - mu).pow(2).mean(dim=-1, keepdim=True)
    return gamma * (x - mu) / torch.sqrt(var + eps) + beta


def rms_norm(x: torch.Tensor, gamma: torch.Tensor, eps: float) -> torch.Tensor:
    """RMSNorm over the last dimension: γ ⊙ x / √(mean(x²) + ε); no centring, no bias."""
    return gamma * x / torch.sqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps)


def gelu_tanh(z: torch.Tensor) -> torch.Tensor:
    """GELU, tanh approximation, as in GPT-2's released code."""
    return 0.5 * z * (1.0 + torch.tanh(math.sqrt(2.0 / math.pi) * (z + 0.044715 * z.pow(3))))


def silu(z: torch.Tensor) -> torch.Tensor:
    """SiLU (swish): z · σ(z)."""
    return z * torch.sigmoid(z)


def dropout(x: torch.Tensor, p: float, generator: torch.Generator) -> torch.Tensor:
    """Inverted dropout: keep each element with probability 1 − p and scale kept values by 1/(1 − p).

    The mask is drawn from ``generator`` only (never the global random state)."""
    keep = torch.rand(x.shape, generator=generator, dtype=torch.float32) >= p
    return x * keep.to(x.dtype) / (1.0 - p)


def rope_tables(max_len: int, d_k: int) -> tuple[torch.Tensor, torch.Tensor]:
    """cos and sin of p · θ_i, θ_i = 10000^(−2i/d_k), as [max_len, d_k/2] float64 tables."""
    p = torch.arange(max_len, dtype=torch.float64).unsqueeze(1)
    theta = ROPE_BASE ** (-torch.arange(0, d_k, 2, dtype=torch.float64) / d_k)
    angles = p * theta
    return torch.cos(angles), torch.sin(angles)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Rotate interleaved pairs (2i, 2i + 1) of x [B, H, T, d_k] by the angles cos, sin [B, 1, T, d_k/2]."""
    x0, x1 = x[..., 0::2], x[..., 1::2]
    r0 = x0 * cos - x1 * sin
    r1 = x0 * sin + x1 * cos
    return torch.stack((r0, r1), dim=-1).flatten(-2)


def causal_self_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, num_heads: int,
                          mask: torch.Tensor, rope: tuple[torch.Tensor, torch.Tensor] | None = None,
                          drop: Any = None) -> torch.Tensor:
    """Multi-head scaled dot-product attention with a causal mask.

    q, k, v: [B, T, d] (already projected). ``rope``: (cos, sin) as [B, 1, T, d_k/2], or None.
    ``drop``: a function applied to the attention weights, or None. Returns the heads [B, T, d].
    """
    B, T, d = q.shape
    d_k = d // num_heads

    def split(x: torch.Tensor) -> torch.Tensor:
        return x.view(B, T, num_heads, d_k).transpose(1, 2)            # [B, H, T, d_k]

    qh, kh, vh = split(q), split(k), split(v)
    if rope is not None:
        qh, kh = apply_rope(qh, *rope), apply_rope(kh, *rope)
    scores = qh @ kh.transpose(-2, -1) / math.sqrt(d_k)                 # [B, H, T, T]
    scores = scores.masked_fill(mask, float("-inf"))
    weights = torch.softmax(scores, dim=-1)
    if drop is not None:
        weights = drop(weights)
    heads = weights @ vh                                                # [B, H, T, d_k]
    return heads.transpose(1, 2).reshape(B, T, d)


# =================================================================== modules
def _normal(shape: tuple[int, ...], std: float, g: torch.Generator) -> torch.Tensor:
    return (std * torch.randn(*shape, generator=g, dtype=torch.float64)).float()


class NormParams(nn.Module):
    """γ (and β for LayerNorm) of one norm; the computation is :func:`layer_norm` or :func:`rms_norm`."""

    def __init__(self, d: int, kind: str) -> None:
        super().__init__()
        self.kind = kind
        self.gamma = nn.Parameter(torch.ones(d))
        self.beta = nn.Parameter(torch.zeros(d)) if kind == "layernorm" else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.kind == "layernorm":
            return layer_norm(x, self.gamma, self.beta, NORM_EPS)
        return rms_norm(x, self.gamma, NORM_EPS)


class TransformerV2Block(nn.Module):
    """Pre-norm block: u = h + Drop(MHA(N₁(h))), h' = u + Drop(FFN(N₂(u)))."""

    def __init__(self, config: TransformerV2Config, g: torch.Generator) -> None:
        super().__init__()
        d, f, L = config.d_model, config.d_ff, config.num_layers
        self.config = config
        resid_std = INIT_STD / math.sqrt(2 * L)
        # Weights are stored [out, in] and applied as x @ Wᵀ. Fixed draw order (§7):
        # Q, K, V, O, then W1, W2 (GELU) or W_g, W_u, W_d (SwiGLU).
        self.w_q, self.w_k, self.w_v = (nn.Parameter(_normal((d, d), INIT_STD, g)) for _ in range(3))
        self.w_o = nn.Parameter(_normal((d, d), resid_std, g))
        if config.ffn == "gelu":
            self.w_1 = nn.Parameter(_normal((f, d), INIT_STD, g))
            self.w_2 = nn.Parameter(_normal((d, f), resid_std, g))
        else:
            self.w_g = nn.Parameter(_normal((f, d), INIT_STD, g))
            self.w_u = nn.Parameter(_normal((f, d), INIT_STD, g))
            self.w_d = nn.Parameter(_normal((d, f), resid_std, g))
        self.b_q, self.b_k, self.b_v, self.b_o = (nn.Parameter(torch.zeros(d)) for _ in range(4))
        if config.ffn == "gelu":
            self.b_1 = nn.Parameter(torch.zeros(f))
            self.b_2 = nn.Parameter(torch.zeros(d))
        self.ln_1 = NormParams(d, config.norm)
        self.ln_2 = NormParams(d, config.norm)

    @staticmethod
    def _linear(x: torch.Tensor, w: torch.Tensor, b: torch.Tensor | None) -> torch.Tensor:
        y = x @ w.transpose(0, 1)
        return y if b is None else y + b

    def attention(self, x: torch.Tensor, mask: torch.Tensor, rope: tuple[torch.Tensor, torch.Tensor] | None,
                  drop: Any) -> torch.Tensor:
        q = self._linear(x, self.w_q, self.b_q)
        k = self._linear(x, self.w_k, self.b_k)
        v = self._linear(x, self.w_v, self.b_v)
        heads = causal_self_attention(q, k, v, self.config.num_heads, mask, rope, drop)
        return self._linear(heads, self.w_o, self.b_o)

    def ffn(self, x: torch.Tensor) -> torch.Tensor:
        if self.config.ffn == "gelu":
            return self._linear(gelu_tanh(self._linear(x, self.w_1, self.b_1)), self.w_2, self.b_2)
        gate = silu(self._linear(x, self.w_g, None))
        return self._linear(gate * self._linear(x, self.w_u, None), self.w_d, None)

    def forward(self, x: torch.Tensor, mask: torch.Tensor, rope: tuple[torch.Tensor, torch.Tensor] | None = None,
                drop: Any = None) -> torch.Tensor:
        a = self.attention(self.ln_1(x), mask, rope, drop)
        u = x + (a if drop is None else drop(a))
        f = self.ffn(self.ln_2(u))
        return u + (f if drop is None else drop(f))


# =================================================================== the model
@dataclass(frozen=True)
class TransformerV2Sample:
    """One generated sample: ``text`` between BOS and EOS (or up to ``max_length``); ``finished``
    is ``True`` iff EOS was drawn."""

    text: str
    finished: bool


class TransformerV2LanguageModel(nn.Module):
    """Model 03 (spec §3–§8). ``forward(inputs, positions=None)`` → logits [B, T, 27]."""

    def __init__(self, vocab: Vocabulary, config: TransformerV2Config = TransformerV2Config(),  # noqa: B008
                 *, generator: torch.Generator) -> None:
        super().__init__()
        missing = [a for a in VOCAB_INTERFACE if not hasattr(vocab, a)]
        if missing:
            raise TypeError(f"vocab must provide {VOCAB_INTERFACE} (a utils.vocabulary.Vocabulary or a token "
                            f"vocabulary); {type(vocab).__name__} lacks {missing}")
        if not isinstance(config, TransformerV2Config):
            raise TypeError(f"config must be a TransformerV2Config, got {type(config).__name__}")
        if not isinstance(generator, torch.Generator) or generator.device.type != "cpu":
            raise TypeError("generator must be a CPU torch.Generator")
        self.vocab, self.config = vocab, config
        K, d = vocab.num_classes, config.d_model
        # Fixed draw order (§7): token embedding, learned positions (if any), then each block.
        self.token_embedding = nn.Parameter(_normal((K, d), INIT_STD, generator))      # E [K, d], tied
        if config.positions == "learned":
            self.position_embedding = nn.Parameter(_normal((config.max_len, d), POS_STD, generator))
            self.register_buffer("rope_cos", None, persistent=False)
            self.register_buffer("rope_sin", None, persistent=False)
        else:
            self.position_embedding = None
            cos, sin = rope_tables(config.max_len, config.d_k)
            self.register_buffer("rope_cos", cos, persistent=False)
            self.register_buffer("rope_sin", sin, persistent=False)
        self.blocks = nn.ModuleList(TransformerV2Block(config, generator) for _ in range(config.num_layers))
        self.final_ln = NormParams(d, config.norm)
        self._dropout_generator: torch.Generator | None = None

    # ------------------------------------------------------------ properties
    @property
    def num_classes(self) -> int:
        return self.vocab.num_classes

    @property
    def device(self) -> torch.device:
        return self.token_embedding.device

    @property
    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    @property
    def dropout_generator(self) -> torch.Generator | None:
        return self._dropout_generator

    def set_dropout_generator(self, generator: torch.Generator) -> None:
        """The only source of dropout masks; its state is saved and restored by the training code."""
        if not isinstance(generator, torch.Generator) or generator.device.type != "cpu":
            raise TypeError("the dropout generator must be a CPU torch.Generator")
        self._dropout_generator = generator

    def extra_repr(self) -> str:
        c = self.config
        return (f"d={c.d_model}, L={c.num_layers}, H={c.num_heads}, norm={c.norm}, ffn={c.ffn}, "
                f"positions={c.positions}, dropout={c.dropout}, params={self.num_parameters}")

    # ------------------------------------------------------------ validation (§5)
    def _validate(self, inputs: torch.Tensor, positions: torch.Tensor | None) -> torch.Tensor:
        if not isinstance(inputs, torch.Tensor) or inputs.dtype != torch.long or inputs.dim() != 2:
            raise ValueError("inputs must be a [B, T] int64 tensor")
        T, pad = inputs.shape[1], self.vocab.pad_id
        if not 1 <= T <= self.config.max_len:
            raise ValueError(f"T must be in 1 … {self.config.max_len}, got {T}")
        if inputs.numel() and (inputs.min() < 0 or inputs.max() > pad):
            raise ValueError(f"input ids must be in 0 … {pad} (PAD = {pad})")
        valid = inputs != pad
        if inputs.numel() and bool((valid[:, 1:] & ~valid[:, :-1]).any()):
            raise ValueError("PAD must be right-contiguous: no valid id after a PAD")
        if positions is not None:
            if not isinstance(positions, torch.Tensor) or positions.dtype != torch.long \
                    or positions.shape != inputs.shape:
                raise ValueError("positions must be an int64 tensor with the shape of inputs")
            if positions.numel() and (positions.min() < 0 or positions.max() >= self.config.max_len):
                raise ValueError(f"positions must be in 0 … {self.config.max_len - 1}")
            both = valid[:, 1:] & valid[:, :-1]
            if bool(((positions[:, 1:] < positions[:, :-1]) & both).any()):
                raise ValueError("positions must be non-decreasing along valid rows")
        return valid

    # ------------------------------------------------------------ forward (§8)
    def _dropout_fn(self) -> Any:
        p = self.config.dropout
        if not self.training or p == 0.0:
            return None
        g = self._dropout_generator
        if g is None:
            raise RuntimeError("training with dropout > 0 needs a dropout generator (set_dropout_generator)")
        return lambda x: dropout(x, p, g)

    def forward(self, inputs: torch.Tensor, positions: torch.Tensor | None = None) -> torch.Tensor:
        valid = self._validate(inputs, positions)
        drop = self._dropout_fn()
        x_hat = torch.where(valid, inputs, torch.zeros_like(inputs))          # PAD → 0, never looked up
        if positions is None:
            positions = torch.arange(inputs.shape[1], device=inputs.device).expand_as(inputs)
        h = self.token_embedding[x_hat]                                      # [B, T, d]
        rope = None
        if self.config.positions == "learned":
            h = h + self.position_embedding[positions]
        else:
            rope = (self.rope_cos[positions].unsqueeze(1).to(h.dtype),       # [B, 1, T, d_k/2]
                    self.rope_sin[positions].unsqueeze(1).to(h.dtype))
        mask = causal_mask(inputs.shape[1], h.device)
        for block in self.blocks:
            h = block(h, mask, rope, drop)
        h = self.final_ln(h)
        return h @ self.token_embedding.transpose(0, 1)                      # tied output, no bias

    # ------------------------------------------------------------ generation (§15)
    @torch.no_grad()
    def generate(self, num_samples: int, *, max_length: int = MAX_LEN - 1, generator: torch.Generator | None = None,
                 temperature: float = 1.0, top_k: int | None = None, top_p: float | None = None
                 ) -> list[TransformerV2Sample]:
        """Ancestral sampling from BOS in evaluation mode (no dropout), with Model 02's semantics:
        EOS finishes a sample; a sample that already has ``max_length`` characters gets one
        further draw (EOS finishes it, anything else stops it unfinished)."""
        if isinstance(num_samples, bool) or not isinstance(num_samples, int) or num_samples < 1:
            raise ValueError(f"num_samples must be a positive int, got {num_samples!r}")
        if not 1 <= max_length <= self.config.max_len - 1:
            raise ValueError(f"max_length must be in 1 … {self.config.max_len - 1}")
        bos, eos = self.vocab.bos_id, self.vocab.eos_id
        chars: list[list[int]] = [[] for _ in range(num_samples)]
        finished = [False] * num_samples
        active = list(range(num_samples))
        was_training = self.training
        self.eval()
        try:
            while active:
                prefix = torch.tensor([[bos, *chars[k]] for k in active], dtype=torch.long, device=self.device)
                drawn = sample_next_token(self(prefix)[:, -1, :], temperature=temperature, top_k=top_k,
                                          top_p=top_p, generator=generator).tolist()
                still = []
                for k, token in zip(active, drawn):
                    if token == eos:
                        finished[k] = True
                    elif len(chars[k]) < max_length:
                        chars[k].append(token)
                        still.append(k)
                active = still
        finally:
            self.train(was_training)
        return [TransformerV2Sample(self.vocab.decode(ids, strip_bos=False, stop_at_eos=False), done)
                for ids, done in zip(chars, finished)]

    # ------------------------------------------------------------ checkpoint (§14)
    def config_dict(self) -> dict[str, Any]:
        return asdict(self.config)

    @classmethod
    def from_checkpoint(cls, path: str | Path, *, expected_vocab: Vocabulary | None = None,
                        expected_config: TransformerV2Config | None = None,
                        map_location: str | torch.device = "cpu") -> TransformerV2LanguageModel:
        """Rebuild from a checkpoint written with ``config={"model": model.config_dict()}`` and the
        vocabulary; refuses a different class, configuration or vocabulary."""
        ckpt = load_checkpoint(path, map_location="cpu")
        if ckpt.get("model_class") != cls.__name__:
            raise IncompatibleCheckpointError(f"{path} holds a {ckpt.get('model_class')!r}, not a {cls.__name__}")
        try:
            vocab = Vocabulary.from_dict(ckpt["vocab"])
        except (VocabularyError, KeyError, TypeError) as exc:
            raise IncompatibleCheckpointError(f"{path}: invalid or missing vocabulary: {exc}") from exc
        if expected_vocab is not None and expected_vocab != vocab:
            raise IncompatibleCheckpointError("vocabulary mismatch")
        model_cfg = (ckpt.get("config") or {}).get("model")
        if not isinstance(model_cfg, Mapping):
            raise IncompatibleCheckpointError(f"{path} has no config['model']")
        try:
            config = TransformerV2Config(**model_cfg)
        except (TypeError, ValueError) as exc:
            raise IncompatibleCheckpointError(f"{path}: invalid model config: {exc}") from exc
        if expected_config is not None and config != expected_config:
            raise IncompatibleCheckpointError(f"configuration mismatch: {config} != {expected_config}")
        model = cls(vocab, config, generator=make_generator(0))  # weights are overwritten below
        try:
            restore_model(model, ckpt, strict=True)
        except RuntimeError as exc:
            raise IncompatibleCheckpointError(f"{path}: weights do not match the config: {exc}") from exc
        return model.to(map_location)
