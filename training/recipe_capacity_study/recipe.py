"""Training recipe and training loop for the recipe and capacity study (Stage 0 specification §4).

One run trains one Model 03 configuration with one recipe and one seed on one view of the data
(``splits.StudyData``). Runs are deterministic, resumable at epoch boundaries and can stop early at
a rung epoch (successive halving) and later resume with the same full-length schedule.

Run folder: ``config.json``, ``history.jsonl``, ``checkpoint_last.pt`` (resume),
``model_best.pt`` (best selection-set epoch) and, once finished, ``status.json``.
"""
from __future__ import annotations

import hashlib
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.attention.transformer_v2 import TransformerV2Config, TransformerV2LanguageModel
from training.recipe_capacity_study.evaluation import evaluate
from training.recipe_capacity_study.splits import StudyData
from utils.batching import EpochSampler
from utils.checkpoint import load_checkpoint, save_checkpoint
from utils.io import atomic_write_json, read_json
from utils.reproducibility import capture_rng_state, derive_seed, make_generator, restore_rng_state

LN27 = math.log(27)
OPTIMIZERS = ("sgd", "adamw")
SCHEDULES = ("constant", "warmup_cosine")
ADAMW_BETAS = (0.9, 0.999)
ADAMW_EPS = 1e-8
FINISHED = ("completed", "failed_mechanical", "failed_diverged")


# =================================================================== the recipe
@dataclass(frozen=True)
class Recipe:
    """Everything about training except the model and the seed."""

    optimizer: str = "adamw"
    lr: float = 2e-3
    schedule: str = "constant"
    weight_decay: float = 0.0
    decay_embedding: bool = True
    batch_size: int = 32
    epochs: int = 30
    clip_norm: float | None = 1.0
    warmup_fraction: float = 0.02
    final_lr_fraction: float = 0.1

    def __post_init__(self) -> None:
        if self.optimizer not in OPTIMIZERS:
            raise ValueError(f"optimizer must be one of {OPTIMIZERS}, got {self.optimizer!r}")
        if self.schedule not in SCHEDULES:
            raise ValueError(f"schedule must be one of {SCHEDULES}, got {self.schedule!r}")
        for name in ("lr", "warmup_fraction", "final_lr_fraction", "weight_decay"):
            v = getattr(self, name)
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v < 0:
                raise ValueError(f"{name} must be a finite number >= 0, got {v!r}")
            object.__setattr__(self, name, float(v))
        if self.lr <= 0:
            raise ValueError("lr must be positive")
        if self.optimizer == "sgd" and self.weight_decay != 0.0:
            raise ValueError("plain SGD runs without weight decay (the baseline protocol)")
        if not 0.0 < self.warmup_fraction < 1.0 or not 0.0 <= self.final_lr_fraction <= 1.0:
            raise ValueError("warmup_fraction must be in (0, 1) and final_lr_fraction in [0, 1]")
        for name in ("batch_size", "epochs"):
            v = getattr(self, name)
            if isinstance(v, bool) or not isinstance(v, int) or v < 1:
                raise ValueError(f"{name} must be a positive int, got {v!r}")
        if self.clip_norm is not None:
            if isinstance(self.clip_norm, bool) or not isinstance(self.clip_norm, (int, float)) \
                    or not self.clip_norm > 0:
                raise ValueError(f"clip_norm must be positive or None, got {self.clip_norm!r}")
            object.__setattr__(self, "clip_norm", float(self.clip_norm))
        if not isinstance(self.decay_embedding, bool):
            raise ValueError("decay_embedding must be a bool")


def total_steps(recipe: Recipe, num_train_names: int) -> int:
    """S = E · ⌈N / B⌉."""
    return recipe.epochs * -(-num_train_names // recipe.batch_size)


def warmup_steps(recipe: Recipe, total: int) -> int:
    return max(1, round(recipe.warmup_fraction * total))


def lr_at(step: int, total: int, recipe: Recipe) -> float:
    """Learning rate of update ``step`` (0-based) out of ``total``.

    ``constant``: the peak throughout. ``warmup_cosine``: linear warm-up over w steps (the rate of
    update s < w is peak · (s + 1)/w, reaching the peak at s = w − 1), then cosine decay that reaches
    final_lr_fraction · peak at the last update (s = total − 1).
    """
    if not 0 <= step < total:
        raise ValueError(f"step must be in 0 … {total - 1}, got {step}")
    peak = recipe.lr
    if recipe.schedule == "constant":
        return peak
    w = warmup_steps(recipe, total)
    if step < w:
        return peak * (step + 1) / w
    progress = (step + 1 - w) / (total - w)                     # (0, 1]; 1 at the last update
    floor = recipe.final_lr_fraction * peak
    return floor + (peak - floor) * 0.5 * (1.0 + math.cos(math.pi * progress))


def parameter_groups(model: TransformerV2LanguageModel, decay_embedding: bool = True
                     ) -> tuple[list[tuple[str, nn.Parameter]], list[tuple[str, nn.Parameter]]]:
    """(with decay, without decay) as (name, parameter) lists (D12).

    With decay: every block weight matrix (names ``blocks.*.w_*``) and, if ``decay_embedding``, the
    tied token embedding. Without: biases, norm parameters and the learned position table.
    """
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        is_matrix = name.startswith("blocks.") and name.split(".")[-1].startswith("w_")
        if is_matrix or (name == "token_embedding" and decay_embedding):
            decay.append((name, p))
        else:
            no_decay.append((name, p))
    return decay, no_decay


def make_optimizer(model: TransformerV2LanguageModel, recipe: Recipe) -> torch.optim.Optimizer:
    if recipe.optimizer == "sgd":
        return torch.optim.SGD(model.parameters(), lr=recipe.lr, momentum=0.0, weight_decay=0.0)
    decay, no_decay = parameter_groups(model, recipe.decay_embedding)
    groups = [{"params": [p for _, p in decay], "weight_decay": recipe.weight_decay},
              {"params": [p for _, p in no_decay], "weight_decay": 0.0}]
    return torch.optim.AdamW(groups, lr=recipe.lr, betas=ADAMW_BETAS, eps=ADAMW_EPS)


def loss_constant(names: tuple[str, ...] | list[str], batch_size: int) -> float:
    """C = B · M / N: M targets over N names, so that summed NLL / C weights every target equally."""
    n_names, n_targets = len(names), sum(len(n) + 1 for n in names)
    return batch_size * n_targets / n_names


def param_sha256(model: nn.Module) -> str:
    h = hashlib.sha256()
    for name, p in model.named_parameters():
        h.update(name.encode())
        h.update(p.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


# =================================================================== one run
def _canonical(obj: Any) -> Any:
    return json.loads(json.dumps(obj, sort_keys=True))


def run_config(model_config: TransformerV2Config, recipe: Recipe, seed: int, data: StudyData) -> dict[str, Any]:
    return _canonical({"model": asdict(model_config), "recipe": asdict(recipe), "seed": seed,
                       "data": data.fingerprint()})


def run_status(run_dir: Path) -> str | None:
    path = Path(run_dir) / "status.json"
    return read_json(path)["status"] if path.is_file() else None


def _read_history(run_dir: Path) -> list[dict[str, Any]]:
    path = run_dir / "history.jsonl"
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def train_run(data: StudyData, model_config: TransformerV2Config, recipe: Recipe, seed: int, run_dir: Path,
              *, stop_epoch: int | None = None) -> dict[str, Any]:
    """Train (or resume) one run up to ``stop_epoch`` (default: the full budget ``recipe.epochs``).

    The schedule always spans the full budget, so stopping at a rung and resuming later gives the
    same run as training straight through. Returns ``{"status": ...}``: ``paused`` at a rung,
    otherwise one of :data:`FINISHED` (also written to ``status.json``).
    """
    run_dir = Path(run_dir)
    stop = recipe.epochs if stop_epoch is None else stop_epoch
    if not 1 <= stop <= recipe.epochs:
        raise ValueError(f"stop_epoch must be in 1 … {recipe.epochs}, got {stop_epoch}")
    if run_status(run_dir) is not None:
        raise ValueError(f"{run_dir} already finished with status {run_status(run_dir)!r}")
    run_dir.mkdir(parents=True, exist_ok=True)

    config = run_config(model_config, recipe, seed, data)
    config_path = run_dir / "config.json"
    if config_path.is_file():
        if read_json(config_path) != config:
            raise ValueError(f"{run_dir} holds a different configuration")
    else:
        atomic_write_json(config_path, config)

    model = TransformerV2LanguageModel(data.vocab, model_config, generator=make_generator(derive_seed(seed, "init")))
    dropout_gen = make_generator(derive_seed(seed, "dropout"))
    model.set_dropout_generator(dropout_gen)
    optimizer = make_optimizer(model, recipe)
    X, Y, M = data.train.inputs, data.train.targets, data.train.mask
    sampler = EpochSampler(X.shape[0], recipe.batch_size, seed=derive_seed(seed, "data"))
    S = total_steps(recipe, X.shape[0])
    C = loss_constant(data.train_names, recipe.batch_size)
    ckpt_cfg = {"model": model.config_dict(), "run": config}
    vocab_dict = data.vocab.to_dict()
    last = run_dir / "checkpoint_last.pt"

    best_sel, best_epoch, step, epoch, cpu_total, wall_total = math.inf, -1, 0, 0, 0.0, 0.0
    if last.is_file():
        ck = load_checkpoint(last, expected_kind="resume")
        model.load_state_dict(ck["model_state"])
        optimizer.load_state_dict(ck["optimizer_state"])
        restore_rng_state(ck["rng_state"], {"dropout": dropout_gen})
        epoch, step = int(ck["epoch"]), int(ck["step"])
        extra = ck["extra"]
        best_sel = math.inf if extra["best_selection_nll"] is None else extra["best_selection_nll"]
        best_epoch, cpu_total, wall_total = extra["best_epoch"], extra["cpu_seconds"], extra["wall_seconds"]
        history = [r for r in _read_history(run_dir) if r["epoch"] <= epoch]
        (run_dir / "history.jsonl").write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in history))
    else:
        (run_dir / "history.jsonl").write_text("")

    def save_last() -> None:
        save_checkpoint(last, kind="resume", model=model, optimizer=optimizer, epoch=epoch, step=step,
                        rng_state=capture_rng_state({"dropout": dropout_gen}), config=ckpt_cfg, vocab=vocab_dict,
                        extra={"best_selection_nll": None if best_epoch < 0 else best_sel, "best_epoch": best_epoch,
                               "cpu_seconds": cpu_total, "wall_seconds": wall_total})

    def commit(row: dict[str, Any]) -> None:
        nonlocal best_sel, best_epoch
        if row["epoch"] >= 1 and row["selection_nll"] < best_sel:
            best_sel, best_epoch = row["selection_nll"], row["epoch"]
            save_checkpoint(run_dir / "model_best.pt", kind="best", model=model, epoch=row["epoch"], step=step,
                            best_metric=best_sel, best_metric_name=f"{data.selection_name}_nll", config=ckpt_cfg,
                            vocab=vocab_dict, extra={"param_sha256": row["param_sha256"]})
        row["best_epoch"] = best_epoch
        with open(run_dir / "history.jsonl", "a") as fh:
            fh.write(json.dumps(row, sort_keys=True) + "\n")
        save_last()

    def finish(status: str, detail: str | None = None) -> dict[str, Any]:
        out: dict[str, Any] = {"status": status, "detail": detail, "completed_epochs": epoch,
                               "best_epoch": best_epoch, "best_selection_nll": None if best_epoch < 0 else best_sel,
                               "selection": data.selection_name, "train_nll_at_best": None,
                               "num_parameters": model.num_parameters, "cpu_seconds": cpu_total,
                               "wall_seconds": wall_total, "torch": torch.__version__,
                               "threads": [torch.get_num_threads(), torch.get_num_interop_threads()]}
        if status == "completed" and best_epoch >= 0:          # clean training-set NLL of the kept model
            best = load_checkpoint(run_dir / "model_best.pt", expected_kind="best")
            model.load_state_dict(best["model_state"])
            out["train_nll_at_best"] = evaluate(model, data.train)["nll"]
        atomic_write_json(run_dir / "status.json", out)
        return out

    if epoch == 0:                                              # the untrained model, for reference
        sel = evaluate(model, data.selection)
        commit({"epoch": 0, "step": 0, "lr": None, "running_train_nll": None, "selection_nll": sel["nll"],
                "selection_by_position": sel["by_position"], "clipped_fraction": None,
                "mean_grad_norm": None, "param_sha256": param_sha256(model), "cpu_seconds": 0.0,
                "wall_seconds": 0.0})

    try:
        while epoch < stop:
            cpu0, wall0 = time.process_time(), time.perf_counter()
            model.train()
            running, n_steps, n_clipped, grad_sum, lr = 0.0, 0, 0, 0.0, None
            for idx in sampler.batches(epoch):
                lr = lr_at(step, S, recipe)
                for group in optimizer.param_groups:
                    group["lr"] = lr
                x, y, m = X[idx], Y[idx], M[idx]
                optimizer.zero_grad(set_to_none=True)
                nll_sum = F.cross_entropy(model(x)[m], y[m], reduction="sum")
                loss = nll_sum / C
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"non-finite loss at epoch {epoch + 1}, step {step}")
                loss.backward()
                grads = [p.grad for p in model.parameters() if p.grad is not None]
                # one global norm per step; it is non-finite iff some gradient entry is non-finite
                norm = float(torch.linalg.vector_norm(torch.stack([torch.linalg.vector_norm(g) for g in grads])))
                if not math.isfinite(norm):
                    raise FloatingPointError(f"non-finite gradient at epoch {epoch + 1}, step {step}")
                grad_sum += norm
                if recipe.clip_norm is not None and norm > recipe.clip_norm:
                    scale = recipe.clip_norm / norm
                    for g in grads:
                        g.mul_(scale)
                    n_clipped += 1
                optimizer.step()
                running += float(nll_sum.detach())
                step += 1
                n_steps += 1
            epoch += 1
            # parameters are checked once per epoch: a non-finite parameter makes the next step's loss
            # non-finite, so it cannot go unnoticed for more than one step either way
            if not all(torch.isfinite(p).all() for p in model.parameters()):
                raise FloatingPointError(f"non-finite parameter at the end of epoch {epoch}")
            train_nll = running / data.train.num_targets
            sel = evaluate(model, data.selection)
            if not math.isfinite(sel["nll"]):
                raise FloatingPointError(f"non-finite evaluation at epoch {epoch}")
            cpu, wall = time.process_time() - cpu0, time.perf_counter() - wall0
            cpu_total += cpu
            wall_total += wall
            commit({"epoch": epoch, "step": step, "lr": lr, "running_train_nll": train_nll,
                    "selection_nll": sel["nll"], "selection_by_position": sel["by_position"],
                    "clipped_fraction": n_clipped / n_steps, "mean_grad_norm": grad_sum / n_steps,
                    "param_sha256": param_sha256(model), "cpu_seconds": cpu, "wall_seconds": wall})
            if train_nll > LN27:
                return finish("failed_diverged", f"train NLL {train_nll:.4f} > ln 27 at epoch {epoch}")
    except FloatingPointError as exc:
        return finish("failed_mechanical", str(exc))
    if epoch < recipe.epochs:
        return {"status": "paused", "completed_epochs": epoch, "best_epoch": best_epoch,
                "best_selection_nll": None if best_epoch < 0 else best_sel}
    return finish("completed")
