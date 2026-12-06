"""Tiny deterministic linear-regression training math (pure Python, CPU).

The model is intentionally small and dependency-free: the point of this
architecture is the *delivery protocol* (version binding, durable local
records, recovery and reconciliation), not ML scale.  Every arithmetic
step is deterministic and shared by workers, the coordinator reducer and
the auditor, so a committed parameter vector can be recomputed and
compared bit-for-bit from the fixed local contributions.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from .canon import digest


@dataclass(frozen=True)
class ModelSpec:
    """Linear model ``y = w . x + b`` with ``n_features`` inputs plus bias."""

    n_features: int = 4
    lr: float = 0.05
    kind: str = "linear_regression"

    @property
    def dim(self) -> int:
        return self.n_features + 1

    def schema_digest(self) -> str:
        return digest(
            {"kind": self.kind, "n_features": self.n_features, "lr": self.lr}
        )


def init_params(spec: ModelSpec, seed: int = 26111511) -> list[float]:
    """Deterministic small initial parameters (last coordinate is bias)."""
    return [
        round(0.02 * math.sin(seed * 0.001 + i * 1.7), 12)
        for i in range(spec.dim)
    ]


def augment(x: list[float]) -> list[float]:
    return list(x) + [1.0]


def predict(params: list[float], x: list[float]) -> float:
    xa = augment(x)
    return math.fsum(p * a for p, a in zip(params, xa))


def sample_loss(params: list[float], sample: dict) -> float:
    pred = predict(params, sample["x"])
    return (pred - float(sample["y"])) ** 2


def mse_loss(params: list[float], samples: list[dict]) -> float:
    if not samples:
        return 0.0
    return math.fsum(sample_loss(params, s) for s in samples) / len(samples)


def compute_shard_contribution(
    params: list[float], samples: list[dict]
) -> dict:
    """Compute the *sum* of squared-error gradients over a shard.

    For L = sum_i (pred_i - y_i)^2 the gradient w.r.t. params is
    ``2 * (pred_i - y_i) * [x_i, 1]``.  We return the unnormalized sum plus
    the sample count; the coordinator normalizes by the total participating
    sample count, which makes the weighted reduction exactly equal to the
    gradient of the pooled dataset.
    """
    dim = len(params)
    sum_grad = [0.0] * dim
    for s in samples:
        xa = augment(s["x"])
        err = predict(params, s["x"]) - float(s["y"])
        factor = 2.0 * err
        for d in range(dim):
            sum_grad[d] += factor * xa[d]
    return {"sum_grad": sum_grad, "n_samples": len(samples)}


def contribution_digest(contribution: dict) -> str:
    return digest(
        {
            "sum_grad": [float(v) for v in contribution["sum_grad"]],
            "n_samples": int(contribution["n_samples"]),
        }
    )


def reduce_contributions(
    parent_params: list[float],
    contributions: list[dict],
    *,
    lr: float,
) -> tuple[list[float], list[float], int]:
    """Ordered, deterministic sample-weighted mean reduction + SGD step.

    ``contributions`` must be ordered by slot index (the canonical
    composition order).  ``math.fsum`` gives a stable, correctly-rounded
    aggregation independent of summation interleaving; the subsequent
    parameter update uses the same left-to-right expression everywhere.

    Returns ``(new_params, mean_gradient, total_samples)``.
    """
    if not contributions:
        raise ValueError("cannot reduce an empty contribution set")
    total_n = sum(int(c["n_samples"]) for c in contributions)
    if total_n <= 0:
        raise ValueError("total participating samples must be positive")
    dim = len(parent_params)
    mean_grad = [
        math.fsum(float(c["sum_grad"][d]) for c in contributions) / total_n
        for d in range(dim)
    ]
    new_params = [p - lr * g for p, g in zip(parent_params, mean_grad)]
    return new_params, mean_grad, total_n


def reference_round(
    parent_params: list[float], samples: list[dict], spec: ModelSpec
) -> list[float]:
    """Independent single-process reference for a whole dataset round."""
    contrib = compute_shard_contribution(parent_params, samples)
    new_params, _, _ = reduce_contributions(
        parent_params, [contrib], lr=spec.lr
    )
    return new_params
