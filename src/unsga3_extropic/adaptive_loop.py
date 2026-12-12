"""Two-stage simplex gap-infill weight sweep loop (no crossover or mutation)."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from unsga3_extropic.archive import Archive, normalize_objectives
from unsga3_extropic.backends.base import BackendResult, SamplingBackend
from unsga3_extropic.loop import AnnealConfig, LoopResult
from unsga3_extropic.weights import simplex_weights

_SEED_STRIDE = 1009


def select_simplex_infill_weights(
    front_objectives: np.ndarray,
    existing_weights: np.ndarray,
    n_infill: int,
    n_obj: int,
) -> np.ndarray:
    """Choose deterministic infill weights targeting gaps on the objective simplex.

    Pure geometry over ``simplex_weights`` and normalized non-dominated points:
    no crossover or polynomial mutation is ever performed.
    """
    if n_infill <= 0:
        return np.empty((0, n_obj), dtype=np.float64)

    existing = np.asarray(existing_weights, dtype=np.float64)
    if existing.ndim != 2 or existing.shape[1] != n_obj:
        raise ValueError(f"existing_weights must have shape (*, {n_obj})")

    # Build a dense deterministic candidate pool on the unit simplex.
    pool_size = max(int(len(existing) + n_infill) * 16 + 1, 129)
    pool = simplex_weights(pool_size, n_obj)

    front = np.asarray(front_objectives, dtype=np.float64)
    if len(front) == 0:
        covered = [existing]
    else:
        norm_f, _, _ = normalize_objectives(front)
        # Smaller normalized objective f_k aligns with higher preference weight w_k.
        # Map each non-dominated point to its approximate preference direction (1 - f_k) / Z.
        inv = np.maximum(1.0 - norm_f, 0.0) + 1e-6
        proj_w = inv / inv.sum(axis=1, keepdims=True)
        covered = [existing, proj_w]

    anchors = np.vstack(covered)
    chosen: list[np.ndarray] = []
    for _ in range(n_infill):
        # Greedy maximin spacing from already covered weight/front simplex points.
        diffs = pool[:, None, :] - anchors[None, :, :]
        dists = np.linalg.norm(diffs, axis=-1)
        min_dist = dists.min(axis=1)
        best_idx = int(np.argmax(min_dist))
        pick = pool[best_idx].copy()
        pick = np.maximum(pick, 0.0)
        pick /= float(pick.sum())
        chosen.append(pick)
        anchors = np.vstack([anchors, pick[None, :]])

    return np.asarray(chosen, dtype=np.float64)


@dataclass
class AdaptiveWeightSweepLoop:
    """Two-stage THRML-compatible sweep allocating a fraction of weights to infill.

    Uses the exact same ``SamplingBackend.sample_weight`` contract and per-weight
    schedule as ``WeightSweepLoop`` so total ``eval_budget`` stays identical for a
    given ``n_weights``.
    """

    backend: SamplingBackend
    n_weights: int = 5
    n_obj: int = 2
    anneal: AnnealConfig = field(default_factory=AnnealConfig)
    seed: int = 7
    stage1_fraction: float = 0.5

    def __post_init__(self) -> None:
        if self.n_weights < 1:
            raise ValueError("n_weights must be >= 1")
        if self.n_obj < 2:
            raise ValueError("n_obj must be >= 2")
        if not (0.0 < float(self.stage1_fraction) <= 1.0):
            raise ValueError("stage1_fraction must lie in (0, 1]")

    def run(self) -> LoopResult:
        n_total = int(self.n_weights)
        min_stage1 = min(n_total, max(2 if n_total >= 2 else 1, int(self.n_obj)))
        n1 = min(n_total, max(min_stage1, round(n_total * float(self.stage1_fraction))))
        n2 = n_total - n1

        w1 = simplex_weights(n1, self.n_obj)
        archive = Archive()
        per_weight: list[BackendResult] = []
        total_evals = 0

        for idx, w in enumerate(w1):
            res = self.backend.sample_weight(
                w,
                seed=self.seed + idx * _SEED_STRIDE,
                betas=self.anneal.betas,
                n_warmup=self.anneal.n_warmup,
                n_samples=self.anneal.n_samples,
                steps_per_sample=self.anneal.steps_per_sample,
            )
            archive.add(res.decisions, res.objectives, weight_id=idx)
            per_weight.append(res)
            total_evals += res.n_evals

        if n2 > 0:
            _, stage1_nd = archive.nondominated()
            w2 = select_simplex_infill_weights(
                front_objectives=stage1_nd,
                existing_weights=w1,
                n_infill=n2,
                n_obj=self.n_obj,
            )
            for j, w in enumerate(w2):
                weight_idx = n1 + j
                res = self.backend.sample_weight(
                    w,
                    seed=self.seed + weight_idx * _SEED_STRIDE,
                    betas=self.anneal.betas,
                    n_warmup=self.anneal.n_warmup,
                    n_samples=self.anneal.n_samples,
                    steps_per_sample=self.anneal.steps_per_sample,
                )
                archive.add(res.decisions, res.objectives, weight_id=weight_idx)
                per_weight.append(res)
                total_evals += res.n_evals
            all_weights = np.vstack([w1, w2]).astype(np.float64)
        else:
            all_weights = w1.astype(np.float64)

        return LoopResult(
            archive=archive,
            weights=all_weights,
            per_weight=per_weight,
            total_evals=total_evals,
        )
