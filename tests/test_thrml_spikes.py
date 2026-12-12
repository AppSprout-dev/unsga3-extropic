"""Tests for AdaptiveWeightSweepLoop and ParallelTemperingIsingBackend (PR C2)."""

from __future__ import annotations

import importlib.util

import numpy as np
import pytest

from unsga3_extropic.adaptive_loop import (
    AdaptiveWeightSweepLoop,
    select_simplex_infill_weights,
)
from unsga3_extropic.backends import ExactEwMetropolisBackend
from unsga3_extropic.loop import AnnealConfig, WeightSweepLoop
from unsga3_extropic.problems import GridIsingProblem
from unsga3_extropic.tempering import (
    ParallelTemperingIsingBackend,
    replica_swap_probability,
)

HAS_THRML = (
    importlib.util.find_spec("jax") is not None
    and importlib.util.find_spec("thrml") is not None
)


def _toy_obj(bits: np.ndarray) -> np.ndarray:
    b = np.asarray(bits, dtype=np.float64)
    ones = b.sum(axis=-1)
    return np.stack([ones, b.shape[-1] - ones], axis=-1)


def test_adaptive_infill_weights_valid_and_iso_budget_numpy():
    existing = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float64)
    front = np.array([[0.1, 0.9], [0.9, 0.1]], dtype=np.float64)
    infill = select_simplex_infill_weights(front, existing, n_infill=3, n_obj=2)
    assert infill.shape == (3, 2)
    assert np.all(infill >= 0.0)
    assert np.allclose(infill.sum(axis=1), 1.0)
    infill_again = select_simplex_infill_weights(front, existing, n_infill=3, n_obj=2)
    assert np.array_equal(infill, infill_again)

    backend = ExactEwMetropolisBackend(n_bits=5, objective_fn=_toy_obj)
    anneal = AnnealConfig(betas=(0.5, 2.0), n_warmup=2, n_samples=4, steps_per_sample=1)
    base = WeightSweepLoop(backend=backend, n_weights=7, n_obj=2, anneal=anneal, seed=7).run()
    adap = AdaptiveWeightSweepLoop(
        backend=backend,
        n_weights=7,
        n_obj=2,
        anneal=anneal,
        seed=7,
        stage1_fraction=0.5,
    ).run()
    assert adap.weights.shape == (7, 2)
    assert np.all(adap.weights >= 0.0)
    assert np.allclose(adap.weights.sum(axis=1), 1.0)
    assert adap.total_evals == base.total_evals
    assert len(adap.per_weight) == len(base.per_weight) == 7


def test_replica_swap_probability_exact_detailed_balance_cases():
    # Equal betas always accept swaps with probability 1.0.
    assert replica_swap_probability(1.0, 1.0, 10.0, 2.0) == 1.0
    assert replica_swap_probability(1.0, 1.0, 2.0, 10.0) == 1.0
    # Lower energy moving to colder replica (higher beta) always accepts.
    assert replica_swap_probability(0.5, 2.0, 1.0, 5.0) == 1.0
    # Higher energy moving to colder replica accepts with exact exp((b2 - b1)*(e2 - e1)).
    expected = float(np.exp((2.0 - 0.5) * (1.0 - 5.0)))
    assert replica_swap_probability(0.5, 2.0, 5.0, 1.0) == pytest.approx(expected, rel=1e-12)


@pytest.mark.thrml
@pytest.mark.skipif(not HAS_THRML, reason="requires jax and thrml")
def test_parallel_tempering_thrml_iso_budget_and_energy_identity():
    prob = GridIsingProblem(rows=3, cols=3, diagonals=True, frustration=0.5, seed=4)
    w = np.array([0.5, 0.5], dtype=np.float64)
    seq = prob.make_backend()
    pt = ParallelTemperingIsingBackend(
        n_spins=prob.n_spins,
        build_ising=prob.build_ising,
        objective_fn=prob.objectives_from_spins,
        coloring=prob.coloring(),
        swap_interval=1,
    )
    sched = dict(seed=11, betas=(0.2, 0.8, 2.5, 6.0), n_warmup=6, n_samples=8, steps_per_sample=2)
    res_seq = seq.sample_weight(w, **sched)
    res_pt = pt.sample_weight(w, **sched)

    assert res_pt.n_evals == res_seq.n_evals == 32
    assert res_pt.decisions.shape == res_seq.decisions.shape == (32, 9)
    assert res_pt.objectives.shape == (32, 2)
    assert np.allclose(res_pt.objectives, prob.evaluate(res_pt.decisions), atol=1e-6)
    assert np.allclose(res_pt.energies, res_pt.objectives @ w, atol=1e-6)
    assert pt.last_swap_proposals > 0
    assert 0.0 <= pt.last_swap_acceptance_rate <= 1.0
