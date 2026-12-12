"""Tests for k-color ThrmlIsingBackend and sparse degree-<=16 GridIsing / GridPotts."""

from __future__ import annotations

import importlib.util

import numpy as np
import pytest

from unsga3_extropic.archive import hypervolume_2d
from unsga3_extropic.backends.thrml_ising import ThrmlIsingBackend
from unsga3_extropic.fidelity import coverage, generational_distance
from unsga3_extropic.loop import AnnealConfig, WeightSweepLoop
from unsga3_extropic.problems import GridIsingProblem, GridPottsProblem
from unsga3_extropic.problems.grid_ising import Z1_MAX_DEGREE

HAS_THRML = (
    importlib.util.find_spec("jax") is not None
    and importlib.util.find_spec("thrml") is not None
)


def _noop_build(_w: np.ndarray):
    return np.zeros(4, dtype=np.float32), [(0, 2)], np.ones(1, dtype=np.float32)


def _noop_obj(spins: np.ndarray) -> np.ndarray:
    return np.zeros((len(spins), 2), dtype=np.float64)


def test_coloring_validation_pre_jax():
    w = np.array([0.5, 0.5], dtype=np.float64)
    # Default even/odd rejects same-parity edge (0, 2).
    bad_default = ThrmlIsingBackend(
        n_spins=4,
        build_ising=_noop_build,
        objective_fn=_noop_obj,
    )
    with pytest.raises(ValueError, match="checkerboard block"):
        bad_default.sample_weight(w, seed=0, betas=(1.0,), n_warmup=1, n_samples=1, steps_per_sample=1)

    # Explicit coloring missing a spin rejects before JAX.
    missing = ThrmlIsingBackend(
        n_spins=4,
        build_ising=_noop_build,
        objective_fn=_noop_obj,
        coloring=((0, 1), (2,)),
    )
    with pytest.raises(ValueError, match="missing"):
        missing.sample_weight(w, seed=0, betas=(1.0,), n_warmup=1, n_samples=1, steps_per_sample=1)

    # Explicit coloring with duplicate spin rejects before JAX.
    dup = ThrmlIsingBackend(
        n_spins=4,
        build_ising=_noop_build,
        objective_fn=_noop_obj,
        coloring=((0, 1), (1, 2, 3)),
    )
    with pytest.raises(ValueError, match="duplicate"):
        dup.sample_weight(w, seed=0, betas=(1.0,), n_warmup=1, n_samples=1, steps_per_sample=1)

    # Explicit coloring putting edge endpoints in same block rejects.
    mono = ThrmlIsingBackend(
        n_spins=4,
        build_ising=_noop_build,
        objective_fn=_noop_obj,
        coloring=((0, 2), (1, 3)),
    )
    with pytest.raises(ValueError, match="color block"):
        mono.sample_weight(w, seed=0, betas=(1.0,), n_warmup=1, n_samples=1, steps_per_sample=1)


def test_grid_degree_and_coloring_invariants():
    nn = GridIsingProblem(rows=4, cols=4, diagonals=False, seed=0)
    assert nn.max_degree == 4 <= Z1_MAX_DEGREE
    assert len(nn.coloring()) == 2
    color_of = {u: c for c, grp in enumerate(nn.coloring()) for u in grp}
    assert all(color_of[u] != color_of[v] for u, v in nn.edges)

    diag = GridIsingProblem(rows=4, cols=4, diagonals=True, seed=1)
    assert diag.max_degree == 8 <= Z1_MAX_DEGREE
    assert len(diag.coloring()) == 4
    color_of_diag = {u: c for c, grp in enumerate(diag.coloring()) for u in grp}
    assert all(color_of_diag[u] != color_of_diag[v] for u, v in diag.edges)

    odd_torus = GridIsingProblem(rows=3, cols=3, diagonals=True, periodic=True, seed=2)
    assert odd_torus.max_degree == 8 <= Z1_MAX_DEGREE
    color_of_torus = {u: c for c, grp in enumerate(odd_torus.coloring()) for u in grp}
    assert all(color_of_torus[u] != color_of_torus[v] for u, v in odd_torus.edges)

    potts = GridPottsProblem(rows=3, cols=3, n_categories=3, seed=3)
    assert potts.max_degree == 4 <= Z1_MAX_DEGREE
    assert len(potts.coloring()) == 2
    color_of_p = {u: c for c, grp in enumerate(potts.coloring()) for u in grp}
    assert all(color_of_p[u] != color_of_p[v] for u, v in potts.edges)


@pytest.mark.thrml
@pytest.mark.skipif(not HAS_THRML, reason="requires jax and thrml")
@pytest.mark.parametrize("diagonals", [False, True])
def test_grid_ising_thrml_energy_identity_and_front(diagonals: bool):
    import jax.numpy as jnp
    from thrml import Block, SpinNode
    from thrml.models import IsingEBM

    prob = GridIsingProblem(rows=4, cols=4, diagonals=diagonals, frustration=0.35, seed=5)
    w = np.array([0.4, 0.6], dtype=np.float64)
    biases, edge_idx, j_weights = prob.build_ising(w)

    nodes = [SpinNode() for _ in range(prob.n_spins)]
    edges = [(nodes[u], nodes[v]) for u, v in edge_idx]
    ebm = IsingEBM(
        nodes,
        edges,
        jnp.asarray(biases, dtype=jnp.float32),
        jnp.asarray(j_weights, dtype=jnp.float32),
        jnp.array(1.0, dtype=jnp.float32),
    )

    backend = prob.make_backend()
    res = backend.sample_weight(
        w,
        seed=11,
        betas=(0.5, 2.0, 5.0),
        n_warmup=8,
        n_samples=10,
        steps_per_sample=2,
    )
    assert res.n_evals == 30
    assert res.objectives.shape == (30, 2)
    for row_idx in (0, 15, 29):
        dec = res.decisions[row_idx]
        state_bool = [jnp.asarray(dec.astype(bool), dtype=jnp.bool_)]
        ebm_e = float(ebm.energy(state_bool, [Block(nodes)]))
        assert ebm_e == pytest.approx(float(res.energies[row_idx]), abs=1e-4)
        assert float(w @ res.objectives[row_idx]) == pytest.approx(float(res.energies[row_idx]), abs=1e-6)

    # Full short weight sweep compared against exact enumerated front.
    _, exact_f = prob.enumerate_front()
    sweep = WeightSweepLoop(
        backend=backend,
        n_weights=7,
        n_obj=2,
        anneal=AnnealConfig(betas=(0.5, 1.5, 4.0), n_warmup=10, n_samples=16, steps_per_sample=2),
        seed=7,
    ).run()
    got_f = sweep.archive.nondominated()[1]
    assert len(got_f) >= 1
    assert generational_distance(got_f, exact_f) >= 0.0
    assert np.isfinite(generational_distance(got_f, exact_f))
    ref = np.max(exact_f, axis=0) + 1.0
    assert hypervolume_2d(got_f, ref) > 0.0


@pytest.mark.thrml
@pytest.mark.skipif(not HAS_THRML, reason="requires jax and thrml")
def test_grid_potts_thrml_energy_and_front():
    import jax.numpy as jnp
    from thrml import Block, CategoricalNode
    from thrml.models import CategoricalEBMFactor, FactorizedEBM

    prob = GridPottsProblem(rows=2, cols=3, n_categories=3, frustration=0.3, seed=9)
    w = np.array([0.35, 0.65], dtype=np.float64)
    unary, edge_idx, pairwise = prob.build_potts(w)

    nodes = [CategoricalNode() for _ in range(prob.n_sites)]
    f_u = CategoricalEBMFactor([Block(nodes)], jnp.asarray(unary, dtype=jnp.float32))
    f_pw = CategoricalEBMFactor(
        [
            Block([nodes[u] for u, _ in edge_idx]),
            Block([nodes[v] for _, v in edge_idx]),
        ],
        jnp.asarray(pairwise, dtype=jnp.float32),
    )
    ebm = FactorizedEBM([f_u, f_pw])

    res = prob.make_backend().sample_weight(
        w,
        seed=13,
        betas=(0.5, 2.0, 5.0),
        n_warmup=8,
        n_samples=10,
        steps_per_sample=2,
    )
    assert res.n_evals == 30
    for row_idx in (0, 14, 29):
        state_cat = [jnp.asarray(res.decisions[row_idx], dtype=jnp.uint8)]
        ebm_e = float(ebm.energy(state_cat, [Block(nodes)]))
        assert ebm_e == pytest.approx(float(res.energies[row_idx]), abs=1e-4)
        assert float(w @ res.objectives[row_idx]) == pytest.approx(float(res.energies[row_idx]), abs=1e-6)

    _, exact_f = prob.enumerate_front()
    sweep = WeightSweepLoop(
        backend=prob.make_backend(),
        n_weights=5,
        n_obj=2,
        anneal=AnnealConfig(betas=(0.5, 2.0, 5.0), n_warmup=10, n_samples=16, steps_per_sample=2),
        seed=17,
    ).run()
    got_f = sweep.archive.nondominated()[1]
    assert coverage(got_f, exact_f) > 0.0
