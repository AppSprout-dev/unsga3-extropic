"""Parallel tempering (replica exchange across beta) over THRML block Gibbs."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from unsga3_extropic.backends.base import BackendResult
from unsga3_extropic.backends.thrml_ising import (
    IsingBuilder,
    ObjectiveFn,
    _validate_ising_params,
    _validate_schedule,
)


def replica_swap_probability(
    beta_a: float,
    beta_b: float,
    energy_a: float,
    energy_b: float,
) -> float:
    """Exact Metropolis-Hastings swap acceptance probability for Boltzmann replicas.

    For replica weights ``exp(-beta * E(s))``, swapping states ``s_a <-> s_b``
    has log acceptance ratio ``(beta_b - beta_a) * (E(s_b) - E(s_a))``.
    """
    delta = (float(beta_b) - float(beta_a)) * (float(energy_b) - float(energy_a))
    if delta >= 0.0:
        return 1.0
    if delta < -700.0:
        return 0.0
    return float(math.exp(delta))


def _unscaled_ising_energy(
    spins_pm1: np.ndarray,
    biases: np.ndarray,
    edges_ij: list[tuple[int, int]],
    couplings: np.ndarray,
) -> float:
    e = float(-(spins_pm1 @ biases))
    if edges_ij:
        u = np.array([a for a, _ in edges_ij], dtype=np.int64)
        v = np.array([b for _, b in edges_ij], dtype=np.int64)
        e -= float((spins_pm1[u] * spins_pm1[v]) @ couplings)
    return e


@dataclass
class ParallelTemperingIsingBackend:
    """THRML Ising replica-exchange sampler with exact iso-budget Gibbs work.

    Maintains ``R = len(betas)`` parallel THRML replicas (one per temperature),
    alternates THRML block-Gibbs bursts with Metropolis-Hastings swaps across
    adjacent temperatures, and returns ``len(betas) * n_samples`` states per
    weight (matching ``ThrmlIsingBackend.sample_weight`` evaluation and Gibbs
    step budgets identically).
    """

    n_spins: int
    build_ising: IsingBuilder
    objective_fn: ObjectiveFn
    spin_to_decision: Callable[[np.ndarray], np.ndarray] | None = None
    coloring: tuple[tuple[int, ...], ...] | None = None
    swap_interval: int = 1
    _compiled_cache: dict = field(default_factory=dict, init=False, repr=False)
    last_swap_proposals: int = field(default=0, init=False, repr=False)
    last_swap_accepts: int = field(default=0, init=False, repr=False)
    last_swap_acceptance_rate: float = field(default=0.0, init=False, repr=False)

    def sample_weight(
        self,
        w: np.ndarray,
        *,
        seed: int,
        betas: tuple[float, ...] = (0.2, 0.5, 1.0, 2.0, 4.0, 8.0),
        n_warmup: int = 40,
        n_samples: int = 48,
        steps_per_sample: int = 2,
    ) -> BackendResult:
        if int(self.swap_interval) < 1:
            raise ValueError("swap_interval must be >= 1")
        w = np.asarray(w, dtype=np.float64)
        _validate_schedule(betas, n_warmup, n_samples, steps_per_sample, seed)
        biases_np, edge_idx, j_np = self.build_ising(w)
        biases_np = np.asarray(biases_np, dtype=np.float32)
        j_np = np.asarray(j_np, dtype=np.float32)
        edges_ij, active_coloring = _validate_ising_params(
            self.n_spins,
            biases_np,
            edge_idx,
            j_np,
            coloring=self.coloring,
        )

        import equinox as eqx
        import jax
        import jax.numpy as jnp
        from thrml import (
            Block,
            BlockGibbsSpec,
            FactorSamplingProgram,
            SamplingSchedule,
            SpinNode,
            sample_states,
        )
        from thrml.models import (
            IsingEBM,
            IsingSamplingProgram,
            SpinEBMFactor,
            SpinGibbsConditional,
            hinton_init,
        )

        edges_key = tuple(edges_ij)
        cache_key = (
            edges_key,
            active_coloring,
            int(n_warmup),
            int(steps_per_sample),
        )
        biases = jnp.asarray(biases_np)
        couplings = jnp.asarray(j_np)
        use_spin_factor = len(edges_ij) == 0

        cached = self._compiled_cache.get(cache_key)
        if cached is None:
            nodes = [SpinNode() for _ in range(self.n_spins)]
            edges = [(nodes[i], nodes[j]) for i, j in edges_ij]
            free_blocks = [Block([nodes[idx] for idx in grp]) for grp in active_coloring]
            block_idx_arrs = tuple(np.asarray(grp, dtype=np.int64) for grp in active_coloring)
            observe = Block(nodes)
            warmup_sched = (
                SamplingSchedule(n_warmup=max(int(n_warmup) - 1, 0), n_samples=1, steps_per_sample=1)
                if n_warmup > 0
                else None
            )
            step_sched = SamplingSchedule(
                n_warmup=0,
                n_samples=1,
                steps_per_sample=int(steps_per_sample),
            )
            if use_spin_factor:
                spec = BlockGibbsSpec(free_blocks, [])
                samplers = [SpinGibbsConditional() for _ in free_blocks]
                prog0 = FactorSamplingProgram(
                    spec,
                    samplers,
                    [SpinEBMFactor([Block(nodes)], biases * jnp.asarray(betas[0], dtype=jnp.float32))],
                    [],
                )
            else:
                spec = None
                samplers = None
                ebm_tpl = IsingEBM(
                    nodes,
                    edges,
                    biases,
                    couplings,
                    jnp.asarray(betas[0], dtype=jnp.float32),
                )
                prog0 = IsingSamplingProgram(ebm_tpl, free_blocks, clamped_blocks=[])

            _, static_prog = eqx.partition(prog0, eqx.is_array)

            def _make_runner(sched):
                @jax.jit
                def run_sched(k_samp, dynamic_prog, state_in):
                    prog = eqx.combine(dynamic_prog, static_prog)
                    return sample_states(k_samp, prog, sched, state_in, [], [observe])

                return run_sched

            run_warmup = _make_runner(warmup_sched) if warmup_sched is not None else None
            run_step = _make_runner(step_sched)
            cached = (nodes, edges, free_blocks, block_idx_arrs, spec, samplers, run_warmup, run_step)
            self._compiled_cache[cache_key] = cached
        else:
            nodes, edges, free_blocks, block_idx_arrs, spec, samplers, run_warmup, run_step = cached

        # Precompute dynamic programs once per beta chain for this weight.
        dynamic_progs = []
        for beta in betas:
            beta_arr = jnp.asarray(beta, dtype=jnp.float32)
            if use_spin_factor:
                factors = [SpinEBMFactor([Block(nodes)], biases * beta_arr)]
                program = FactorSamplingProgram(spec, samplers, factors, [])
            else:
                ebm = IsingEBM(nodes, edges, biases, couplings, beta_arr)
                program = IsingSamplingProgram(ebm, free_blocks, clamped_blocks=[])
            dyn, _ = eqx.partition(program, eqx.is_array)
            dynamic_progs.append(dyn)

        key = jax.random.key(int(seed))
        rng = np.random.default_rng(int(seed))
        replica_states_bool: list[np.ndarray] = []

        # Initialize each temperature chain cleanly.
        for r_idx, beta in enumerate(betas):
            key, k_init = jax.random.split(key, 2)
            if use_spin_factor:
                init_state = []
                for blk_arr in block_idx_arrs:
                    key, k_blk = jax.random.split(key, 2)
                    init_state.append(jax.random.bernoulli(k_blk, 0.5, shape=(len(blk_arr),)))
            else:
                ebm0 = IsingEBM(
                    nodes,
                    edges,
                    biases,
                    couplings,
                    jnp.asarray(beta, dtype=jnp.float32),
                )
                init_state = hinton_init(k_init, ebm0, free_blocks, ())
            if run_warmup is not None:
                key, k_warm = jax.random.split(key, 2)
                warm_out = run_warmup(k_warm, dynamic_progs[r_idx], init_state)
                replica_states_bool.append(np.asarray(warm_out[0][-1], dtype=bool))
            else:
                arr = np.empty(self.n_spins, dtype=bool)
                for blk_arr, val in zip(block_idx_arrs, init_state):
                    arr[blk_arr] = np.asarray(val, dtype=bool)
                replica_states_bool.append(arr)

        betas_f = [float(b) for b in betas]
        biases_f64 = np.asarray(biases_np, dtype=np.float64)
        couplings_f64 = np.asarray(j_np, dtype=np.float64)
        r_count = len(betas_f)
        collected_per_replica: list[list[np.ndarray]] = [[] for _ in range(r_count)]
        proposals = 0
        accepts = 0

        for step_idx in range(int(n_samples)):
            for r_idx in range(r_count):
                cur_bool = replica_states_bool[r_idx]
                state_in = [jnp.asarray(cur_bool[blk_arr]) for blk_arr in block_idx_arrs]
                key, k_samp = jax.random.split(key, 2)
                samples = run_step(k_samp, dynamic_progs[r_idx], state_in)
                replica_states_bool[r_idx] = np.asarray(samples[0][-1], dtype=bool)

            if r_count >= 2 and ((step_idx + 1) % int(self.swap_interval) == 0):
                parity = step_idx % 2
                energies = [
                    _unscaled_ising_energy(
                        np.where(replica_states_bool[r], 1.0, -1.0),
                        biases_f64,
                        edges_ij,
                        couplings_f64,
                    )
                    for r in range(r_count)
                ]
                for r in range(parity, r_count - 1, 2):
                    proposals += 1
                    p_acc = replica_swap_probability(
                        betas_f[r],
                        betas_f[r + 1],
                        energies[r],
                        energies[r + 1],
                    )
                    if float(rng.random()) < p_acc:
                        accepts += 1
                        replica_states_bool[r], replica_states_bool[r + 1] = (
                            replica_states_bool[r + 1],
                            replica_states_bool[r],
                        )
                        energies[r], energies[r + 1] = energies[r + 1], energies[r]

            for r_idx in range(r_count):
                collected_per_replica[r_idx].append(replica_states_bool[r_idx].copy())

        self.last_swap_proposals = proposals
        self.last_swap_accepts = accepts
        self.last_swap_acceptance_rate = (accepts / proposals) if proposals > 0 else 0.0

        all_bool = np.concatenate(
            [np.stack(rep, axis=0) for rep in collected_per_replica],
            axis=0,
        )
        spins_pm1 = np.where(all_bool, 1.0, -1.0).astype(np.float64)
        if self.spin_to_decision is not None:
            decisions = self.spin_to_decision(spins_pm1)
        else:
            decisions = ((spins_pm1 + 1.0) / 2.0).astype(np.float64)

        objs = np.asarray(self.objective_fn(spins_pm1), dtype=np.float64)
        e_w = (objs * w.reshape(1, -1)).sum(axis=-1)
        return BackendResult(
            decisions=decisions,
            objectives=objs,
            energies=e_w,
            n_evals=len(decisions),
        )
