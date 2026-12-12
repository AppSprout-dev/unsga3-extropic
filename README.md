# unsga3-extropic

Weight-sweep multiobjective search on **THRML** Ising and Potts models, plus a NumPy exact-\(E_w\) Metropolis fallback. The Potts chain can also be sampled as a domain-wall Ising model inside THRML. That image is not a hardware run. An optional extra also runs one Torx circuit. That circuit is not the search step.

The outer loop samples one reference direction at a time, pools the candidates, and ranks them. Survival keeps the closer occupant of each direction: ideal–nadir normalization, then perpendicular distance. Candidates still come only from that sampling step. Recombination and mutation are not part of `WeightSweepLoop`. A separate NumPy module, `unsga3_extropic.classical`, runs a generational U-NSGA-III (SBX and polynomial mutation) so continuous ZDT1, ZDT2, and DTLZ2 can be scored against published Bend/C# IGD. That column is not THRML and not Extropic sampling. The phased plan, drift guards, and definition of done are in [ROADMAP.md](ROADMAP.md). Spike writeups use the denominator and the dominated archive in [docs/spikes/](docs/spikes/).

## Extropic alignment

[THRML](https://docs.thrml.ai) is Extropic's JAX library for block Gibbs sampling of energy-based models — the same factor-graph structure their hardware is built to accelerate. This repository uses that library for Ising problems, for a categorical Potts chain, and for a domain-wall Ising image of that chain. It also runs an optional Torx circuit when the `torx` extra is installed. That circuit is not the search step and is not a hardware runner. This repository does not ship Thermalizers (2026-12-12 check: no public package or API).

| Piece | Role |
|-------|------|
| `ThrmlIsingBackend` | **THRML-native.** Block Gibbs on `IsingEBM` with the current public API: `SpinNode`, `Block`, `IsingEBM`, `IsingSamplingProgram`, `SamplingSchedule`, `sample_states`, `hinton_init`, and `jax.random.key`. Checked against THRML 0.1.4 and the [docs quickstart](https://docs.thrml.ai). Even/odd blocks match that two-color chain. Bool states follow THRML (`True → +1`, `False → -1`). Energy is \(\mathcal{E}(s)=-\beta(b\cdot s+\sum J_{ij}s_i s_j)\). `SamplingSchedule` has no beta; annealing rebuilds `IsingEBM` per temperature and carries the free-block state. |
| `CodonIsingProblem` | **THRML-native energies** on a nearest-neighbor spin chain: a unary field and a pairwise term. Scalarization stays inside `IsingEBM`. This is a small in-repo problem, not the codon-optimization walkthrough. |
| `ThrmlPottsBackend` | **THRML-native.** Block Gibbs on `CategoricalNode` with `CategoricalEBMFactor`, `CategoricalGibbsConditional`, `FactorSamplingProgram`, `FactorizedEBM`, `BlockGibbsSpec`, `SamplingSchedule`, and `sample_states` ([example 00](https://docs.thrml.ai/en/latest/00_probabilistic_computing.html), [discrete EBM](https://docs.thrml.ai/en/latest/api-discrete-ebm.html), [EBM](https://docs.thrml.ai/en/latest/api-ebm.html)). Checked against THRML 0.1.4. `CategoricalNode()` takes no \(K\); \(K\) is `CategoricalGibbsConditional(n_categories)`. States are integers in \([0, K)\). Factor energy is \(-\sum W[\mathrm{state}]\). `SamplingSchedule` has no beta; annealing rescales factor weights (example 03) and carries the free-block state. Free blocks are an explicit coloring (default even/odd). An edge inside one block is rejected before sampling. |
| `PottsChainProblem` | **THRML-native energies** on a short categorical chain: one unary cost and one nearest-neighbor Potts cost. Those two costs are the archived objectives, and \(w\cdot f\) is the `FactorizedEBM` energy. Not the codon walkthrough. |
| `ThrmlDomainWallBackend` | **THRML simulation of the p-bit image** of `PottsChainProblem`. Domain-wall (thermometer) encoding from [example 03](https://docs.thrml.ai/en/latest/03_codon_optimization.html): \(K\) categories become \(K-1\) spins, Potts weights become Ising biases and couplings by the documented first and second differences, and a ferromagnetic penalty \(P\) prices broken thermometers. A \(K=2\) chain is 2-colored and is sampled with `ThrmlIsingBackend`. A \(K\ge 3\) chain is not; it uses `SpinEBMFactor`, `SpinGibbsConditional`, and `FactorSamplingProgram` with the example's `(site parity, spin-index parity)` blocks. Decoded categorical states are the archived objectives. Patterns that are not thermometers are counted and left out of that archive. This is not a Z1 run and not a copy of [codon_opt](https://github.com/extropic-ai/codon_opt). |
| `ExactEwMetropolisBackend` | **NumPy fallback.** Bit-flip Metropolis on exact \(E_w=w\cdot f(x)\) when \(f\) is not an Ising or Potts factor energy. No THRML program and no Extropic device. |
| `ExactEwContinuousBackend` | **NumPy, not THRML.** One-coordinate truncated-normal Metropolis on a box (`step_scale=0.1`), same exact \(E_w\). Used for continuous ZDT1, ZDT2, and DTLZ2, which are not Ising energies. No surrogate is fit into `IsingEBM`. Not U-NSGA-III. |
| `unsga3_extropic.classical` | **NumPy classical U-NSGA-III fidelity column.** Generational population, Das–Dennis directions, SBX, polynomial mutation, closer-in-niche tournament. Same ZDT1/ZDT2/DTLZ2 yardstick as the ExactEw table. Not THRML, not Ising, not Potts, and not called by `WeightSweepLoop`. |
| `TorxPswapCircuit` | **Torx, optional, default off.** Two-pbit `PSWAP` on `DiscretePCircuit`, sampled with `BranchingSimulator`, as in the [Torx quickstart](https://docs.torx.ai/en/latest/) (`extro-torx` 0.0.3, Python ≥ 3.10; 0.0.2 required ≥ 3.11). `theta` is the logit of the swap probability. Not a `SamplingBackend`, not a THRML program, and not a hardware runner. |
| `TorxDfgChainSampler` | **Torx `DFG`, optional, default off.** Two-node binary directed factor graph `x0 -> x1` using `extro-torx` 0.0.3 `torx.DFG`, `AbstractMatrixFactor`, `DeterministicFactor`, and `JaxPRNGSampler`, checked against its exact analytical joint distribution. Lazy-imported; not a `SamplingBackend`, not THRML, not Thermalizers, and not a hardware runner. |
| Not in this repo | Thermalizers and device execution. The domain-wall path above is a THRML simulation of the in-repo Potts chain. |

Source for the library: [extropic-ai/thrml](https://github.com/extropic-ai/thrml). Pinned floor: THRML 0.1.4.

## Algorithm mapping

| U-NSGA-III intent | This package |
|-------------------|--------------|
| Vector fitness \(f_1,\ldots,f_M\) | Problem objectives |
| Preference / niches | The sweep's weight vectors (`weights.simplex_weights` or a custom `w`). Those same vectors are the reference directions |
| Variation / search | Weight-sweep: annealed sampling under \(E_w=\sum_i w_i f_i\) via `sample_weight` only. No crossover or mutation in `WeightSweepLoop`. The separate classical column uses SBX and polynomial mutation |
| Ranking | Non-dominated archive (`Archive.nondominated`) |
| Niche survival | `Archive.niche_survival` / `LoopResult.niche_front`: pooled non-dominated rows are ideal–nadir normalized and associated to the sweep directions by perpendicular distance. Each direction keeps its closer occupant. A lone occupant of an empty direction is kept over a duplicate in a crowded direction. Dominated rows stay out. Both sets are returned |

`WeightSweepLoop` runs each weight and samples. `nondominated_front` is the non-dominated archive. `niche_front` is the closer-in-niche survivor set on that archive. The directions used for association are the weights the loop just sampled; a caller-supplied matrix is not replaced by a new simplex draw.

## Layout

```
pyproject.toml
README.md
ROADMAP.md
src/unsga3_extropic/
  archive.py            # ND archive, ideal–nadir niching, 2-D hypervolume helper
  ebr.py                # opt-in lowest-energy selection and energy-plateau stop (EBR spike)
  kernels/
    nondominated.py     # optional ND backends (default loop unchanged; jit/cuda opt-in)
  fidelity.py           # generational distance, coverage, front loader
  results.py            # JSONL benchmark run records
  schedules.py          # smoke, default, and deep anneal budgets
  weights.py            # simplex / Das–Dennis directions
  loop.py               # WeightSweepLoop
  adaptive_loop.py      # opt-in two-stage infill spike (dominated on HV; default off)
  tempering.py          # opt-in THRML Ising replica exchange (dominated on HV; default off)
  backends/
    thrml_ising.py      # THRML IsingEBM k-color block Gibbs + anneal
    thrml_potts.py      # THRML CategoricalEBMFactor block Gibbs + weight rescale
    thrml_domain_wall.py # Potts chain as domain-wall Ising (THRML simulation)
    ew_metropolis.py    # exact E_w Metropolis (NumPy bit-flip and continuous box)
  domain_wall.py        # thermometer compile / decode (no JAX)
  torx_circuit.py       # optional Torx PSWAP circuit (not the search loop)
  torx_dfg.py           # optional extro-torx 0.0.3 DFG chain sampler (not the search loop)
  problems/
    codon_ising.py      # two-term Ising chain
    potts_chain.py      # two-term Potts chain
    grid_ising.py       # sparse degree-<=16 2-D lattice Ising (2/4-color)
    grid_potts.py       # sparse degree-<=16 2-D lattice Potts (2-color)
    continuous.py       # ZDT1, ZDT2, DTLZ2 objectives (NumPy, not THRML)
  classical/            # classical continuous U-NSGA-III (NumPy fidelity column)
    sbx.py              # simulated binary crossover
    pm.py               # polynomial mutation
    unsga3.py           # generational survival and mating
    igd.py              # yardstick IGD and analytic reference fronts
benchmarks/             # run-record schema, smoke append CLI, deep runner, oracle & spike columns
demos/run_codon_thrml.py
demos/run_potts_thrml.py
demos/run_domain_wall.py
demos/run_grid_thrml.py
demos/run_torx_pswap.py # optional; needs the torx extra
demos/run_torx_dfg.py   # optional; needs the torx extra (>= 0.0.3)
docs/fidelity_hooks.md
docs/nd_kernel.md       # optional nondominated kernel (profile + before/after)
docs/ebr_note.md        # Energy-Based Reasoners note: what transfers, claim status, spike verdict
docs/spikes/            # denominator, shipped, and dominated archive
tests/
.github/workflows/ci.yml
```

| Piece | Status |
|-------|--------|
| `WeightSweepLoop`, archive, weights | implemented |
| Optional ND ranking kernel (`jit` / `cuda`) | opt-in via `nondominated_mask(..., backend=...)` or `UNSGA3_ND_BACKEND`. Default `loop` path unchanged. See [docs/nd_kernel.md](docs/nd_kernel.md) |
| EBR spike: lowest-energy selection, energy-plateau stop | opt-in (`unsga3_extropic.ebr`, `ExactEwMetropolisBackend(plateau=...)`). Default path unchanged. See [docs/ebr_note.md](docs/ebr_note.md) |
| THRML-native spikes: `AdaptiveWeightSweepLoop`, `ParallelTemperingIsingBackend` | opt-in (`unsga3_extropic.adaptive_loop`, `unsga3_extropic.tempering`); both archived as `dominated:hv` on equal-`eval_budget` 5-seed A/B ([benchmarks/THRML_SPIKES_RESULTS.md](benchmarks/THRML_SPIKES_RESULTS.md)). Default `WeightSweepLoop` and sequential `ThrmlIsingBackend` unchanged |
| `ThrmlIsingBackend` | implemented (THRML 0.1.4 API, default checkerboard or explicit `k`-color blocks) |
| `ThrmlPottsBackend` + `PottsChainProblem` | implemented (THRML 0.1.4 categorical API) |
| `GridIsingProblem` + `GridPottsProblem` | implemented (sparse 2-D lattice `max_degree <= 16`, 2-color & 4-color diagonal grids + `demos/run_grid_thrml.py`) |
| Domain-wall Ising image of that Potts chain | THRML simulation (`ThrmlDomainWallBackend`, issue #10). Not Z1, not `codon_opt` |
| `ExactEwMetropolisBackend` | implemented (NumPy bit-flip, not THRML) |
| `ExactEwContinuousBackend` + ZDT1/ZDT2/DTLZ2 | implemented (NumPy box Metropolis, not THRML, not U-NSGA-III). Yardstick table: `benchmarks/ORACLE_RESULTS.md` |
| Classical continuous U-NSGA-III | implemented in `unsga3_extropic.classical` (NumPy SBX + polynomial mutation). Apples-to-apples IGD column: `benchmarks/ORACLE_UNSGA3_RESULTS.md`. Not inside `WeightSweepLoop` |
| `CodonIsingProblem` + demo | implemented, THRML Ising smoke |
| Front harness (HV, GD, coverage, `.npy`/`.npz`) | implemented |
| Benchmark JSONL records | implemented (`benchmarks/`). `profile=smoke` and `profile=default` are the demos. `profile=deep` is `benchmarks/run_deep.py` |
| Torx `PSWAP` circuit & `DFG` sampler | optional extra `torx` (`extro-torx>=0.0.3`, Python ≥ 3.10; 0.0.2 required ≥ 3.11), default off. Not the search loop |
| Thermalizers / hardware | not implemented (2026-12-12 check: no public package or API) |
| Reference-direction niching | implemented on the weight-sweep archive (ideal–nadir normalization, perpendicular association, closer occupant). `WeightSweepLoop` has no crossover or mutation. The classical column niching lives in `unsga3_extropic.classical` |
| CI | GitHub Actions: core tests install `.[dev,cpu,kernels]` so the optional jit ranking tests run; `default-path` installs `.[dev,cpu]` only and checks that the default ranking path imports neither numba nor `kernels`; `py310-numpy` runs the JAX-free NumPy suite on Python 3.10; a separate job runs the Torx smoke. GPU kernel tests skip without a device. Deep benchmarks are `workflow_dispatch` only (`.github/workflows/deep.yml`) |

## Install and test

Python 3.10+ for the core package. THRML does not pin JAX; install a build for your platform. `extro-torx` 0.0.3+ also supports Python 3.10+ (0.0.2 required 3.11+). CPU:

```bash
pip install -e ".[dev,cpu]"
pytest -q -m 'not torx'
python demos/run_codon_thrml.py --smoke
python demos/run_potts_thrml.py --smoke
python demos/run_domain_wall.py --smoke
python demos/run_grid_thrml.py --smoke
```

`pytest` skips tests marked `thrml` when JAX or THRML is missing (`pytest -m 'not thrml and not torx'` runs only the NumPy tests). Tests marked `torx` skip when `extro-torx` is missing. CI's core job does not install that extra.

Optional Torx circuit & DFG:

```bash
pip install -e ".[dev,cpu,torx]"
pytest -q -m torx
python demos/run_torx_pswap.py
python demos/run_torx_dfg.py
```

Optional compiled ranking kernel (Numba; CUDA is used only when a GPU is present):

```bash
pip install -e ".[dev,kernels]"
export UNSGA3_ND_BACKEND=jit   # or pass backend='jit' to nondominated_mask
python benchmarks/run_nd_kernel.py
```

The default `loop` path does not need this extra. See [docs/nd_kernel.md](docs/nd_kernel.md).

Default demos (no `--smoke`):

```bash
python demos/run_codon_thrml.py
python demos/run_potts_thrml.py
python demos/run_domain_wall.py
python demos/run_grid_thrml.py
```

A measured Potts smoke can also be appended to the benchmark log:

```bash
python benchmarks/append_run.py --smoke --out benchmarks/records/runs.jsonl
```

The demos without `--smoke` are `profile=default` (a medium budget; Potts and domain wall use an 8-site chain). They are not the deep profile.

Deep benchmarks use the smoke problem instances (codon 12 spins; Potts 6 sites, 3 categories) with a much larger search budget: 11 simplex weights, six betas `(0.25, 0.5, 1, 2, 4, 8)`, 24 warmup steps, 24 samples, 2 steps between samples, and three seeds `(7, 11, 19)`. That is 1,584 recorded objective rows per seed on the THRML backends and on a NumPy exact-`E_w` Metropolis comparator of the codon chain. Domain-wall rows can be fewer when thermometers are invalid. A separate Torx block draws the documented PSWAP circuit at 100,000 samples for three seeds. That rate is not a search front.

```bash
python benchmarks/run_deep.py
```

Default CI does not run it. Dispatch [`.github/workflows/deep.yml`](.github/workflows/deep.yml) when you want a GitHub-hosted re-run. Records append to `benchmarks/records/runs.jsonl` with `profile=deep` in `notes`. `benchmarks/DEEP_RESULTS.md` is the table for the latest full invocation. These runs are THRML simulations (and one NumPy comparator). They are not Z1 measurements and they do not call Thermalizers.

See [benchmarks/README.md](benchmarks/README.md) for the record schema.

## Backends

### THRML Ising

`ThrmlIsingBackend` asks the problem for `build_ising(w) -> (biases, edges, J)` so \(E_w\) stays on the Ising substrate. When `coloring` is omitted (`None`), free blocks default to the documented even/odd checkerboard `Block(nodes[::2])` and `Block(nodes[1::2])`, and same-parity edges are rejected before importing JAX. Passing an explicit `coloring` (partitioning `0..n_spins-1` into independent vertex blocks) enables general \(k\)-color block Gibbs sampling (such as `GridIsingProblem` 2-color checkerboards and 4-color diagonal grids with `max_degree <= 16`). Monochromatic edges inside any block raise `ValueError` before JAX is imported.

### THRML Potts

`ThrmlPottsBackend` asks the problem for `build_potts(w) -> (unary W, edges, pairwise W)`. Those tensors are THRML weights: `FactorizedEBM` energy is \(-\sum W[\mathrm{state}]\), so a cost table is stored with a minus sign (see `PottsChainProblem.build_potts` and `GridPottsProblem.build_potts`). Annealing multiplies both tensors by beta and rebuilds `FactorSamplingProgram`. The schedule object itself has no temperature field.

Pass an explicit `coloring` (a partition of the sites into independent sets), or leave it as the even/odd chain coloring. An edge with both ends in one block raises `ValueError` before JAX is imported.

### Domain-wall image of the Potts chain

`PottsChainProblem.make_domain_wall_backend` compiles that same Potts energy into Ising spins (example 03). Feasible samples are thermometers. Their decoded categories carry the Potts objectives, so the archive is still \((f_\mathrm{unary}, f_\mathrm{pairwise})\). A row that is not a thermometer increments `n_invalid` and is not inserted. `ThrmlIsingBackend` still rejects a same-parity edge; the \(K\ge 3\) image does not use that backend, because the spin graph is not 2-colored. Nothing in this path submits a program to hardware.

### Exact \(E_w\) Metropolis

`ExactEwMetropolisBackend` evaluates \(E_w=w\cdot f(x)\) directly in NumPy on bitstrings. `ExactEwContinuousBackend` does the same on a box: each proposal adds `Normal(0, 0.1)` to one coordinate and keeps the draw only if it stays inside, with the truncated-normal Hastings correction. Wire any `objective_fn`. Continuous ZDT1 (`n=30`), ZDT2 (`n=30`), and DTLZ2 (`M=3`, `k=10`) use the continuous backend because those objectives are not Ising or Potts factor energies. The run is labeled NumPy ExactEw. It is not THRML-native.

`benchmarks/run_oracle_continuous.py` spends a `pop * gens` objective-call budget from the Bend ORACLE-MULTISEED protocol (ZDT1 52/100, ZDT2 52/250, DTLZ2 92/150, seeds 1–15, partitions 12) and writes the non-dominated archive as CSV. IGD is the `igd=` line from an external `unsga3-bend/ab/igd_vs_pymoo.py` (analytic PF, 500 points; DTLZ2 Das–Dennis, 91 points), which requires `pip install pymoo` (not a package dependency) and `UNSGA3_BEND_ROOT` pointing to an `unsga3-bend` checkout. Pass `--out-dir DIR` to keep ad-hoc runs out of tracked `benchmarks/records/`. `fidelity.py` does not call that script. See `docs/fidelity_hooks.md`.

### Classical continuous U-NSGA-III

`unsga3_extropic.classical` is a generational U-NSGA-III on the same continuous boxes: population size N, Das–Dennis directions at partitions 12 (ZDT H=13 with pop 52, DTLZ2 H=91 with pop 92), non-dominated ranking, perpendicular association, and the PymooCompatible tournament (a shared niche keeps the better rank, then the closer point). Variation is SBX (η=30, p_c=1) and polynomial mutation (η=20, p_m=1/n). Objective calls are `pop * gens` (ZDT1 5200, ZDT2 13000, DTLZ2 13800), seeds 1–15.

This path is NumPy. It does not sample an Ising or Potts energy, it does not call THRML, and `WeightSweepLoop` does not import it. The ExactEw column in `benchmarks/ORACLE_RESULTS.md` stays the weight-sweep measurement. The classical medians are in `benchmarks/ORACLE_UNSGA3_RESULTS.md`. IGD there is `fidelity.inverted_generational_distance`: the mean Euclidean distance from each reference-front point to the nearest obtained point, on the analytic 500-point ZDT curves and the 91-point L2 Das–Dennis DTLZ2 sphere.

```bash
python benchmarks/run_classical_unsga3.py
```

### Torx PSWAP & DFG (optional)

`TorxPswapCircuit` in `unsga3_extropic.torx_circuit` builds the [Torx docs](https://docs.torx.ai/en/latest/) quickstart: `DiscretePCircuit([PSWAP([0, 1])])`, a logit parameter `log(p / (1 - p))` with `p = 0.3`, and `BranchingSimulator`. Sampling starts at `|10)`. The smoke checks the empirical stay and swap rates against `1 - p` and `p` at 20,000 samples.

`TorxDfgChainSampler` in `unsga3_extropic.torx_dfg` builds a documented two-node binary directed factor graph (`x0 -> x1`) with `extro-torx` 0.0.3 (`torx.DFG`, `AbstractMatrixFactor`, `DeterministicFactor`, `DFGInfo`, and `JaxPRNGSampler`), comparing 4,096 empirical samples against the exact analytical joint distribution over `{00, 01, 10, 11}`. `WeightSweepLoop` does not call either Torx helper. Neither helper is a `SamplingBackend`, Thermalizers, or a hardware runner.

## License

Apache-2.0 (aligned with the THRML / Extropic public stack).
