# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

No Git tag and no GitHub Release exists for any version in this file.
Compare links at the bottom use commit SHAs. They are not tag URLs.

## [Unreleased]

## [0.7.1] - 2026-11-29

Patch cut of the tree at `4d054570` (merge of #33; the patch commit is
`e76437e` on parent `28caddae`). `pyproject.toml` and
`unsga3_extropic.__version__` had stayed `"0.7.0"` on that merge, the same
string already on `28caddae`, `9fda4793`, and `2478149`. This section is
that diff. It is not a tag and it was not published.

### Added

- Pure-NumPy 2-D nondominated sweep inside the default
  `_nondominated_mask_loop`, used only when the objective array is finite
  and has two columns. The pairwise scan remains for every other shape.
  The default path does not import `kernels` or numba.
- THRML Ising, Potts, and domain-wall backends reuse one
  `eqx.partition` / `eqx.combine` program under `@jax.jit` across
  `(weight, beta)`. An edgeless Ising graph uses `SpinEBMFactor`.
  `n_spins == 1` uses a single free block. `ThrmlDomainWallBackend`
  caches the checkerboard `ThrmlIsingBackend` and the spin-factor program.
- Additive CI job `py310-numpy` (Python 3.10, NumPy and pytest only,
  `pip install --no-deps -e .`, then `pytest -m 'not thrml and not torx and not deep'`).
  The existing jobs were not changed.
- `tests/test_audit_fixes.py` (12 functions, 13 collected tests, one of
  them marked `thrml`).
- Demo `--append-log` on the codon, Potts, and domain-wall scripts.
  Without it they still write under gitignored `demos/_out/` and do not
  append `benchmarks/records/runs.jsonl`. The codon demo sets
  `JAX_PLATFORMS=cpu` when that variable is unset.
- `benchmarks/run_oracle_continuous.py --front-dir`.
- `benchmarks/run_deep.py --force`, and `--skip-torx` reuses an existing
  `--torx-out` JSON file when one is present.
- Spike denominator cards
  `docs/spikes/shipped/2026-11-10-nd-kernel.md`,
  `docs/spikes/shipped/2026-11-19-ebr-plateau-stop.md`, and
  `docs/spikes/dominated/2026-11-19-ebr-lowest-energy-selection.md`,
  indexed from `docs/spikes/README.md`.

### Changed

- Package version is `0.7.1` in `pyproject.toml` and
  `src/unsga3_extropic/__init__.py`. The ROADMAP current-state sentence
  now says package `0.7.1`. Phase history and phase checkboxes were not
  edited.
- `matplotlib` was removed from the `dev` extra. `pytest` remains.
- `benchmarks/DEEP_RESULTS.md` was refreshed and matching rows were
  appended to `benchmarks/records/runs.jsonl`. Those committed rows are
  labeled `git_sha` `28caddaedb2c710f9e18c33c2a82da99aa6799cd`, recorded
  before `e76437e`. They were not re-timed at `e76437e` or `4d054570`.
- `benchmarks/ORACLE_RESULTS.md` gained a post-Hastings-fix 15-seed
  section generated 2026-11-26. The historical pre-fix tables were left
  in place. `benchmarks/ORACLE_UNSGA3_RESULTS.md` now states the
  `pop * n_gen` count beside the `(gens + 1) * pop` convention.
- `tests/test_ebr.py` compares the default run with `plateau=None`
  through an FMA-independent digest of decisions, objectives, and
  `n_evals`, plus a host-local full digest. The previous single pinned
  digest is gone.

### Fixed

- `ExactEwContinuousBackend` Hastings ratio is
  `log_alpha = -beta * (ey - e) + log_z_old - log_z_new`
  (the `log Z` terms had been swapped). `u` is drawn first, and
  `math.log(u)` runs only when `u > 0`. The truncated-normal proposal
  stops after 64 rejections and then uses `statistics.NormalDist.inv_cdf`,
  or a uniform draw on `[lower, upper]` when the in-box Gaussian mass is
  negligible.
- `compare_fronts` takes an explicit `hv_ref`. When that argument is
  omitted and a non-empty 2-D reference front is given, the reference
  point is anchored to the reference front alone. It falls back to the
  obtained front only when no reference front is provided.
- `generational_distance` returns `+inf` for an empty obtained front.
  An empty reference front still raises.
- `hypervolume_2d` requires shape `(n, 2)`, accepts an optional
  `decimals` argument, and accumulates area with a monotonic `best_f2`
  so duplicate objective rows are not counted twice.
- `Archive.nondominated` hashes rounded objectives with a stable NaN
  token and folds `-0.0` to `0.0`. The unused `unique_rows` result on
  that path was removed.
- Das–Dennis lattice growth stops at `max_lattice = max(n_weights * 4, 10000)`
  (and still at `H == 40`). If even `H = 1` exceeds that cap, weights
  are seeded Dirichlet samples.
- Domain-wall `valid_mask` requires finite `±1` spins.
- `TorxPswapCircuit` sets `swap_rate` to `0.0` when the two states in
  `state_pair` are identical.
- `results.py` rejects non-finite metric numbers, betas, and `hv_ref`
  entries, requires `date` to be at least 20 characters, and writes
  JSON with `allow_nan=False`. The run-record schema gives
  `hypervolume_2d` and `generational_distance` a minimum of 0 and
  `coverage` the range 0 to 1.
- Python 3.10: `typing.Never` was replaced with `typing.NoReturn` in
  `problems/continuous.py`, `classical/igd.py`,
  `benchmarks/oracle_report.py`, and `benchmarks/run_classical_unsga3.py`.
- `ExactEwMetropolisBackend` keeps the current `(e, f)` and does not
  call `objective_fn` again for a recorded state. `n_evals` counts the
  initial point plus each proposal.
- Classical niching walks a sorted set of remaining indices and sorts
  tied niches before the random choice. Duplicate repair mutates every
  coordinate and no longer takes `pm_prob`.

## [0.7.0] - 2026-10-02

Declared version, never tagged, never published. `pyproject.toml`
`version` and `__version__` became `"0.7.0"` together in `4bb4053e`
(2026-10-02 19:10:28 +0000) and that string was still in the tree at
`28caddaedb2c710f9e18c33c2a82da99aa6799cd` and at
`4d054570043c1caf82ec2d2f944bec69c2ee0016`. Nothing below was a GitHub
Release or a PyPI upload. The #33 patch is listed under 0.7.1.

Merged on main while this string was set, from the commit that
introduced it through #32:

- #19: NumPy classical generational U-NSGA-III column for continuous
  ZDT and DTLZ2 (`4bb4053e`), and the 15-seed record (`8f22cad`).
  This is the commit that set the version string.
- #21: spike-triage denominator and the ExactEw dominated archive.
- #22: the ExactEw dominated-card pointer stays when the oracle report
  is regenerated.
- #23: verification skill (launch, doctor, drive, and cleanup harness).
- #24: verification-skill follow-ups (pinned clone, per-drive records
  snapshot, evidence via argv, harness self-test).
- #27: optional jit/cuda backend for `nondominated_mask` (`2478149`).
- #28: NaN dominance fix, one ranking loop, and jit tests in CI.
- #29: numba-free default-path CI job and tighter nondominated-kernel tests.
- #31: opt-in lowest-energy selection and energy-plateau stop, the EBR
  spike benchmark and report, and the README pointers (`9fda4793`).
- #32: `PlateauStop` handles non-finite energies, and the improving-chain
  test is non-trivial (`28caddae`).

## [0.6.0] - 2026-10-02

Declared in `3db013e7` (2026-10-02 18:41:43 +0000). Never tagged, never
published. Replaced by 0.7.0 in `4bb4053e`.

- #17: NumPy ExactEw path for continuous ZDT and DTLZ2, and the 15-seed
  oracle record (`af191f7`).

## [0.5.0] - 2026-10-02

Declared in `4f97718e` (2026-10-02 17:40:02 +0000). Never tagged, never
published. Replaced by 0.6.0 in `3db013e7`.

- #14: domain-wall Ising image of the in-repo Potts chain, and the
  smoke front metrics (`f4cbc91`).
- #15: recorded the 2026-10-02 Thermalizers watch check (`d76b48a`).
- #16: multi-seed deep benchmark profile (`69f1cb7`) and the measured
  matrix (`b2cab4c`).

## [0.4.0] - 2026-10-02

Declared in `6abc7caf` (2026-10-02 17:22:29 +0000). Never tagged, never
published.

- #13: optional Torx PSWAP circuit behind the `torx` extra.

## [0.3.0] - 2026-10-02

Declared in `190ac86c` (2026-10-02 16:55:39 +0000). Never tagged, never
published.

- #12: keep the closer occupant of each reference direction.

## [0.2.0] - 2026-10-02

Declared in `933a5d8e` (2026-10-02 16:36:57 +0000). Never tagged, never
published.

- #11: THRML Potts backend and a front-comparison record trail.

## [0.1.1] - 2026-10-02

Declared in `7946bc1c`. The author timestamp is 2026-10-01 23:53:43
-0400 (2026-10-02 03:53:43 UTC). Never tagged, never published.

- #1: THRML Ising sampling hardened against the docs, and CI added.
- #2: algorithm-first roadmap (`a7aed93`).

## [0.1.0] - 2026-10-02

Declared in `3a03a744` (2026-10-02 03:35:18 +0000). Never tagged, never
published. The parent commit `0a855ae` has no package version.

- Initial scaffold: THRML Ising, ExactEw Metropolis, and the codon demo.

[Unreleased]: https://github.com/AppSprout-dev/unsga3-extropic/compare/4d054570043c1caf82ec2d2f944bec69c2ee0016...HEAD
[0.7.1]: https://github.com/AppSprout-dev/unsga3-extropic/compare/28caddaedb2c710f9e18c33c2a82da99aa6799cd...4d054570043c1caf82ec2d2f944bec69c2ee0016
[0.7.0]: https://github.com/AppSprout-dev/unsga3-extropic/compare/b43b32238ec69c801d9af43b1c4304c78680f545...28caddaedb2c710f9e18c33c2a82da99aa6799cd
[0.6.0]: https://github.com/AppSprout-dev/unsga3-extropic/compare/0e86069de424ab9eb3c144a6290dfa179b2c826a...b43b32238ec69c801d9af43b1c4304c78680f545
[0.5.0]: https://github.com/AppSprout-dev/unsga3-extropic/compare/ddc15f09243665d0d509d638dd9ba448f02a43f0...0e86069de424ab9eb3c144a6290dfa179b2c826a
[0.4.0]: https://github.com/AppSprout-dev/unsga3-extropic/compare/600c545f2cf12eb17bdb6aad27a478e49a9c4e0a...ddc15f09243665d0d509d638dd9ba448f02a43f0
[0.3.0]: https://github.com/AppSprout-dev/unsga3-extropic/compare/9569ac1dddaf2b4ddc1e671e6aad97c00d6b0b93...600c545f2cf12eb17bdb6aad27a478e49a9c4e0a
[0.2.0]: https://github.com/AppSprout-dev/unsga3-extropic/compare/497c00c504e870ef61d51149df3ae8d5b9791cba...9569ac1dddaf2b4ddc1e671e6aad97c00d6b0b93
[0.1.1]: https://github.com/AppSprout-dev/unsga3-extropic/compare/3a03a7443275f65fe08b43028ce37178b8042755...497c00c504e870ef61d51149df3ae8d5b9791cba
[0.1.0]: https://github.com/AppSprout-dev/unsga3-extropic/compare/0a855ae8af44f9877b964db3563ec2f756205a86...3a03a7443275f65fe08b43028ce37178b8042755
