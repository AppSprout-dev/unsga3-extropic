# THRML demos

The four demo CLIs run a `WeightSweepLoop` on a THRML sampler (Ising block Gibbs, categorical Potts, the domain-wall Ising image of the Potts chain, and 2-D grid Ising/Potts), print the non-dominated front and fidelity metrics against the exact enumerated front when that front exists, and write summaries under `demos/_out/`. Codon, Potts, and domain wall also write JSONL rows there and append to tracked `benchmarks/records/runs.jsonl` only when `--append-log` is passed. The grid demo writes `grid_summary.json` and front `.npy` files and has no `--append-log` flag.

## Sub-features

- `demo-codon-smoke` codon Ising, 12 spins, `profile=smoke` (CI).
- `demo-potts-smoke` Potts chain, 6 sites K=3, `profile=smoke` (CI).
- `demo-domain-wall-smoke` domain-wall image of the same Potts chain, `profile=smoke` (CI).
- `demo-grid-smoke` 3x3 2-color Ising, 3x3 4-color diagonal Ising, and 2x3 Potts, `profile=smoke` (CI).
- `demo-default` the same four without `--smoke` (`profile=default`; Potts/domain wall use an 8-site chain; grid uses 4x4 Ising and 3x3 Potts).
- `demo-record` codon/Potts/domain-wall each write a schema-valid JSONL row under `demos/_out/` (and only append to tracked `benchmarks/records/runs.jsonl` when `--append-log` is passed).

## How to get to it (user POV)

- `python demos/run_codon_thrml.py [--smoke] [--append-log]`
- `python demos/run_potts_thrml.py [--smoke] [--append-log]`
- `python demos/run_domain_wall.py [--smoke] [--append-log]`
- `python demos/run_grid_thrml.py [--smoke]`

## Driving it with verify.sh

Preconditions:

- Baseline preconditions from the README hold.

- **Run the smokes.** `$V drive demos`. Each `demo_*_smoke` step ends `rc=0`.
- **Codon result.** In `demo_codon_thrml_smoke.log`: `eval_budget: 24`, `nd_count: 1`, `hypervolume_2d: 8.05`, `generational_distance: 0.0`, `exact_front_coverage: 0.333…` (seed 7, smoke budget; at a5e6f0b these match the committed smoke rows).
- **Potts result.** In `demo_potts_thrml_smoke.log`: `nd_count: 3`, `hypervolume_2d: 10.3`, `coverage: 0.4`.
- **Domain-wall result.** In `demo_domain_wall_smoke.log`: `nd_count: 4`, `hypervolume_2d: 10.8`, `coverage: 0.6`, notes say `Invalid thermometers excluded from the archive: 0` and `Sampler program is spin_ebm`.
- **Grid result.** In `demo_grid_thrml_smoke.log`: `grid_ising_2color: colors=2 deg<=4 evals=48 nd=5 gd=0.0`, `grid_ising_4color_diag: colors=4 deg<=8 evals=48 nd=4 gd=0.0`, `grid_potts_2color: colors=2 deg<=3 evals=48 nd=4 gd=0.790…`. `demos_out/grid_summary.json` holds the three runs with `profile: smoke`.
- **Side effect.** `demos_runs_jsonl.numstat` is empty (tracked `runs.jsonl` stays clean). `demos_out/` holds `*_summary.json`, codon/Potts/domain-wall `*_runs.jsonl`, `grid_summary.json`, and front `.npy`/`.npz` files.
- **Default profile (optional, slower).** Run `.venv/bin/python demos/run_potts_thrml.py` by hand; `profile: default` and an 8-site instance appear in the summary. `.venv/bin/python demos/run_grid_thrml.py` is the default grid budget.

## Gotchas

- Codon, Potts, and domain-wall demos default to gitignored `demos/_out/` and leave tracked `benchmarks/records/runs.jsonl` untouched unless `--append-log` is passed explicitly. None of the four demos accepts `--out-dir`; output is always `demos/_out/`.
- `demos/run_grid_thrml.py --help` lists only `--smoke`. The module docstring still mentions `--append-log`, but that flag is not implemented.
- Metric values are deterministic per seed and THRML/JAX version. A different JAX minor can legitimately move them; compare against the committed smoke rows and report the versions from doctor before calling it a regression.
- The domain-wall K>=3 image does not use `ThrmlIsingBackend` (its spin graph is not 2-colored), so `spin_ebm` in notes is expected.
- Grid 4-color diagonal Ising uses an explicit coloring; `n_colors=4` in the summary is expected.
- The first THRML call JIT-compiles; ~5–10 s per demo on CPU is normal.
