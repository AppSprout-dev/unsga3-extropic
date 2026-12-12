# THRML demos

The three demo CLIs run a `WeightSweepLoop` on a THRML sampler (Ising block Gibbs, categorical Potts, and the domain-wall Ising image of the Potts chain), print the non-dominated front and fidelity metrics against the exact enumerated front, and write summaries and JSONL rows under `demos/_out/` (pass `--out-dir` to redirect, or `--append-log` to append to tracked `benchmarks/records/runs.jsonl`).

## Sub-features

- `demo-codon-smoke` codon Ising, 12 spins, `profile=smoke` (CI).
- `demo-potts-smoke` Potts chain, 6 sites K=3, `profile=smoke` (CI).
- `demo-domain-wall-smoke` domain-wall image of the same Potts chain, `profile=smoke` (CI).
- `demo-default` the same three without `--smoke` (`profile=default`, 8-site Potts/domain wall).
- `demo-record` each run writes a schema-valid JSONL row under `demos/_out/` (and only appends to tracked `benchmarks/records/runs.jsonl` when `--append-log` is passed).

## How to get to it (user POV)

- `python demos/run_codon_thrml.py [--smoke] [--out-dir DIR] [--append-log]`
- `python demos/run_potts_thrml.py [--smoke] [--out-dir DIR] [--append-log]`
- `python demos/run_domain_wall.py [--smoke] [--out-dir DIR] [--append-log]`

## Driving it with verify.sh

Preconditions:

- Baseline preconditions from the README hold.

- **Run the smokes.** `$V drive demos`. Each `demo_*_smoke` step ends `rc=0`.
- **Codon result.** In `demo_codon_thrml_smoke.log`: `eval_budget: 24`, `nd_count: 1`, `hypervolume_2d: 8.05`, `generational_distance: 0.0`, `exact_front_coverage: 0.333…` (seed 7, smoke budget; at a5e6f0b these match the committed smoke rows).
- **Potts result.** In `demo_potts_thrml_smoke.log`: `nd_count: 3`, `hypervolume_2d: 10.3`, `coverage: 0.4`.
- **Domain-wall result.** In `demo_domain_wall_smoke.log`: `nd_count: 4`, `hypervolume_2d: 10.8`, `coverage: 0.6`, notes say `Invalid thermometers excluded from the archive: 0` and `Sampler program is spin_ebm`.
- **Side effect.** `demos_runs_jsonl.numstat` is empty (tracked `runs.jsonl` stays clean). `demos_out/` holds `*_summary.json`, `*_runs.jsonl`, and front `.npy`/`.npz` files.
- **Default profile (optional, slower).** Run `.venv/bin/python demos/run_potts_thrml.py` by hand; `profile: default` and an 8-site instance appear in the summary.

## Gotchas

- Demos default to gitignored `demos/_out/` and leave tracked `benchmarks/records/runs.jsonl` untouched unless `--append-log` is passed explicitly.
- Metric values are deterministic per seed and THRML/JAX version. A different JAX minor can legitimately move them; compare against the committed smoke rows and report the versions from doctor before calling it a regression.
- The domain-wall K>=3 image does not use `ThrmlIsingBackend` (its spin graph is not 2-colored), so `spin_ebm` in notes is expected.
- The first THRML call JIT-compiles; ~5–10 s per demo on CPU is normal.
