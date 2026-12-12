# THRML replica-exchange parallel tempering (`ParallelTemperingIsingBackend`)

Archived 2026-12-12. Label: `dominated:hv`. The committed cells in [benchmarks/THRML_SPIKES_RESULTS.md](../../../benchmarks/THRML_SPIKES_RESULTS.md) are `still_true`.

Pre-registered iso-`eval_budget` A/B comparing sequential-anneal `ThrmlIsingBackend` against `ParallelTemperingIsingBackend` (`swap_interval=1`) on strongly frustrated 4-color diagonal lattices (`diagonals=True, frustration=0.5`) over 5 seeds `(7, 11, 19, 23, 29)` with identical `n_weights=7`, `betas=(0.15, 0.35, 0.8, 1.8, 4.0, 8.0)`, `n_warmup=24`, `n_samples=24`, `steps_per_sample=2` (`eval_budget=1008` and equal Gibbs updates per chain).

- `diag_4x4` (`4x4`, 4-color): sequential `ThrmlIsingBackend` beat parallel tempering across all metrics (`Mean HV 182.0000`, `Median HV 182.0000`, `Mean GD 0.0000`, `Mean Coverage 1.0000`, `Mean ND 10.0`, `1.33s` vs `Mean HV 171.2000`, `Median HV 168.0000`, `Mean GD 0.1690`, `Mean Coverage 0.6417`, `Mean ND 7.2`, `2.59s`).
- `diag_6x6` (`6x6`, 4-color): sequential `ThrmlIsingBackend` beat parallel tempering on every seed (`Mean HV 709.6000`, `Median HV 714.0000`, `Mean ND 14.8`, `1.90s` vs `Mean HV 623.6000`, `Median HV 626.0000`, `Mean ND 7.2`, `1.96s`).

Sequential annealing from warm to cold betas concentrates every recorded draw along a cooled trajectory while parallel tempering spends its fixed `n_samples` evenly across independent hot/cold replicas and pays host-side step orchestration overhead. `ParallelTemperingIsingBackend` remains opt-in in `unsga3_extropic.tempering` and sequential `ThrmlIsingBackend` stays the default.

See [benchmarks/THRML_SPIKES_RESULTS.md](../../../benchmarks/THRML_SPIKES_RESULTS.md) and [benchmarks/records/thrml_spikes.json](../../../benchmarks/records/thrml_spikes.json).

## Denominator

```text
attempted: 1
filtered: 1
shipped: 0
proof_surface_pct: 100

proxy_kind: eval_budget
proxy_value: eval_budget=1008 per seed (7 weights, 6 betas, 24 warmup, 24 samples, 2 steps); seeds [7, 11, 19, 23, 29]; diag_4x4 Mean HV dropped 182.0000 -> 171.2000 (Coverage 1.0000 -> 0.6417); diag_6x6 Mean HV dropped 709.6000 -> 623.6000
proxy_artifact: benchmarks/THRML_SPIKES_RESULTS.md

backend_label: THRML-native
energy_identity: yes
import_graph_matches_readme: yes

not_claimed: default ThrmlIsingBackend replacement; HV/GD/coverage gain or wall-time speedup at equal eval_budget; hardware acceleration
dominated_path: dominated:hv

model_name: N/A
prompts: N/A
fail_list_shipped: yes
```
