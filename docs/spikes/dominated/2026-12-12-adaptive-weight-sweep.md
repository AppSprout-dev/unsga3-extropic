# Two-stage adaptive weight infill (`AdaptiveWeightSweepLoop`)

Archived 2026-12-12. Label: `dominated:hv`. The committed cells in [benchmarks/THRML_SPIKES_RESULTS.md](../../../benchmarks/THRML_SPIKES_RESULTS.md) are `still_true`.

Pre-registered iso-`eval_budget` A/B comparing uniform `WeightSweepLoop` against two-stage `AdaptiveWeightSweepLoop` (`stage1_fraction=0.5`, deterministic maximin simplex gap infill in `select_simplex_infill_weights`) over 5 seeds `(7, 11, 19, 23, 29)` with identical `n_weights=9`, `betas=(0.25, 0.5, 1.0, 2.0, 4.0, 8.0)`, `n_warmup=24`, `n_samples=24`, `steps_per_sample=2` (`eval_budget=1296` per seed).

- `GridIsingProblem(4x4, frustration=0.35)`: tied on all 5 seeds (`Mean HV 16.0000`, `Median HV 16.0000`, `Mean GD 0.0000`, `Mean Coverage 1.0000`, `Mean ND 3.0`).
- `GridIsingProblem(6x6, frustration=0.35)`: uniform `WeightSweepLoop` outperformed `AdaptiveWeightSweepLoop` on every seed (`Mean HV 480.0000`, `Median HV 480.0000`, `Mean ND 13.8` vs `Mean HV 470.8000`, `Median HV 470.0000`, `Mean ND 13.2`).

Spending part of the fixed weight budget on Stage 2 infill narrows early extreme-weight coverage and yields strictly worse 2-D hypervolume on the larger frustrated lattice. The module stays opt-in in `unsga3_extropic.adaptive_loop` without SBX or polynomial mutation, and uniform `WeightSweepLoop` remains the default.

See [benchmarks/THRML_SPIKES_RESULTS.md](../../../benchmarks/THRML_SPIKES_RESULTS.md) and [benchmarks/records/thrml_spikes.json](../../../benchmarks/records/thrml_spikes.json).

## Denominator

```text
attempted: 1
filtered: 1
shipped: 0
proof_surface_pct: 100

proxy_kind: eval_budget
proxy_value: eval_budget=1296 per seed (9 weights, 6 betas, 24 warmup, 24 samples, 2 steps); seeds [7, 11, 19, 23, 29]; grid_4x4 tied at HV=16.0000; grid_6x6 Mean HV dropped 480.0000 -> 470.8000
proxy_artifact: benchmarks/THRML_SPIKES_RESULTS.md

backend_label: THRML-native
energy_identity: yes
import_graph_matches_readme: yes

not_claimed: default WeightSweepLoop replacement; HV improvement on equal eval_budget; SBX or polynomial mutation inside WeightSweepLoop
dominated_path: dominated:hv

model_name: N/A
prompts: N/A
fail_list_shipped: yes
```
