# THRML-Native Spikes Results (Pre-Registered Iso-Budget A/B)

Git SHA: `06353928f004979b0f89fd71302cc93b1fb12a20`, JAX CPU, seeds `[7, 11, 19, 23, 29]`.

Every comparison runs at strictly identical `eval_budget` (`n_weights * len(betas) * n_samples`) and identical total Gibbs updates per chain.

## Spike 1 — Uniform `WeightSweepLoop` vs Two-Stage `AdaptiveWeightSweepLoop`

- `eval_budget`: **1296** (`n_weights=9`, `betas=(0.25, 0.5, 1.0, 2.0, 4.0, 8.0)`, `n_warmup=24`, `n_samples=24`, `steps_per_sample=2`)

| Problem | Variant | Mean HV (higher better) | Median HV | Mean GD (lower better) | Mean Coverage | Mean ND | Mean wall s |
|---|---|---:|---:|---:|---:|---:|---:|
| `grid_4x4` | `uniform` | 16.0000 | 16.0000 | 0.0000 | 1.0000 | 3.0 | 1.39 |
| `grid_4x4` | `adaptive` | 16.0000 | 16.0000 | 0.0000 | 1.0000 | 3.0 | 0.47 |
| `grid_6x6` | `uniform` | 480.0000 | 480.0000 | N/A | N/A | 13.8 | 1.23 |
| `grid_6x6` | `adaptive` | 470.8000 | 470.0000 | N/A | N/A | 13.2 | 0.41 |

### Per-seed rows

| Problem | Seed | Variant | Eval budget | ND | HV | GD | Coverage | Wall s |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| `grid_4x4` | 7 | `uniform` | 1296 | 3 | 16.0000 | 0.0000 | 1.0000 | 5.47 |
| `grid_4x4` | 7 | `adaptive` | 1296 | 3 | 16.0000 | 0.0000 | 1.0000 | 0.39 |
| `grid_4x4` | 11 | `uniform` | 1296 | 3 | 16.0000 | 0.0000 | 1.0000 | 0.27 |
| `grid_4x4` | 11 | `adaptive` | 1296 | 3 | 16.0000 | 0.0000 | 1.0000 | 0.47 |
| `grid_4x4` | 19 | `uniform` | 1296 | 3 | 16.0000 | 0.0000 | 1.0000 | 0.51 |
| `grid_4x4` | 19 | `adaptive` | 1296 | 3 | 16.0000 | 0.0000 | 1.0000 | 0.62 |
| `grid_4x4` | 23 | `uniform` | 1296 | 3 | 16.0000 | 0.0000 | 1.0000 | 0.42 |
| `grid_4x4` | 23 | `adaptive` | 1296 | 3 | 16.0000 | 0.0000 | 1.0000 | 0.47 |
| `grid_4x4` | 29 | `uniform` | 1296 | 3 | 16.0000 | 0.0000 | 1.0000 | 0.27 |
| `grid_4x4` | 29 | `adaptive` | 1296 | 3 | 16.0000 | 0.0000 | 1.0000 | 0.42 |
| `grid_6x6` | 7 | `uniform` | 1296 | 14 | 478.0000 | N/A | N/A | 4.40 |
| `grid_6x6` | 7 | `adaptive` | 1296 | 13 | 468.0000 | N/A | N/A | 0.31 |
| `grid_6x6` | 11 | `uniform` | 1296 | 14 | 482.0000 | N/A | N/A | 0.32 |
| `grid_6x6` | 11 | `adaptive` | 1296 | 13 | 474.0000 | N/A | N/A | 0.29 |
| `grid_6x6` | 19 | `uniform` | 1296 | 14 | 478.0000 | N/A | N/A | 0.27 |
| `grid_6x6` | 19 | `adaptive` | 1296 | 13 | 470.0000 | N/A | N/A | 0.27 |
| `grid_6x6` | 23 | `uniform` | 1296 | 13 | 480.0000 | N/A | N/A | 0.37 |
| `grid_6x6` | 23 | `adaptive` | 1296 | 14 | 470.0000 | N/A | N/A | 0.43 |
| `grid_6x6` | 29 | `uniform` | 1296 | 14 | 482.0000 | N/A | N/A | 0.77 |
| `grid_6x6` | 29 | `adaptive` | 1296 | 13 | 472.0000 | N/A | N/A | 0.74 |

## Spike 2 — Sequential Anneal `ThrmlIsingBackend` vs `ParallelTemperingIsingBackend`

- `eval_budget`: **1008** (`n_weights=7`, `betas=(0.15, 0.35, 0.8, 1.8, 4.0, 8.0)`, `n_warmup=24`, `n_samples=24`, `steps_per_sample=2`)

| Problem | Variant | Mean HV (higher better) | Median HV | Mean GD (lower better) | Mean Coverage | Mean ND | Mean wall s |
|---|---|---:|---:|---:|---:|---:|---:|
| `diag_4x4` | `sequential` | 182.0000 | 182.0000 | 0.0000 | 1.0000 | 10.0 | 1.33 |
| `diag_4x4` | `tempering` | 171.2000 | 168.0000 | 0.1690 | 0.6417 | 7.2 | 2.59 |
| `diag_6x6` | `sequential` | 709.6000 | 714.0000 | N/A | N/A | 14.8 | 1.90 |
| `diag_6x6` | `tempering` | 623.6000 | 626.0000 | N/A | N/A | 7.2 | 1.96 |

### Per-seed rows

| Problem | Seed | Variant | Eval budget | ND | HV | GD | Coverage | Wall s |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| `diag_4x4` | 7 | `sequential` | 1008 | 10 | 182.0000 | 0.0000 | 1.0000 | 5.12 |
| `diag_4x4` | 7 | `tempering` | 1008 | 7 | 168.0000 | 0.8452 | 0.4583 | 4.74 |
| `diag_4x4` | 11 | `sequential` | 1008 | 10 | 182.0000 | 0.0000 | 1.0000 | 0.26 |
| `diag_4x4` | 11 | `tempering` | 1008 | 6 | 168.0000 | 0.0000 | 0.5000 | 1.53 |
| `diag_4x4` | 19 | `sequential` | 1008 | 10 | 182.0000 | 0.0000 | 1.0000 | 0.38 |
| `diag_4x4` | 19 | `tempering` | 1008 | 6 | 168.0000 | 0.0000 | 0.5000 | 2.19 |
| `diag_4x4` | 23 | `sequential` | 1008 | 10 | 182.0000 | 0.0000 | 1.0000 | 0.48 |
| `diag_4x4` | 23 | `tempering` | 1008 | 8 | 174.0000 | 0.0000 | 0.8333 | 2.00 |
| `diag_4x4` | 29 | `sequential` | 1008 | 10 | 182.0000 | 0.0000 | 1.0000 | 0.41 |
| `diag_4x4` | 29 | `tempering` | 1008 | 9 | 178.0000 | 0.0000 | 0.9167 | 2.50 |
| `diag_6x6` | 7 | `sequential` | 1008 | 15 | 712.0000 | N/A | N/A | 8.31 |
| `diag_6x6` | 7 | `tempering` | 1008 | 6 | 626.0000 | N/A | N/A | 4.89 |
| `diag_6x6` | 11 | `sequential` | 1008 | 16 | 714.0000 | N/A | N/A | 0.30 |
| `diag_6x6` | 11 | `tempering` | 1008 | 8 | 654.0000 | N/A | N/A | 1.27 |
| `diag_6x6` | 19 | `sequential` | 1008 | 16 | 716.0000 | N/A | N/A | 0.30 |
| `diag_6x6` | 19 | `tempering` | 1008 | 7 | 590.0000 | N/A | N/A | 1.22 |
| `diag_6x6` | 23 | `sequential` | 1008 | 15 | 714.0000 | N/A | N/A | 0.30 |
| `diag_6x6` | 23 | `tempering` | 1008 | 9 | 662.0000 | N/A | N/A | 1.21 |
| `diag_6x6` | 29 | `sequential` | 1008 | 12 | 692.0000 | N/A | N/A | 0.31 |
| `diag_6x6` | 29 | `tempering` | 1008 | 6 | 586.0000 | N/A | N/A | 1.22 |
