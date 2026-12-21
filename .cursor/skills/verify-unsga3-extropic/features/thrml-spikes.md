# THRML spikes

`benchmarks/run_thrml_spikes.py` runs the pre-registered 5-seed iso-budget A/B of uniform `WeightSweepLoop` vs `AdaptiveWeightSweepLoop`, and sequential `ThrmlIsingBackend` vs `ParallelTemperingIsingBackend`, on frustrated grid Ising problems. It writes `benchmarks/records/thrml_spikes.json` and `benchmarks/THRML_SPIKES_RESULTS.md`. Both opt-in variants were archived as `dominated:hv`; the default loop and sequential backend are unchanged.

## Sub-features

- `spikes-adaptive` spike 1: 4x4 and 6x6 grids, seeds 7/11/19/23/29, `eval_budget` 1296.
- `spikes-tempering` spike 2: 4-color diagonal 4x4 and 6x6 grids, same seeds, `eval_budget` 1008.
- `spikes-metrics` HV, ND, GD, and coverage match the committed JSON; wall times and `git_sha` may change.

## How to get to it (user POV)

- `python benchmarks/run_thrml_spikes.py`

## Driving it with verify.sh

Preconditions:

- Baseline preconditions from the README hold.

- **Run it.** `$V drive spikes` (~20 s on CPU). Step `thrml_spikes` ends `rc=0`.
- **Copied outputs.** Evidence holds `spikes/thrml_spikes.json` and `spikes/THRML_SPIKES_RESULTS.md`.
- **Metrics.** `SUMMARY.txt` says `spikes search metrics match committed thrml_spikes.json`. Spike 1 mean HV is `16.0000` on `grid_4x4` for both variants; spike 2 sequential mean HV is `182.0000` on `diag_4x4`.
- **Restore.** `$V cleanup` checks the two tracked files back out. Do not commit a verification rewrite: wall times and `git_sha` change even when the search metrics match.

## Gotchas

- The CLI has no `--out` / `--summary` flags. It always rewrites the tracked JSON and markdown. The harness copies them into evidence, then cleanup restores them.
- Compare search metrics, not bytes. `git_sha` and `wall_s` change every run.
- 6x6 problems have `n_spins > 16`, so GD and coverage are `N/A`.
- This command is not in default CI. The writeup is `benchmarks/THRML_SPIKES_RESULTS.md` and `docs/spikes/dominated/`.
