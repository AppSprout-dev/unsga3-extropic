# Benchmark records

Append-only log of search runs. Later phases add lines; they do not rewrite old ones.

Each line of a JSONL file is one object matching [`run_record.schema.json`](run_record.schema.json) (schema version 1). `unsga3_extropic.results.validate_run_record` checks the same keys.

| Field | Meaning |
|-------|---------|
| `date` | UTC ISO-8601 (`2026-10-02T16:19:45Z`) |
| `git_sha` | `git rev-parse HEAD` at record time, or `unknown` |
| `issue`, `phase` | Issue this run is evidence for (`4`, `1` for the Potts smoke). A plumbing row uses `none` |
| `problem`, `backend` | `potts_chain` / `thrml_potts` for the categorical smoke. `stub` / `none` is not a measurement |
| `seeds` | Seeds passed to `sample_weight`. `WeightSweepLoop` uses `base + 1009 * weight_index` |
| `schedule` | Betas, warmup, samples per beta, steps between samples, weight count. `SamplingSchedule` has no beta; betas rescale Potts weights |
| `eval_budget` | Number of recorded objective vectors (`n_weights * len(betas) * n_samples` for a finished sweep). Not Gibbs micro-steps |
| `metrics.nd_count` | Unique non-dominated objective rows kept by the archive |
| `metrics.hypervolume_2d` | 2-D minimization hypervolume against `metrics.hv_ref`. Null when the front is not 2-D |
| `metrics.generational_distance` | Mean Euclidean distance from the run front to the reference front. Null when either front is empty |
| `metrics.coverage` | Fraction of the **reference** front weakly dominated by the run front (minimization). Null when either front is empty |
| `artifacts.front` | Path to the run's non-dominated front, `.npy` or `.npz` shape `(n, M)`. An `.npz` stores the array as `front`, or as its only array |
| `notes` | Free text. A measured run names its reference front. It also records how many closer occupants niche survival kept (quota 1). `metrics.nd_count` stays the non-dominated archive size |

Front files are local artifacts (gitignored under `artifacts/` next to the JSONL). Commit the JSONL when a number should stay in the history. The loader is `unsga3_extropic.fidelity.load_front`. It does not launch Bend, C#, or ZDT1.

```bash
python benchmarks/append_run.py --stub --out benchmarks/records/runs.jsonl
python benchmarks/append_run.py --smoke --out benchmarks/records/runs.jsonl
```

`--stub` writes a schema-valid row with null HV / GD / coverage and does not sample. `--smoke` runs the in-repo Potts chain (THRML, issue 4) and fills metrics with the harness from issue 6. Neither command searches for a beta schedule.

`demos/run_codon_thrml.py` and `demos/run_potts_thrml.py` append the same kind of record under `demos/_out/` and to `benchmarks/records/runs.jsonl`. The codon line is issue `5` / phase `2`. The Potts line stays issue `4` / phase `1` and mentions the niche count in `notes`.

`demos/run_domain_wall.py` appends a line for the domain-wall Ising image of the same Potts chain (issue `10`, phase `optional`, backend `thrml_domain_wall`). `notes` names the sampler (`thrml_ising` or `spin_ebm`) and how many invalid thermometers were left out of the archive. That run is a THRML simulation. It is not a Z1 measurement.

The optional Torx smoke (`demos/run_torx_pswap.py`, issue 7) reports a PSWAP stay/swap rate. That rate is not a minimization front, so the demo does not append a line here. The `torx` pytest is the record of that rate.

## Classical continuous U-NSGA-III

`benchmarks/run_classical_unsga3.py` runs NumPy U-NSGA-III on ZDT1, ZDT2, and DTLZ2 (seeds 1–15, Bend pop×gens). Front CSVs and `igd=` sidecars go under `records/classical_unsga3/`. The table is `ORACLE_UNSGA3_RESULTS.md`. IGD is the mean distance from each reference-front point to the nearest obtained point (`fidelity.inverted_generational_distance`). This runner does not call `WeightSweepLoop`, THRML, Bend, or pymoo. The ExactEw log and `ORACLE_RESULTS.md` stay the weight-sweep column.

## Smoke, default, and deep

`notes` on new rows start with `profile=smoke`, `profile=default`, or `profile=deep`. Rows committed before that prefix are the CI smokes: codon `eval_budget` 24, Potts and domain wall `eval_budget` 16. The log is append-only, so those lines are not rewritten.

| Profile | Where | What it is |
|---------|--------|------------|
| `smoke` | `demos/run_*.py --smoke`, `benchmarks/append_run.py --smoke`, default CI | Two weights, two betas, one seed. Potts chain has 6 sites |
| `default` | the same demos without `--smoke` | Medium budget, one seed. Potts and domain wall use 8 sites |
| `deep` | `benchmarks/run_deep.py` | 11 simplex weights, six betas, 24 warmup, 24 samples, 2 steps between samples, seeds `7`, `11`, `19`. Same instances as smoke. Not in default CI |

Deep recorded rows per seed, before the domain-wall thermometer filter: `11 * 6 * 24 = 1584`. Across three seeds that is 4752. The codon smoke is 24. The Potts smoke is 16.

```bash
python benchmarks/run_deep.py
python benchmarks/run_deep.py --only codon
python benchmarks/run_deep.py --skip-torx
```

Each seed is a new process. JAX keeps compiled programs for the life of the process, and a single process holding every seed ran out of host memory. A row already in the log with `profile=deep` and this schedule is skipped, so stopping and starting the command again resumes.

`benchmarks/DEEP_RESULTS.md` is rewritten from that invocation. Search rows append to `records/runs.jsonl`. The Torx deep check (100,000 samples, three seeds, same `p = 0.3` as the docs quickstart) is a stay/swap rate in `records/torx_pswap_deep.json`. It is not a front, so it is not a JSONL row. `.github/workflows/deep.yml` runs the full command on `workflow_dispatch` and uploads the files. It does not commit them.

Deep rows are THRML simulations, plus a NumPy `exact_ew` bit-flip Metropolis run on the codon chain. They are not Z1 measurements and they do not call Thermalizers.

## Continuous oracle (NumPy ExactEw)

`benchmarks/run_oracle_continuous.py` is a different profile, `profile=oracle-continuous`, backend `exact_ew_continuous`. Problems are continuous ZDT1 `n=30`, ZDT2 `n=30`, and DTLZ2 `M=3` `k=10` (`n=12`), seeds 1–15. It is not THRML. Objective calls track the Bend ORACLE-MULTISEED budgets (ZDT1 `52*100=5200`, ZDT2 `52*250=13000`, DTLZ2 `92*150=13800`, of which DTLZ2 spends 13741 because 91 Das–Dennis directions do not divide 13800). `eval_budget` remains the recorded-sample count.

IGD in `benchmarks/ORACLE_RESULTS.md` is the `igd=` line from `unsga3-bend/ab/igd_vs_pymoo.py` (analytic PF 500 points; DTLZ2 Das–Dennis partitions 12, 91 points). The script does not invent that number. Bend and C# cells in the table are the published ORACLE-MULTISEED strings. Non-dominated objective CSVs live in `benchmarks/records/oracle_fronts/`. CI does not run this command.

```bash
export UNSGA3_BEND_ROOT=/path/to/unsga3-bend   # optional; /workspace/unsga3-bend is also checked
python benchmarks/run_oracle_continuous.py
```

## Optional nondominated kernel

`benchmarks/run_nd_kernel.py` times `archive.nondominated_mask` backends (`loop` is the default BEFORE column). It does not sample, does not call `WeightSweepLoop`, and does not write tracked records unless `--out` is set. Numbers live in [ND_KERNEL_RESULTS.md](ND_KERNEL_RESULTS.md). The writeup is [docs/nd_kernel.md](../docs/nd_kernel.md).

```bash
python benchmarks/run_nd_kernel.py
python benchmarks/run_nd_kernel.py --out /tmp/nd_kernel.md
```

`jit` needs the optional `kernels` extra (`pip install -e '.[kernels]'`). `cuda` is skipped when no GPU is present. CI does not run this command.

## Shared bench kit (`bench-kit-v1.1`)

Parity and timing against [AppSprout-dev/unsga3-bench-kit](https://github.com/AppSprout-dev/unsga3-bench-kit) tag `bench-kit-v1.1` (commit `677b15b9d50d5a083277a5178518d5e4d932a285`). The adapter lives in [`bench_kit/`](bench_kit/). It reads `nds/v1` fixtures, compares ordered fronts and ranks from `_fronts` / `_ranks` to the full C# goldens, checks raw `nondominated_mask` front 0 on each available backend, and does not use `Archive.nondominated`. Extropic is ordered-front. Exceptions are declared only by explicit case name in `DECLARED_EXCEPTION_CASES`. For each declared constraint-violation case, a feasible-subset check keeps only feasible golden indices and compares those ordered fronts with `_fronts` on the feasible rows. `.github/workflows/bench-kit.yml` pins the tag, checks `MANIFEST.sha256`, runs the 148 parity cases, and smokes `bench_m3_n100`.

```bash
git clone --branch bench-kit-v1.1 https://github.com/AppSprout-dev/unsga3-bench-kit.git .bench-kit
export UNSGA3_BENCH_KIT=$PWD/.bench-kit
python benchmarks/bench_kit/run_parity.py --kit "$UNSGA3_BENCH_KIT"
python benchmarks/bench_kit/run_results.py --kit "$UNSGA3_BENCH_KIT" --backend loop --out /tmp/unsga3-extropic-bench-kit-v1.1.json
```

The committed results file [`bench_kit/results/unsga3-extropic.bench-kit-v1.1.json`](bench_kit/results/unsga3-extropic.bench-kit-v1.1.json) was measured on this Cloud Agent VM (`hostname=cursor`). That machine is not the reference machine `DESKTOP-ELN7SGD`. Speed tables may compare only results from the same machine and the same kit tag.

Jason, to record the reference numbers on `DESKTOP-ELN7SGD`:

```bash
git clone https://github.com/AppSprout-dev/unsga3-extropic.git
cd unsga3-extropic
git checkout <port-sha>
python -m pip install -e ".[dev,cpu,kernels]"
git clone --branch bench-kit-v1.1 https://github.com/AppSprout-dev/unsga3-bench-kit.git .bench-kit
python benchmarks/bench_kit/run_results.py --kit .bench-kit --backend loop --out benchmarks/bench_kit/results/unsga3-extropic.bench-kit-v1.1.DESKTOP-ELN7SGD.json
```

Use the same `--backend` names PROTOCOL.md lists (`loop`, `tiled`, `jit`, `jit_parallel`, `cuda`). `cuda` needs a GPU.

## EBR spike (selection and plateau stop)

`benchmarks/run_ebr_spike.py` runs the deep codon and Potts tasks (seeds 7, 11, 19) with the default ExactEw chain, with opt-in lowest-energy selection, with the opt-in energy-plateau stop, and with the shipped THRML backend. It writes `records/ebr_spike.json` (or `--out`) and does not touch `runs.jsonl`. `benchmarks/ebr_spike_report.py` renders the tables in [EBR_SPIKE_RESULTS.md](EBR_SPIKE_RESULTS.md). The note is [docs/ebr_note.md](../docs/ebr_note.md). CI does not run this command (about 9 minutes on CPU, mostly THRML; `--skip-thrml` takes seconds).

```bash
python benchmarks/run_ebr_spike.py
python benchmarks/run_ebr_spike.py --skip-thrml --out /tmp/ebr_spike.json
python benchmarks/ebr_spike_report.py
```
