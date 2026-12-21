---
name: verify-unsga3-extropic
description: Verify unsga3-extropic (THRML/Torx weight-sweep U-NSGA-III library) end to end through its real user surfaces, the demo CLIs, benchmark CLIs, and the CI pytest matrix, with a scripted launch/doctor/drive/cleanup harness. Reach for it before claiming a change to the loop, backends, problems, classical column, benchmarks, or records works, and for the monthly verification upkeep.
---

# Verify unsga3-extropic

The product is a Python library. Users touch it through these CLI surfaces, all run from the repo root:

| Surface | Entry points | Feature file |
|---|---|---|
| THRML demos (primary) | `demos/run_codon_thrml.py`, `demos/run_potts_thrml.py`, `demos/run_domain_wall.py`, `demos/run_grid_thrml.py` (`--smoke` or default) | [features/thrml-demos.md](features/thrml-demos.md) |
| Torx extras (optional) | `demos/run_torx_pswap.py`, `demos/run_torx_dfg.py`, `pytest -m torx` | [features/torx-pswap.md](features/torx-pswap.md), [features/torx-dfg.md](features/torx-dfg.md) |
| Oracle columns | `benchmarks/run_classical_unsga3.py`, `benchmarks/run_oracle_continuous.py` | [features/oracle-columns.md](features/oracle-columns.md) |
| Run records + deep | `benchmarks/append_run.py`, `benchmarks/run_deep.py` | [features/run-records-and-deep.md](features/run-records-and-deep.md) |
| THRML-native spikes | `benchmarks/run_thrml_spikes.py` | [features/thrml-spikes.md](features/thrml-spikes.md) |

There is no server, port, or UI. Every drive is a short-lived process; "launch" means build the venv once. Nothing here talks to the network after install, calls TypeSafe, or touches hardware (no Thermalizers, no Z1). Optional slower CLIs that CI does not run (`benchmarks/run_nd_kernel.py`, `benchmarks/run_ebr_spike.py`) are documented in `benchmarks/README.md` and are not default journeys.

Helper: `.cursor/skills/verify-unsga3-extropic/scripts/verify.sh` (below as `V`). Every drive writes a transcript per command (`$ cmd`, cwd, UTC date, short SHA, output, `rc=`) and appends a line to `SUMMARY.txt` in the evidence dir.

```bash
V=.cursor/skills/verify-unsga3-extropic/scripts/verify.sh
```

## Launch

```bash
$V launch     # creates .venv (python3.12 > 3.11 > python3), pip install -e ".[dev,cpu,torx,kernels]", pip install pymoo
```

Ready when it prints `READY venv=<path>`. CI uses Python 3.12; `extro-torx` 0.0.3+ supports Python >= 3.10 (0.0.2 required >= 3.11). The `kernels` extra is what CI's `test` job installs so jit ranking tests can run. pymoo is not a package dependency; it is only for unsga3-bend's `ab/igd_vs_pymoo.py` (oracle journey). Override the venv with `VERIFY_VENV=/path`. Teardown of the venv is `rm -rf .venv` and is not part of normal cleanup. Creating the venv needs the matching `python3-venv` package (`ensurepip`).

## Doctor

```bash
$V doctor     # read-only; exit 0 and "DOCTOR OK" means worth driving
```

It checks: HEAD SHA and branch; venv exists; `unsga3_extropic` imports from **this** checkout (an editable install from another clone on the same box is the classic false pass); thrml/jax/numpy/pytest versions; torx, pymoo, and numba presence; which unsga3-bend checkout the oracle journey will use (see Bend below); whether tracked benchmark records are already modified; and, mid-run, whether they still match the run's last snapshot. Doctor writes nothing. Run it first and whenever a result looks off.

## Drive

```bash
$V drive ci          # CI test + torx jobs this venv can run (kernels pytest, four THRML smokes, Torx PSWAP + DFG)
$V drive demos       # four THRML smokes (default output stays in demos/_out/)
$V drive torx        # pytest -m torx + PSWAP demo + DFG demo
$V drive classical   # classical U-NSGA-III seed 1 on zdt1/zdt2/dtlz2; must be byte-identical to committed fronts
$V drive oracle      # ExactEw continuous seed 1 + Bend IGD into evidence (preserving pre-fix historical CSVs)
$V drive records     # append_run --stub/--smoke into evidence, schema-validated
$V drive deep-codon  # run_deep.py --only codon --only exact_ew --skip-torx (~3 min CPU), redirected into evidence
$V drive spikes      # run_thrml_spikes.py (~20 s CPU); HV/ND/GD/coverage must match committed JSON
```

Exit code is non-zero if any step failed. Multiple drives in one session share one evidence dir until `cleanup`.

`drive ci` mirrors `.github/workflows/ci.yml` jobs `test` and `torx` for this checkout's venv. It does not recreate the `default-path` job (that job requires numba to be absent) or the `py310-numpy` job (Python 3.10, NumPy only).

Records snapshot (`benchmarks/records/{runs.jsonl,oracle_fronts,classical_unsga3,thrml_spikes.json}` plus `benchmarks/THRML_SPIKES_RESULTS.md`, which cleanup restores with git):
- The first `drive` of a run refuses unless those paths are clean, then writes a fingerprint (porcelain status, binary diff against HEAD, and hashes of untracked files) to `.verify-evidence/.state/records.sha256`.
- Each `drive` ends by re-snapshotting, so the harness's own writes become the new baseline.
- Every later `drive`, and `cleanup`, recomputes the fingerprint and refuses with `changed since this run's last snapshot` if it differs. A hand edit or another run's write between drives is never reverted.
- To recover: inspect the edit, move it aside (or commit it), then either restore the records to the harness state or abandon the run with `rm -rf .verify-evidence/.state` and restore by hand.
- Pre-#24 leftover state: a run left over from the pre-#24 harness has only `.verify-evidence/.state/started_clean` and no `records.sha256`, so `cleanup` prints `no drive state` and will not restore its records. Inspect `git diff benchmarks/records` first, then recover manually with `git restore benchmarks/records benchmarks/THRML_SPIKES_RESULTS.md && rm -rf .verify-evidence/.state`.

### Bend

The oracle journey needs unsga3-bend's `ab/igd_vs_pymoo.py`. It never uses a shared checkout implicitly:
- If `UNSGA3_BEND_ROOT` is set, that checkout is used read-only (never fetched, checked out, or switched).
- Otherwise `drive oracle` clones `https://github.com/AppSprout-dev/unsga3-bend.git` into a private dir, `VERIFY_BEND_DIR` (default `/tmp/unsga3-bend-<sha12>`), and checks out the pinned `VERIFY_BEND_SHA` (default `d68ae5ea3764bc49998b5b79f8397b07b42d4958`, the commit that reproduced the committed oracle IGDs). The clone is made in a temp dir and renamed into place, so concurrent runs cannot half-share it. An existing dir at any other SHA is refused rather than switched.
- The path and SHA used go to `oracle_bend.txt` in the evidence dir. Bump the pin only together with re-proving the oracle numbers in `features/oracle-columns.md`.

Isolation: two runs in the same checkout collide on `benchmarks/records/runs.jsonl`, `demos/_out/`, the tracked front CSVs, and the spikes JSON/markdown. Use a separate clone or `git worktree` per concurrent run (on the shared box, create it under the `shared-box-lock` rules). JAX on CPU is process-local, so parallel clones are fine.

## Evidence

Default location: `.verify-evidence/<UTC stamp>/` in the repo (gitignored), or `VERIFY_EVIDENCE=/abs/path`. Contents: `<step>.log` transcripts, `SUMMARY.txt`, `demos_out/` (summary JSON, `.npy`/`.npz` fronts), `demos_runs_jsonl.numstat`, `classical_*_s1.md`, `classical_diff.txt`, `oracle_*_s1.md`, `oracle_runs.jsonl`, `oracle_fronts/`, `records/`, `deep/`, `spikes/`.

Proof standards:
- Drive the CLIs a user runs, not internal functions. Pytest is CI parity, not a substitute for a journey.
- Prove the action and the end state: the printed metrics **and** the files the CLI writes (front `.npz`/CSV, JSONL rows, report markdown).
- Side effects are part of the proof: demos default to `demos/_out/` (leaving tracked `runs.jsonl` untouched unless `--append-log` is passed), classical reproduces committed fronts byte for byte, oracle scores seed 1 into `$EVID/oracle_fronts/` matching the post-Hastings seed-1 `igd=` values while keeping historical pre-fix CSVs intact, and spikes rewrite tracked JSON/markdown whose search metrics must match the committed rows.
- No mocks. THRML, Torx, and pymoo run for real on CPU. The only external boundary is unsga3-bend's IGD script, run as-is from the pinned private clone (or an explicit `UNSGA3_BEND_ROOT`).
- Report the date, SHA, Python/JAX/THRML versions (from doctor), and each step's `rc`.

## Cleanup

```bash
$V cleanup    # re-check the snapshot, git checkout the tracked record paths, remove demos/_out, drop .verify-evidence/.state
```

It only restores paths when this harness's `drive` started from a clean records state, and never deletes the evidence dir; it lists what it kept. There are no background processes to kill.

## Harness self-test

```bash
.cursor/skills/verify-unsga3-extropic/scripts/test_verify.sh   # ~1 min; prints PASS/FAIL lines, ends ALL PASS
```

It works in a throwaway clone under `$TMPDIR` with a private Bend dir. It checks three things. First, that a hand edit or a stray untracked file between drives makes both the next drive and cleanup refuse, with the edit left in place. Second, that `records_validate` passes when the evidence path contains `'`, `"` and a space. Third, that `drive oracle` with no `UNSGA3_BEND_ROOT` uses the private clone at the pinned SHA, leaves `/workspace/unsga3-bend` untouched, and refuses a clone that is off the pin. Run it after any edit to `verify.sh`.

## Feature map

[features/README.md](features/README.md) is the maintained index. Keep it honest with `/maintain-verification-skill` when CLIs, flags, or outputs change.
