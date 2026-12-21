# Oracle columns

Two benchmark CLIs score continuous ZDT1 (n=30), ZDT2 (n=30), and DTLZ2 (M=3, k=10) at the Bend ORACLE-MULTISEED budgets: a classical NumPy U-NSGA-III (SBX + polynomial mutation) with in-repo IGD, and a NumPy ExactEw weight sweep whose IGD comes only from unsga3-bend's `ab/igd_vs_pymoo.py`. Both write front CSVs plus `igd=` sidecars and a markdown table.

## Sub-features

- `classical-run` one problem/seed reproduces the committed front CSV and `igd=` sidecar under `records/classical_unsga3/`.
- `classical-report` `--report` writes a (partial) results table.
- `oracle-run` one problem/seed reproduces the committed `records/oracle_fronts/` CSV and `igd=` value via Bend's script.
- `oracle-resume` a row already in `--log` with an `igd=` sidecar is resumed, not rerun.

## How to get to it (user POV)

- `python benchmarks/run_classical_unsga3.py [--problem zdt1|zdt2|dtlz2|all] [--seed N ...] [--out-dir DIR] [--front-dir DIR] [--report PATH]`
- `UNSGA3_BEND_ROOT=/path/to/unsga3-bend python benchmarks/run_oracle_continuous.py [--problems a,b] [--seeds 1-15] [--out-dir DIR] [--front-dir DIR] [--log PATH] [--report PATH]`

## Driving it with verify.sh

Preconditions:

- Doctor shows `pymoo:` with a version. `bend:` either names the pinned private clone, says one will be cloned (network needed), or names an explicit `UNSGA3_BEND_ROOT`.

- **Classical.** `$V drive classical`. Three `classical_*_s1` steps end `rc=0`; Seed-1 lines: `zdt1 seed 1: igd=0.05827076935009233 front_rows=52 evals=5200`, `zdt2 seed 1: igd=0.01703131322864674 front_rows=52 evals=13000`, `dtlz2 seed 1: igd=0.003679800984466357 front_rows=92 evals=13800`. `SUMMARY.txt` says `classical fronts byte-identical to committed`.
- **Oracle.** `$V drive oracle`. Three `oracle_*_s1` steps end `rc=0` into `$EVID/oracle_fronts/`; post-Hastings seed-1 lines: `scored zdt1 seed 1 igd=2.1161906786839424 pf_rows=500`, `scored zdt2 seed 1 igd=3.3122019968182106 pf_rows=500`, `scored dtlz2 seed 1 igd=0.2967574665609631 pf_rows=91`. `SUMMARY.txt` says `oracle seed-1 IGDs match post-Hastings ORACLE_RESULTS.md`.
- **Reports.** `classical_*_s1.md` and `oracle_*_s1.md` exist in evidence and are marked partial; the tracked `ORACLE_RESULTS.md` / `ORACLE_UNSGA3_RESULTS.md` are untouched.

## Gotchas

- Called directly without `UNSGA3_BEND_ROOT`, `run_oracle_continuous.py` falls back to `/workspace/unsga3-bend`, a shared box checkout on whatever branch another agent left it. Go through `$V drive oracle`, which always passes the pinned clone explicitly (`oracle_bend.txt` records which).
- Without pymoo, `run_oracle_continuous.py` raises an explicit error instructing `pip install pymoo` (`$V launch` installs it automatically).
- Both CLIs accept `--out-dir` / `--front-dir` / `--report` so ad-hoc runs do not need to modify tracked `benchmarks/records/` directories. `$V drive classical` still writes the tracked seed-1 fronts so the byte compare can run; cleanup restores them.
- Committed `benchmarks/records/oracle_fronts/*_seed*.igd.txt` sidecars use repo-relative `front=benchmarks/records/oracle_fronts/...` paths, and `score_csv` normalizes `front=` to repo-relative paths for files under the repo root.
- Pass `--log` to an evidence path for the oracle journey; with the default tracked log, already-logged seeds are resumed and nothing is re-measured.
- Full 15-seed runs take minutes and rewrite the tracked results tables; that is a benchmark refresh, not a verification.
- At `84b0538`, a live `$V drive classical` on NumPy 2.5.5 wrote different seed-1 fronts than the committed CSVs (`zdt1 igd=0.1112119251277958`, `zdt2 igd=0.06536346618829683`, `dtlz2 igd=0.006183844869567291`). `e76437e` changed duplicate repair and niching order in `classical/unsga3.py` and did not refresh `benchmarks/records/classical_unsga3/` or `ORACLE_UNSGA3_RESULTS.md`. Treat a byte mismatch as a product finding; do not rewrite the committed expected lines in this recipe to hide it.
