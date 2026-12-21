# Torx DFG

The optional Torx extra also builds a two-node binary directed factor graph `x0 -> x1` with `extro-torx` 0.0.3 `torx.DFG`, draws 4,096 samples, and checks the empirical joint against the exact distribution over `{00, 01, 10, 11}`. It is not a search front and is not wired into `WeightSweepLoop`.

## Sub-features

- `torx-dfg-demo` the demo prints empirical vs exact joints and `max_abs_error`, and exits non-zero when the error is not below `0.05`.
- `torx-dfg-pytest` `tests/test_torx_dfg.py` is marked `torx` and checks the same joint at seed 7.

## How to get to it (user POV)

- `pip install -e ".[dev,cpu,torx]"` (`extro-torx>=0.0.3`), then `python demos/run_torx_dfg.py`.
- `python -m pytest -q -m torx`.

## Driving it with verify.sh

Preconditions:

- Doctor shows `torx:` with a version (not `missing`).

- **Run it.** `$V drive torx`. Step `torx_dfg_demo` ends `rc=0`.
- **Joint.** `torx_dfg_demo.log` contains `n_samples=4096 seed=0` and a `max_abs_error=` line whose value is `< 0.05`. Exact joints are `00=0.5200`, `01=0.1300`, `10=0.0525`, `11=0.2975`.
- **No record.** The demo writes no files and does not touch `benchmarks/records/`.

## Gotchas

- The demo hard-codes `n_samples=4096` and `seed=0`. There are no CLI flags.
- `pytest -m torx` collects both the PSWAP test and the DFG test (`2 passed` when the extra is installed).
- A skip is not a pass. CI's `torx` job runs this demo after `run_torx_pswap.py`.
