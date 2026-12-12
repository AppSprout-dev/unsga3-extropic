"""Smoke demo for the optional extro-torx 0.0.3 ``torx.DFG`` chain sampler.

Optional; requires the ``torx`` extra (`pip install -e ".[dev,cpu,torx]"`).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from unsga3_extropic.torx_dfg import DFG_ABS_TOLERANCE, TorxDfgChainSampler  # noqa: E402


def main() -> int:
    sampler = TorxDfgChainSampler()
    res = sampler.sample(n_samples=4096, seed=0)
    print(f"n_samples={res.n_samples} seed={res.seed}")
    for state in ("00", "01", "10", "11"):
        print(
            f"state={state} empirical={res.empirical_joint[state]:.4f} "
            f"exact={res.exact_joint[state]:.4f}"
        )
    print(f"max_abs_error={res.max_abs_error:.6f}")
    assert res.max_abs_error < DFG_ABS_TOLERANCE, (
        f"empirical joint drifted from exact DFG joint: {res.max_abs_error}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
