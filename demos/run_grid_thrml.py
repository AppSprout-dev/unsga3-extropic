#!/usr/bin/env python3
"""2-D lattice Ising and Potts sweeps sampled with THRML (sparse degree <= 16).

From a checkout, after ``pip install -e ".[dev,cpu]"``::

    python demos/run_grid_thrml.py
    python demos/run_grid_thrml.py --smoke

``--smoke`` runs small 3x3 / 2x3 grids with fewer weights and samples (CI).
No flag uses 4x4 Ising (2-color and 4-color diagonal) plus 3x3 Potts. Does not
append to tracked ``benchmarks/records/runs.jsonl`` unless ``--append-log``.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import numpy as np  # noqa: E402

from unsga3_extropic import __version__  # noqa: E402
from unsga3_extropic.fidelity import compare_fronts  # noqa: E402
from unsga3_extropic.loop import AnnealConfig, WeightSweepLoop  # noqa: E402
from unsga3_extropic.problems import GridIsingProblem, GridPottsProblem  # noqa: E402
from unsga3_extropic.results import current_git_sha  # noqa: E402


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="2-D grid Ising (2/4-color) and Potts sweeps via THRML."
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Small CI budget (fewer weights, betas, and samples).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    out_dir = ROOT / "demos" / "_out"
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.smoke:
        ising_nn = GridIsingProblem(rows=3, cols=3, diagonals=False, seed=0)
        ising_diag = GridIsingProblem(rows=3, cols=3, diagonals=True, seed=1)
        potts = GridPottsProblem(rows=2, cols=3, n_categories=3, seed=2)
        n_weights = 3
        anneal = AnnealConfig(
            betas=(0.5, 2.0),
            n_warmup=6,
            n_samples=8,
            steps_per_sample=1,
        )
    else:
        ising_nn = GridIsingProblem(rows=4, cols=4, diagonals=False, seed=0)
        ising_diag = GridIsingProblem(rows=4, cols=4, diagonals=True, seed=1)
        potts = GridPottsProblem(rows=3, cols=3, n_categories=3, seed=2)
        n_weights = 7
        anneal = AnnealConfig(
            betas=(0.25, 0.5, 1.0, 2.0, 4.0),
            n_warmup=24,
            n_samples=24,
            steps_per_sample=2,
        )

    runs = [
        ("grid_ising_2color", ising_nn, ising_nn.make_backend()),
        ("grid_ising_4color_diag", ising_diag, ising_diag.make_backend()),
        ("grid_potts_2color", potts, potts.make_backend()),
    ]
    summaries: list[dict] = []
    for name, prob, backend in runs:
        t0 = time.perf_counter()
        loop = WeightSweepLoop(
            backend=backend,
            n_weights=n_weights,
            n_obj=2,
            anneal=anneal,
            seed=7,
        )
        res = loop.run()
        elapsed = time.perf_counter() - t0
        front = res.archive.nondominated()[1]
        metrics = {
            "nd_count": int(len(front)),
            "hypervolume_2d": None,
            "hv_ref": None,
            "generational_distance": None,
            "coverage": None,
        }
        try:
            _, ref_front = prob.enumerate_front()
            metrics = compare_fronts(front, ref_front)
        except ValueError:
            pass
        rec = {
            "name": name,
            "version": __version__,
            "git_sha": current_git_sha(),
            "profile": "smoke" if args.smoke else "default",
            "n_colors": len(prob.coloring()),
            "max_degree": prob.max_degree,
            "eval_budget": int(res.total_evals),
            "elapsed_s": round(elapsed, 3),
            "metrics": metrics,
        }
        np.save(out_dir / f"{name}_front.npy", front)
        summaries.append(rec)

    payload = {"runs": summaries}
    (out_dir / "grid_summary.json").write_text(json.dumps(payload, indent=2))
    print("=== unsga3-extropic grid THRML demo ===")
    for item in summaries:
        print(
            f"  {item['name']}: colors={item['n_colors']} deg<={item['max_degree']} "
            f"evals={item['eval_budget']} nd={item['metrics']['nd_count']} "
            f"gd={item['metrics']['generational_distance']}"
        )
    print(f"  wrote {out_dir / 'grid_summary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
