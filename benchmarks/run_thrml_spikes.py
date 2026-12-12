#!/usr/bin/env python3
"""Pre-registered 5-seed iso-budget THRML-native spikes (adaptive sweep & parallel tempering).

Runs:
1. WeightSweepLoop (uniform) vs AdaptiveWeightSweepLoop (2-stage simplex gap infill)
   on frustrated GridIsingProblem(4x4) and GridIsingProblem(6x6) at identical eval_budget.
2. ThrmlIsingBackend (sequential anneal) vs ParallelTemperingIsingBackend (replica exchange)
   on strongly frustrated 4-color diagonal GridIsingProblem(4x4) and (6x6) at identical
   eval_budget and identical total Gibbs updates per replica.

Writes ``benchmarks/records/thrml_spikes.json`` and ``benchmarks/THRML_SPIKES_RESULTS.md``.
Does not modify ``benchmarks/records/runs.jsonl``.
"""

from __future__ import annotations

import json
import os
import sys
import time
from dataclasses import asdict
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import numpy as np  # noqa: E402

from unsga3_extropic.adaptive_loop import AdaptiveWeightSweepLoop  # noqa: E402
from unsga3_extropic.archive import hypervolume_2d, nondominated_mask  # noqa: E402
from unsga3_extropic.fidelity import coverage, generational_distance  # noqa: E402
from unsga3_extropic.loop import AnnealConfig, WeightSweepLoop  # noqa: E402
from unsga3_extropic.problems import GridIsingProblem  # noqa: E402
from unsga3_extropic.results import current_git_sha  # noqa: E402
from unsga3_extropic.tempering import ParallelTemperingIsingBackend  # noqa: E402

SEEDS = (7, 11, 19, 23, 29)
OUT_JSON = ROOT / "benchmarks" / "records" / "thrml_spikes.json"
OUT_MD = ROOT / "benchmarks" / "THRML_SPIKES_RESULTS.md"


def _run_spike1() -> dict:
    anneal = AnnealConfig(
        betas=(0.25, 0.5, 1.0, 2.0, 4.0, 8.0),
        n_warmup=24,
        n_samples=24,
        steps_per_sample=2,
    )
    n_weights = 9
    expected_evals = n_weights * len(anneal.betas) * anneal.n_samples
    probs = {
        "grid_4x4": GridIsingProblem(rows=4, cols=4, frustration=0.35, seed=0),
        "grid_6x6": GridIsingProblem(rows=6, cols=6, frustration=0.35, seed=1),
    }
    rows: list[dict] = []
    fronts: dict[tuple[str, str, int], np.ndarray] = {}
    exact_fronts: dict[str, np.ndarray] = {}
    for pname, prob in probs.items():
        if prob.n_spins <= 16:
            _, exact_fronts[pname] = prob.enumerate_front()
        backend = prob.make_backend()
        for seed in SEEDS:
            for variant in ("uniform", "adaptive"):
                t0 = time.perf_counter()
                if variant == "uniform":
                    res = WeightSweepLoop(
                        backend=backend,
                        n_weights=n_weights,
                        n_obj=2,
                        anneal=anneal,
                        seed=seed,
                    ).run()
                else:
                    res = AdaptiveWeightSweepLoop(
                        backend=backend,
                        n_weights=n_weights,
                        n_obj=2,
                        anneal=anneal,
                        seed=seed,
                        stage1_fraction=0.5,
                    ).run()
                elapsed = time.perf_counter() - t0
                assert res.total_evals == expected_evals
                _, front = res.archive.nondominated()
                fronts[(pname, variant, seed)] = front
                rows.append(
                    {
                        "problem": pname,
                        "variant": variant,
                        "seed": seed,
                        "eval_budget": res.total_evals,
                        "nd_count": int(len(front)),
                        "wall_s": round(elapsed, 4),
                    }
                )

    for pname in probs:
        if pname in exact_fronts:
            ref = tuple(float(v) for v in (np.max(exact_fronts[pname], axis=0) + 1.0))
        else:
            pooled = np.vstack([f for (pn, _, _), f in fronts.items() if pn == pname and len(f) > 0])
            ref = tuple(float(v) for v in (np.max(pooled, axis=0) + 1.0))
        for r in rows:
            if r["problem"] != pname:
                continue
            front = fronts[(pname, r["variant"], r["seed"])]
            r["hv_ref"] = list(ref)
            r["hypervolume_2d"] = float(hypervolume_2d(front, ref))
            if pname in exact_fronts:
                r["generational_distance"] = float(generational_distance(front, exact_fronts[pname]))
                r["coverage"] = float(coverage(front, exact_fronts[pname]))
            else:
                r["generational_distance"] = None
                r["coverage"] = None
    return {
        "n_weights": n_weights,
        "anneal": asdict(anneal),
        "expected_eval_budget": expected_evals,
        "rows": rows,
    }


def _run_spike2() -> dict:
    anneal = AnnealConfig(
        betas=(0.15, 0.35, 0.8, 1.8, 4.0, 8.0),
        n_warmup=24,
        n_samples=24,
        steps_per_sample=2,
    )
    n_weights = 7
    expected_evals = n_weights * len(anneal.betas) * anneal.n_samples
    probs = {
        "diag_4x4": GridIsingProblem(rows=4, cols=4, diagonals=True, frustration=0.5, seed=2),
        "diag_6x6": GridIsingProblem(rows=6, cols=6, diagonals=True, frustration=0.5, seed=3),
    }
    rows: list[dict] = []
    fronts: dict[tuple[str, str, int], np.ndarray] = {}
    exact_fronts: dict[str, np.ndarray] = {}
    for pname, prob in probs.items():
        if prob.n_spins <= 16:
            _, exact_fronts[pname] = prob.enumerate_front()
        seq_backend = prob.make_backend()
        pt_backend = ParallelTemperingIsingBackend(
            n_spins=prob.n_spins,
            build_ising=prob.build_ising,
            objective_fn=prob.objectives_from_spins,
            coloring=prob.coloring(),
            swap_interval=1,
        )
        for seed in SEEDS:
            for variant, backend in (("sequential", seq_backend), ("tempering", pt_backend)):
                t0 = time.perf_counter()
                res = WeightSweepLoop(
                    backend=backend,
                    n_weights=n_weights,
                    n_obj=2,
                    anneal=anneal,
                    seed=seed,
                ).run()
                elapsed = time.perf_counter() - t0
                assert res.total_evals == expected_evals
                _, front = res.archive.nondominated()
                fronts[(pname, variant, seed)] = front
                swap_rate = (
                    float(pt_backend.last_swap_acceptance_rate)
                    if variant == "tempering"
                    else None
                )
                rows.append(
                    {
                        "problem": pname,
                        "variant": variant,
                        "seed": seed,
                        "eval_budget": res.total_evals,
                        "nd_count": int(len(front)),
                        "swap_accept_rate": swap_rate,
                        "wall_s": round(elapsed, 4),
                    }
                )

    for pname in probs:
        if pname in exact_fronts:
            ref = tuple(float(v) for v in (np.max(exact_fronts[pname], axis=0) + 1.0))
        else:
            pooled = np.vstack([f for (pn, _, _), f in fronts.items() if pn == pname and len(f) > 0])
            ref = tuple(float(v) for v in (np.max(pooled, axis=0) + 1.0))
        for r in rows:
            if r["problem"] != pname:
                continue
            front = fronts[(pname, r["variant"], r["seed"])]
            r["hv_ref"] = list(ref)
            r["hypervolume_2d"] = float(hypervolume_2d(front, ref))
            if pname in exact_fronts:
                r["generational_distance"] = float(generational_distance(front, exact_fronts[pname]))
                r["coverage"] = float(coverage(front, exact_fronts[pname]))
            else:
                r["generational_distance"] = None
                r["coverage"] = None
    return {
        "n_weights": n_weights,
        "anneal": asdict(anneal),
        "expected_eval_budget": expected_evals,
        "rows": rows,
    }


def _agg(rows: list[dict], pname: str, variant: str, key: str) -> tuple[float, float] | None:
    vals = [r[key] for r in rows if r["problem"] == pname and r["variant"] == variant and r[key] is not None]
    if not vals:
        return None
    arr = np.asarray(vals, dtype=np.float64)
    return float(arr.mean()), float(np.median(arr))


def _render_md(data: dict) -> str:
    lines = [
        "# THRML-Native Spikes Results (Pre-Registered Iso-Budget A/B)",
        "",
        f"Git SHA: `{data['git_sha']}`, JAX CPU, seeds `{list(SEEDS)}`.",
        "",
        "Every comparison runs at strictly identical `eval_budget` (`n_weights * len(betas) * n_samples`) and identical total Gibbs updates per chain.",
        "",
    ]
    for title, key, pairs in (
        ("Spike 1 — Uniform `WeightSweepLoop` vs Two-Stage `AdaptiveWeightSweepLoop`", "spike1_adaptive", ("uniform", "adaptive")),
        ("Spike 2 — Sequential Anneal `ThrmlIsingBackend` vs `ParallelTemperingIsingBackend`", "spike2_tempering", ("sequential", "tempering")),
    ):
        s = data[key]
        lines.extend([
            f"## {title}",
            "",
            f"- `eval_budget`: **{s['expected_eval_budget']}** (`n_weights={s['n_weights']}`, `betas={s['anneal']['betas']}`, `n_warmup={s['anneal']['n_warmup']}`, `n_samples={s['anneal']['n_samples']}`, `steps_per_sample={s['anneal']['steps_per_sample']}`)",
            "",
            "| Problem | Variant | Mean HV (higher better) | Median HV | Mean GD (lower better) | Mean Coverage | Mean ND | Mean wall s |",
            "|---|---|---:|---:|---:|---:|---:|---:|",
        ])
        problems = sorted({r["problem"] for r in s["rows"]})
        for pname in problems:
            for v in pairs:
                hv = _agg(s["rows"], pname, v, "hypervolume_2d")
                gd = _agg(s["rows"], pname, v, "generational_distance")
                cov = _agg(s["rows"], pname, v, "coverage")
                nd = _agg(s["rows"], pname, v, "nd_count")
                ws = _agg(s["rows"], pname, v, "wall_s")
                gd_s = f"{gd[0]:.4f}" if gd else "N/A"
                cov_s = f"{cov[0]:.4f}" if cov else "N/A"
                lines.append(
                    f"| `{pname}` | `{v}` | {hv[0]:.4f} | {hv[1]:.4f} | {gd_s} | {cov_s} | {nd[0]:.1f} | {ws[0]:.2f} |"
                )
        lines.extend([
            "",
            "### Per-seed rows",
            "",
            "| Problem | Seed | Variant | Eval budget | ND | HV | GD | Coverage | Wall s |",
            "|---|---:|---|---:|---:|---:|---:|---:|---:|",
        ])
        for r in s["rows"]:
            gd_s = f"{r['generational_distance']:.4f}" if r["generational_distance"] is not None else "N/A"
            cov_s = f"{r['coverage']:.4f}" if r["coverage"] is not None else "N/A"
            lines.append(
                f"| `{r['problem']}` | {r['seed']} | `{r['variant']}` | {r['eval_budget']} | {r['nd_count']} | {r['hypervolume_2d']:.4f} | {gd_s} | {cov_s} | {r['wall_s']:.2f} |"
            )
        lines.append("")
    return "\n".join(lines)


def main() -> int:
    _ = nondominated_mask
    s1 = _run_spike1()
    s2 = _run_spike2()
    payload = {
        "git_sha": current_git_sha(),
        "seeds": list(SEEDS),
        "spike1_adaptive": s1,
        "spike2_tempering": s2,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    md = _render_md(payload)
    OUT_MD.write_text(md, encoding="utf-8")
    print(md)
    print(f"wrote {OUT_JSON} and {OUT_MD}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
