#!/usr/bin/env python3
"""Time Extropic non-dominated ranking on bench-kit nds/v1 inputs.

Follows PROTOCOL.md: load the stored fixture, warm up 3 untimed runs, collect
at least 12 timed runs, report median/min/max/IQR in nanoseconds. Writes one
results JSON matching the kit schema. Does not invent timings.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import socket
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

_REPO = Path(__file__).resolve().parents[2]
_SRC = _REPO / "src"
for _path in (str(_REPO), str(_SRC)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from unsga3_extropic.archive import nondominated_mask  # noqa: E402

from benchmarks.bench_kit.adapter import (  # noqa: E402
    KIT_COMMIT,
    KIT_ENV,
    KIT_TAG,
    KitError,
    available_mask_backends,
    evaluate_kit,
    kit_root_from_env,
    parse_fixture,
    verify_kit_root,
)

BENCH_STEMS = ("bench_m3_n100", "bench_m3_n1000", "bench_m3_n5000")
WARMUP = 3
MIN_RUNS = 12
REFERENCE_MACHINE = "DESKTOP-ELN7SGD"


def _cpu_model() -> str:
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        for line in cpuinfo.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.lower().startswith("model name"):
                return line.split(":", 1)[1].strip()
    name = platform.processor() or platform.machine()
    return name or "unknown"


def _ram() -> str:
    meminfo = Path("/proc/meminfo")
    if meminfo.is_file():
        for line in meminfo.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith("MemTotal:"):
                return line.split(":", 1)[1].strip()
    return "unknown"


def _os_name() -> str:
    release = Path("/etc/os-release")
    if release.is_file():
        data = {}
        for line in release.read_text(encoding="utf-8", errors="replace").splitlines():
            if "=" in line:
                key, value = line.split("=", 1)
                data[key] = value.strip().strip('"')
        pretty = data.get("PRETTY_NAME")
        if pretty:
            return pretty
    return platform.platform() or "unknown"


def machine_record() -> dict:
    hostname = socket.gethostname() or platform.node() or "unknown"
    cores = os.cpu_count()
    cpu = (
        f"{_cpu_model()}; hostname={hostname}; "
        f"this run is not the reference machine {REFERENCE_MACHINE}"
    )
    return {
        "cpu": cpu,
        "cores": int(cores) if cores else "unknown",
        "ram": _ram(),
        "os": _os_name(),
    }


def port_sha() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=_REPO,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    sha = out.strip().lower()
    if len(sha) == 40 and all(c in "0123456789abcdef" for c in sha):
        return sha
    return "unknown"


def toolchain_record(backend: str) -> dict[str, str]:
    record = {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "backend": backend,
        "kit_commit": KIT_COMMIT,
    }
    try:
        import numba
    except ImportError:
        record["numba"] = "absent"
    else:
        record["numba"] = str(numba.__version__)
    return record


def _as_number(value: float) -> int | float:
    if float(value).is_integer():
        return int(value)
    return float(value)


def time_backend(objs: np.ndarray, backend: str, runs: int) -> dict:
    for _ in range(WARMUP):
        nondominated_mask(objs, backend=backend)
    samples: list[int] = []
    for _ in range(runs):
        start = time.perf_counter_ns()
        nondominated_mask(objs, backend=backend)
        samples.append(time.perf_counter_ns() - start)
    arr = np.asarray(samples, dtype=np.float64)
    return {
        "runs": runs,
        "median_ns": _as_number(float(np.median(arr))),
        "min_ns": int(arr.min()),
        "max_ns": int(arr.max()),
        "p25_ns": _as_number(float(np.percentile(arr, 25))),
        "p75_ns": _as_number(float(np.percentile(arr, 75))),
        "limiter": "cpu",
    }


def load_bench(kit_root: Path, stem: str) -> np.ndarray:
    path = kit_root / "nds" / "v1" / "bench" / f"{stem}.nds"
    if not path.is_file():
        raise KitError(f"missing bench fixture {path}")
    _n, _m, objs, _cv = parse_fixture(path)
    return objs


def build_results(
    kit_root: Path,
    *,
    backends: list[str],
    stems: tuple[str, ...],
    runs: int,
) -> dict:
    verify_kit_root(kit_root)
    sha = port_sha()
    if sha == "unknown":
        raise KitError("port_sha is unknown; results schema requires a 40-character git SHA")
    parity = evaluate_kit(kit_root)
    cells = []
    for backend in backends:
        for stem in stems:
            objs = load_bench(kit_root, stem)
            timed = time_backend(objs, backend, runs)
            fixture = stem if len(backends) == 1 else f"{stem}:{backend}"
            cells.append({"fixture": fixture, **timed})
    backend_label = backends[0] if len(backends) == 1 else ",".join(backends)
    toolchain = toolchain_record(backend_label)
    subset = parity["feasible_subset"]
    skipped = ",".join(subset["skipped_no_feasible"]) or "none"
    excluded = ",".join(subset["excluded_nan"]) or "none"
    toolchain["notes"] = (
        "feasible-subset parity on declared constraint-violation cases: "
        f"checked={subset['checked']} matched={subset['matched']} "
        f"skipped_no_feasible={skipped} excluded_nan={excluded}"
    )
    return {
        "port": "unsga3-extropic",
        "port_sha": sha,
        "kit_tag": KIT_TAG,
        "machine": machine_record(),
        "toolchain": toolchain,
        "cells": cells,
        "parity": {
            "cases": parity["cases"],
            "match": parity["match"],
            "mismatch": parity["mismatch"],
            "pending": parity["pending"],
            "exceptions": parity["exceptions"],
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kit", type=Path, default=None, help=f"kit checkout (default: ${KIT_ENV})")
    parser.add_argument(
        "--backend",
        action="append",
        dest="backends",
        help="mask backend to time; repeat to time several. Default: every backend available here",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="time only bench_m3_n100 (still warmup 3 and 12 timed runs)",
    )
    parser.add_argument("--runs", type=int, default=MIN_RUNS, help="timed runs per cell (>= 12)")
    parser.add_argument("--out", type=Path, required=True, help="results JSON path")
    args = parser.parse_args(argv)
    if args.runs < MIN_RUNS:
        print(f"error: --runs must be >= {MIN_RUNS}", file=sys.stderr)
        return 1
    kit_root = args.kit if args.kit is not None else kit_root_from_env()
    if kit_root is None:
        print(f"error: pass --kit or set {KIT_ENV}", file=sys.stderr)
        return 1
    available = available_mask_backends()
    if args.backends:
        backends = []
        for name in args.backends:
            if name not in available:
                print(
                    f"error: backend {name!r} is not available here; have {available}",
                    file=sys.stderr,
                )
                return 1
            backends.append(name)
    else:
        backends = available
    stems = ("bench_m3_n100",) if args.smoke else BENCH_STEMS
    try:
        payload = build_results(kit_root, backends=backends, stems=stems, runs=args.runs)
    except KitError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {args.out}")
    print(
        f"machine hostname is in machine.cpu; reference machine is {REFERENCE_MACHINE}"
    )
    for cell in payload["cells"]:
        print(
            f"{cell['fixture']}: median_ns={cell['median_ns']} "
            f"min_ns={cell['min_ns']} max_ns={cell['max_ns']} "
            f"p25_ns={cell['p25_ns']} p75_ns={cell['p75_ns']} runs={cell['runs']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
