#!/usr/bin/env python3
"""Run bench-kit nds/v1 parity against this Extropic port.

Requires a checkout of AppSprout-dev/unsga3-bench-kit at tag bench-kit-v1.1.
Set UNSGA3_BENCH_KIT or pass --kit.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]
_SRC = _REPO / "src"
for _path in (str(_REPO), str(_SRC)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from benchmarks.bench_kit.adapter import (  # noqa: E402
    KIT_ENV,
    KitError,
    evaluate_kit,
    kit_root_from_env,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--kit",
        type=Path,
        default=None,
        help=f"kit checkout (default: ${KIT_ENV})",
    )
    parser.add_argument(
        "--require-cases",
        type=int,
        default=148,
        help="fail unless this many cases ran (default: 148)",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="optional path for the parity summary JSON",
    )
    args = parser.parse_args(argv)
    kit_root = args.kit if args.kit is not None else kit_root_from_env()
    if kit_root is None:
        print(f"error: pass --kit or set {KIT_ENV}", file=sys.stderr)
        return 1
    try:
        summary = evaluate_kit(kit_root)
    except KitError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    if summary["cases"] == 0:
        print("error: 0 cases ran", file=sys.stderr)
        return 1
    if summary["cases"] != args.require_cases:
        print(
            f"error: {summary['cases']} cases ran, expected {args.require_cases}",
            file=sys.stderr,
        )
        return 1
    print(
        "parity: "
        f"cases={summary['cases']} match={summary['match']} "
        f"mismatch={summary['mismatch']} pending={summary['pending']} "
        f"exceptions={len(summary['exceptions'])} "
        f"ordered_front_matches={summary['ordered_front_matches']} "
        f"rank_matches={summary['rank_matches']} "
        f"backends={','.join(summary['backends'])}"
    )
    for backend, count in summary["front0_matches"].items():
        print(f"front0_golden_matches: {backend}={count}/{summary['cases']}")
    subset = summary["feasible_subset"]
    skipped = ",".join(subset["skipped_no_feasible"]) or "-"
    excluded = ",".join(subset["excluded_nan"]) or "-"
    print(
        "feasible_subset: "
        f"checked={subset['checked']} matched={subset['matched']} "
        f"skipped_no_feasible={skipped} excluded_nan={excluded}"
    )
    for item in summary["exceptions"]:
        print(f"exception: {item['case']}: {item['reason']}")
    if args.json_out is not None:
        payload = {
            "cases": summary["cases"],
            "match": summary["match"],
            "mismatch": summary["mismatch"],
            "pending": summary["pending"],
            "exceptions": summary["exceptions"],
            "backends": summary["backends"],
        }
        args.json_out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
