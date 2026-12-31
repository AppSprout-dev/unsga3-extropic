"""Bench-kit nds/v1 parity. Runs only when UNSGA3_BENCH_KIT is set."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.bench_kit.adapter import (  # noqa: E402
    DECLARED_EXCEPTION_CASES,
    EXPECTED_CASE_COUNT,
    KIT_ENV,
    REASON_CV,
    KitError,
    available_mask_backends,
    evaluate_kit,
    parse_fixture,
)
from unsga3_extropic.archive import nondominated_mask  # noqa: E402
from unsga3_extropic.classical.unsga3 import _fronts, _ranks  # noqa: E402

pytestmark = pytest.mark.bench_kit

_KIT = os.environ.get(KIT_ENV, "").strip()
if not _KIT:
    pytest.skip(f"{KIT_ENV} is not set", allow_module_level=True)

KIT_ROOT = Path(_KIT)


@pytest.fixture(scope="module")
def kit_summary():
    if not KIT_ROOT.is_dir():
        pytest.fail(f"{KIT_ENV}={KIT_ROOT} is not a directory")
    try:
        summary = evaluate_kit(KIT_ROOT)
    except KitError as exc:
        pytest.fail(str(exc))
    if summary["cases"] == 0:
        pytest.fail("0 cases ran")
    return summary


def test_declared_exception_cases_exist_in_the_kit():
    missing = [
        stem
        for stem in DECLARED_EXCEPTION_CASES
        if not (KIT_ROOT / "nds" / "v1" / "cases" / f"{stem}.nds").is_file()
    ]
    assert missing == [], f"declared exception case missing from the kit: {missing}"


def test_kit_has_148_cases(kit_summary):
    assert kit_summary["cases"] == EXPECTED_CASE_COUNT
    assert kit_summary["cases"] > 0


def test_front0_mask_and_full_ranks_on_every_available_backend(kit_summary):
    backends = available_mask_backends()
    assert backends[:2] == ["loop", "tiled"]
    assert kit_summary["backends"] == backends
    cases_dir = KIT_ROOT / "nds" / "v1" / "cases"
    ran = 0
    for path in sorted(cases_dir.glob("*.nds")):
        n, _m, objs, _cv = parse_fixture(path)
        fronts = _fronts(objs)
        ranks = _ranks(objs)
        expected = np.zeros(n, dtype=bool) if n == 0 else (ranks == 0)
        if n:
            rebuilt = np.empty(n, dtype=int)
            for rank, front in enumerate(fronts):
                rebuilt[np.asarray(front, dtype=int)] = rank
            assert np.array_equal(ranks, rebuilt), path.stem
            front0 = set(fronts[0]) if fronts else set()
            assert front0 == set(np.flatnonzero(expected).tolist()), path.stem
        for backend in backends:
            mask = nondominated_mask(objs, backend=backend)
            assert mask.dtype == bool
            assert np.array_equal(mask, expected), f"{path.stem} backend={backend}"
        ran += 1
    assert ran == EXPECTED_CASE_COUNT
    assert ran > 0


def test_csharp_golden_parity_declares_exceptions_and_rejects_undeclared(kit_summary):
    declared = set(DECLARED_EXCEPTION_CASES)
    observed = {item["case"] for item in kit_summary["exceptions"]}
    assert observed == declared
    for item in kit_summary["exceptions"]:
        assert item["reason"] == DECLARED_EXCEPTION_CASES[item["case"]]
    assert kit_summary["pending"] == 0
    assert kit_summary["mismatch"] == len(DECLARED_EXCEPTION_CASES)
    assert kit_summary["match"] + kit_summary["mismatch"] + kit_summary["pending"] == (
        kit_summary["cases"]
    )
    assert kit_summary["ordered_front_matches"] == kit_summary["match"]
    assert kit_summary["rank_matches"] >= kit_summary["match"]


def test_feasible_subset_parity_on_declared_constraint_cases(kit_summary):
    subset = kit_summary["feasible_subset"]
    cv_cases = {
        stem for stem, reason in DECLARED_EXCEPTION_CASES.items() if reason == REASON_CV
    }
    skipped = set(subset["skipped_no_feasible"])
    excluded = set(subset["excluded_nan"])
    assert subset["matched"] == subset["checked"]
    assert subset["checked"] + len(skipped) + len(excluded) == len(cv_cases)
    assert skipped.isdisjoint(excluded)
    assert skipped | excluded <= cv_cases
    assert "nan_objectives" not in skipped
    assert kit_summary["cases"] > 0
