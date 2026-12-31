"""Load bench-kit nds/v1 fixtures and compare Extropic ranking to kit goldens.

Fixture parsing follows nds/v1/FORMAT.md. Golden comparison follows PARITY.md
for bench-kit-v1.1: Extropic is ordered-front. This module does not import C#
or Bend code.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np

from unsga3_extropic.archive import nondominated_mask
from unsga3_extropic.classical.unsga3 import _fronts, _ranks
from unsga3_extropic.kernels.nondominated import cuda_available, jit_available

KIT_TAG = "bench-kit-v1.1"
KIT_COMMIT = "677b15b9d50d5a083277a5178518d5e4d932a285"
KIT_TAG_OBJECT = "0c254c9b2277511f79f639b8d47d5f7cbf3ada2b"
MANIFEST_SHA256 = "2fbc766514669a5d833c009947c3ee35c91bbd4f784635565b7f052b498bc191"
EXPECTED_CASE_COUNT = 148
KIT_ENV = "UNSGA3_BENCH_KIT"

# PARITY.md Extropic reasons, copied as the declared exception text.
REASON_SLACK = (
    "Dominance uses a `1e-12` slack. See `src/unsga3_extropic/archive.py` "
    "(`_ND_EPS = 1e-12`) and `src/unsga3_extropic/classical/unsga3.py` (`_fronts`)."
)
REASON_CV = (
    "Constraint violations are ignored. `_fronts` and `nondominated_mask` take "
    "objective rows only; they do not read the fixture's constraint-violation "
    "column. C# `CompareConstraintDominated` uses that column."
)
REASON_NAN = (
    "NaN handling differs from C#. C# `ComparePareto` orders a NaN coordinate "
    "strictly worse than any non-NaN value. Extropic uses IEEE comparisons "
    "(`<=` / `<` with the slack): a NaN comparison is false, so a NaN row does "
    "not dominate a finite row and a finite row does not dominate a NaN row. "
    "See `src/unsga3_extropic/kernels/nondominated.py`."
)

# Explicit case names that diverge from the v1.1 C# goldens for a documented
# Extropic reason. Exceptions are never inferred from fixture contents.
DECLARED_EXCEPTION_CASES: dict[str, str] = {
    "constraint_prefers_feasible": REASON_CV,
    "equal_cv": REASON_CV,
    "nan_cv": REASON_CV,
    "normalization_feasible_beats_infeasible": REASON_CV,
    "rand_m2_n1000_s1": REASON_CV,
    "rand_m2_n1000_s10": REASON_CV,
    "rand_m2_n1000_s11": REASON_CV,
    "rand_m2_n1000_s12": REASON_CV,
    "rand_m2_n1000_s13": REASON_CV,
    "rand_m2_n1000_s14": REASON_CV,
    "rand_m2_n1000_s15": REASON_CV,
    "rand_m2_n1000_s2": REASON_CV,
    "rand_m2_n1000_s3": REASON_CV,
    "rand_m2_n1000_s4": REASON_CV,
    "rand_m2_n1000_s5": REASON_CV,
    "rand_m2_n1000_s6": REASON_CV,
    "rand_m2_n1000_s7": REASON_CV,
    "rand_m2_n1000_s8": REASON_CV,
    "rand_m2_n1000_s9": REASON_CV,
    "rand_m2_n100_s1": REASON_CV,
    "rand_m2_n100_s10": REASON_CV,
    "rand_m2_n100_s11": REASON_CV,
    "rand_m2_n100_s12": REASON_CV,
    "rand_m2_n100_s13": REASON_CV,
    "rand_m2_n100_s14": REASON_CV,
    "rand_m2_n100_s15": REASON_CV,
    "rand_m2_n100_s2": REASON_CV,
    "rand_m2_n100_s3": REASON_CV,
    "rand_m2_n100_s4": REASON_CV,
    "rand_m2_n100_s5": REASON_CV,
    "rand_m2_n100_s6": REASON_CV,
    "rand_m2_n100_s7": REASON_CV,
    "rand_m2_n100_s8": REASON_CV,
    "rand_m2_n100_s9": REASON_CV,
    "rand_m2_n10_s10": REASON_CV,
    "rand_m2_n10_s11": REASON_CV,
    "rand_m2_n10_s12": REASON_CV,
    "rand_m2_n10_s14": REASON_CV,
    "rand_m2_n10_s15": REASON_CV,
    "rand_m2_n10_s2": REASON_CV,
    "rand_m2_n10_s3": REASON_CV,
    "rand_m2_n10_s4": REASON_CV,
    "rand_m2_n10_s5": REASON_CV,
    "rand_m2_n10_s6": REASON_CV,
    "rand_m2_n10_s7": REASON_CV,
    "rand_m2_n10_s8": REASON_CV,
    "rand_m2_n10_s9": REASON_CV,
    "rand_m3_n1000_s1": REASON_CV,
    "rand_m3_n1000_s10": REASON_CV,
    "rand_m3_n1000_s11": REASON_CV,
    "rand_m3_n1000_s12": REASON_CV,
    "rand_m3_n1000_s13": REASON_CV,
    "rand_m3_n1000_s14": REASON_CV,
    "rand_m3_n1000_s15": REASON_CV,
    "rand_m3_n1000_s2": REASON_CV,
    "rand_m3_n1000_s3": REASON_CV,
    "rand_m3_n1000_s4": REASON_CV,
    "rand_m3_n1000_s5": REASON_CV,
    "rand_m3_n1000_s6": REASON_CV,
    "rand_m3_n1000_s7": REASON_CV,
    "rand_m3_n1000_s8": REASON_CV,
    "rand_m3_n1000_s9": REASON_CV,
    "rand_m3_n100_s1": REASON_CV,
    "rand_m3_n100_s10": REASON_CV,
    "rand_m3_n100_s11": REASON_CV,
    "rand_m3_n100_s12": REASON_CV,
    "rand_m3_n100_s13": REASON_CV,
    "rand_m3_n100_s14": REASON_CV,
    "rand_m3_n100_s15": REASON_CV,
    "rand_m3_n100_s2": REASON_CV,
    "rand_m3_n100_s3": REASON_CV,
    "rand_m3_n100_s4": REASON_CV,
    "rand_m3_n100_s5": REASON_CV,
    "rand_m3_n100_s6": REASON_CV,
    "rand_m3_n100_s7": REASON_CV,
    "rand_m3_n100_s8": REASON_CV,
    "rand_m3_n100_s9": REASON_CV,
    "rand_m3_n10_s1": REASON_CV,
    "rand_m3_n10_s10": REASON_CV,
    "rand_m3_n10_s11": REASON_CV,
    "rand_m3_n10_s12": REASON_CV,
    "rand_m3_n10_s13": REASON_CV,
    "rand_m3_n10_s14": REASON_CV,
    "rand_m3_n10_s15": REASON_CV,
    "rand_m3_n10_s2": REASON_CV,
    "rand_m3_n10_s3": REASON_CV,
    "rand_m3_n10_s4": REASON_CV,
    "rand_m3_n10_s5": REASON_CV,
    "rand_m3_n10_s7": REASON_CV,
    "rand_m3_n10_s8": REASON_CV,
    "rand_m3_n10_s9": REASON_CV,
    "rand_m5_n1000_s1": REASON_CV,
    "rand_m5_n1000_s10": REASON_CV,
    "rand_m5_n1000_s11": REASON_CV,
    "rand_m5_n1000_s12": REASON_CV,
    "rand_m5_n1000_s13": REASON_CV,
    "rand_m5_n1000_s14": REASON_CV,
    "rand_m5_n1000_s15": REASON_CV,
    "rand_m5_n1000_s2": REASON_CV,
    "rand_m5_n1000_s3": REASON_CV,
    "rand_m5_n1000_s4": REASON_CV,
    "rand_m5_n1000_s5": REASON_CV,
    "rand_m5_n1000_s6": REASON_CV,
    "rand_m5_n1000_s7": REASON_CV,
    "rand_m5_n1000_s8": REASON_CV,
    "rand_m5_n1000_s9": REASON_CV,
    "rand_m5_n100_s1": REASON_CV,
    "rand_m5_n100_s10": REASON_CV,
    "rand_m5_n100_s11": REASON_CV,
    "rand_m5_n100_s12": REASON_CV,
    "rand_m5_n100_s13": REASON_CV,
    "rand_m5_n100_s14": REASON_CV,
    "rand_m5_n100_s15": REASON_CV,
    "rand_m5_n100_s2": REASON_CV,
    "rand_m5_n100_s3": REASON_CV,
    "rand_m5_n100_s4": REASON_CV,
    "rand_m5_n100_s5": REASON_CV,
    "rand_m5_n100_s6": REASON_CV,
    "rand_m5_n100_s7": REASON_CV,
    "rand_m5_n100_s8": REASON_CV,
    "rand_m5_n100_s9": REASON_CV,
    "rand_m5_n10_s1": REASON_CV,
    "rand_m5_n10_s10": REASON_CV,
    "rand_m5_n10_s11": REASON_CV,
    "rand_m5_n10_s12": REASON_CV,
    "rand_m5_n10_s13": REASON_CV,
    "rand_m5_n10_s14": REASON_CV,
    "rand_m5_n10_s15": REASON_CV,
    "rand_m5_n10_s2": REASON_CV,
    "rand_m5_n10_s3": REASON_CV,
    "rand_m5_n10_s4": REASON_CV,
    "rand_m5_n10_s5": REASON_CV,
    "rand_m5_n10_s6": REASON_CV,
    "rand_m5_n10_s7": REASON_CV,
    "rand_m5_n10_s8": REASON_CV,
    "rand_m5_n10_s9": REASON_CV,
    "nan_objectives": REASON_NAN,
}

SPECIAL_FLOATS = {
    "nan": math.nan,
    "NaN": math.nan,
    "inf": math.inf,
    "+inf": math.inf,
    "Infinity": math.inf,
    "+Infinity": math.inf,
    "-inf": -math.inf,
    "-Infinity": -math.inf,
}

ALWAYS_BACKENDS = ("loop", "tiled")


class KitError(Exception):
    """Fail-closed kit or parity error."""


def kit_root_from_env() -> Path | None:
    raw = os.environ.get(KIT_ENV, "").strip()
    if not raw:
        return None
    return Path(raw)


def parse_float_token(token: str, where: str) -> float:
    if token in SPECIAL_FLOATS:
        return SPECIAL_FLOATS[token]
    try:
        return float(token)
    except ValueError as exc:
        raise KitError(f"{where}: invalid float token {token!r}") from exc


def parse_fixture(path: Path) -> tuple[int, int, np.ndarray, np.ndarray]:
    """Return (n, m, objectives, constraint_violation) from an nds-fixture v1 file."""
    try:
        text = path.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        raise KitError(f"{path}: not UTF-8") from exc
    data_lines: list[str] = []
    for raw in text.splitlines():
        stripped = raw.strip()
        if not stripped or stripped.startswith("#"):
            continue
        data_lines.append(stripped)
    if len(data_lines) < 2:
        raise KitError(f"{path}: missing n/m header")
    n_parts = data_lines[0].split()
    m_parts = data_lines[1].split()
    if len(n_parts) != 2 or n_parts[0] != "n":
        raise KitError(f"{path}: first data line must be 'n <N>'")
    if len(m_parts) != 2 or m_parts[0] != "m":
        raise KitError(f"{path}: second data line must be 'm <M>'")
    try:
        n = int(n_parts[1], 10)
        m = int(m_parts[1], 10)
    except ValueError as exc:
        raise KitError(f"{path}: N and M must be decimal integers") from exc
    if n < 0 or m < 0:
        raise KitError(f"{path}: N and M must be >= 0")
    point_lines = data_lines[2:]
    if len(point_lines) != n:
        raise KitError(f"{path}: expected {n} point lines, found {len(point_lines)}")
    objs = np.empty((n, m), dtype=np.float64)
    cv = np.empty(n, dtype=np.float64)
    for index, line in enumerate(point_lines):
        tokens = line.split()
        if len(tokens) != m + 1:
            raise KitError(
                f"{path}: point {index} has {len(tokens)} tokens, expected {m + 1}"
            )
        where = f"{path} point {index}"
        values = [parse_float_token(token, where) for token in tokens]
        if m:
            objs[index, :] = values[:m]
        cv[index] = values[m]
    return n, m, objs, cv


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_kit_root(kit_root: Path) -> None:
    if not kit_root.is_dir():
        raise KitError(f"kit root is not a directory: {kit_root}")
    manifest = kit_root / "MANIFEST.sha256"
    if not manifest.is_file():
        raise KitError(f"missing {manifest}")
    actual = sha256_file(manifest)
    if actual != MANIFEST_SHA256:
        raise KitError(
            f"MANIFEST.sha256 hash {actual} != pinned {MANIFEST_SHA256}"
        )
    cases = sorted((kit_root / "nds" / "v1" / "cases").glob("*.nds"))
    if len(cases) != EXPECTED_CASE_COUNT:
        raise KitError(
            f"expected {EXPECTED_CASE_COUNT} case fixtures, found {len(cases)}"
        )
    missing_cases = [
        stem
        for stem in DECLARED_EXCEPTION_CASES
        if not (kit_root / "nds" / "v1" / "cases" / f"{stem}.nds").is_file()
    ]
    if missing_cases:
        raise KitError(
            "declared exception case missing from the kit: " + ", ".join(missing_cases)
        )
    missing_goldens = [
        path.stem
        for path in cases
        if not (kit_root / "nds" / "v1" / "golden_csharp" / f"{path.stem}.json").is_file()
    ]
    if missing_goldens:
        raise KitError(
            "full C# golden missing: " + ", ".join(missing_goldens)
        )


def available_mask_backends() -> list[str]:
    names = list(ALWAYS_BACKENDS)
    if jit_available():
        names.extend(["jit", "jit_parallel"])
    if cuda_available():
        names.append("cuda")
    return names


def front0_mask_from_ranks(ranks: np.ndarray) -> np.ndarray:
    if len(ranks) == 0:
        return np.ones(0, dtype=bool)
    return ranks == 0


def ranks_from_fronts(fronts: list[list[int]], n: int) -> np.ndarray:
    ranks = np.empty(n, dtype=int)
    if n == 0:
        return ranks
    seen = np.zeros(n, dtype=bool)
    for rank, front in enumerate(fronts):
        for index in front:
            if index < 0 or index >= n:
                raise KitError(f"front index {index} out of range for n={n}")
            if seen[index]:
                raise KitError(f"index {index} appears in more than one front")
            ranks[index] = rank
            seen[index] = True
    if not bool(seen.all()):
        missing = np.flatnonzero(~seen).tolist()
        raise KitError(f"fronts omit indices {missing}")
    return ranks


def feasible_indices(cv: np.ndarray) -> list[int]:
    """Original indices of feasible rows: CV <= 0 and CV is not NaN."""
    if cv.size == 0:
        return []
    return np.flatnonzero(np.isfinite(cv) & (cv <= 0.0)).tolist()


def filter_fronts_to_indices(
    fronts: list[list[int]], keep: list[int]
) -> list[list[int]]:
    keep_set = set(keep)
    filtered: list[list[int]] = []
    for front in fronts:
        kept = [index for index in front if index in keep_set]
        if kept:
            filtered.append(kept)
    return filtered


def map_local_fronts(local_fronts: list[list[int]], original: list[int]) -> list[list[int]]:
    return [[original[index] for index in front] for front in local_fronts]


def feasible_row_has_nan_objective(objs: np.ndarray, feas: list[int]) -> bool:
    if not feas or objs.size == 0:
        return False
    return bool(np.isnan(objs[np.asarray(feas, dtype=int)]).any())


def check_feasible_subset(
    stem: str,
    objs: np.ndarray,
    cv: np.ndarray,
    golden: list[list[int]],
    backends: list[str],
) -> dict:
    """Compare C# goldens restricted to feasible rows with Extropic on those rows.

    Used only for cases declared as constraint-violation exceptions. A mismatch
    is a real failure, not a new exception.
    """
    feas = feasible_indices(cv)
    if stem == "nan_objectives" or feasible_row_has_nan_objective(objs, feas):
        return {
            "status": "excluded_nan",
            "feasible_indices": feas,
            "golden_fronts": None,
            "extropic_fronts": None,
        }
    if not feas:
        return {
            "status": "skipped_no_feasible",
            "feasible_indices": [],
            "golden_fronts": None,
            "extropic_fronts": None,
        }
    golden_feas = filter_fronts_to_indices(golden, feas)
    local_fronts = _fronts(objs[np.asarray(feas, dtype=int)])
    extropic_feas = map_local_fronts(local_fronts, feas)
    if extropic_feas != golden_feas:
        raise KitError(
            f"{stem}: feasible-subset ordered fronts differ; "
            f"Extropic={extropic_feas}; C# feasible={golden_feas}; "
            f"feasible_indices={feas}"
        )
    golden_front0 = golden_feas[0] if golden_feas else []
    golden_front0_set = set(golden_front0)
    feas_objs = objs[np.asarray(feas, dtype=int)]
    for backend in backends:
        mask = np.asarray(nondominated_mask(feas_objs, backend=backend), dtype=bool)
        if mask.shape != (len(feas),):
            raise KitError(
                f"{stem}: feasible-subset backend {backend} mask shape "
                f"{mask.shape} != {(len(feas),)}"
            )
        mapped = [feas[i] for i in np.flatnonzero(mask).tolist()]
        if set(mapped) != golden_front0_set:
            raise KitError(
                f"{stem}: feasible-subset front-0 backend {backend} "
                f"{mapped} != C# feasible first front {golden_front0}"
            )
    return {
        "status": "matched",
        "feasible_indices": feas,
        "golden_fronts": golden_feas,
        "extropic_fronts": extropic_feas,
    }


def load_csharp_golden(kit_root: Path, stem: str) -> list[list[int]]:
    path = kit_root / "nds" / "v1" / "golden_csharp" / f"{stem}.json"
    if not path.is_file():
        raise KitError(f"missing full C# golden {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, list):
        raise KitError(f"{path}: C# golden must be an array of fronts")
    return payload


def evaluate_case(kit_root: Path, case_path: Path, backends: list[str]) -> dict:
    stem = case_path.stem
    n, m, objs, cv = parse_fixture(case_path)
    fronts = _fronts(objs)
    ranks = _ranks(objs)
    rebuilt = ranks_from_fronts(fronts, n)
    if n and not np.array_equal(ranks, rebuilt):
        raise KitError(f"{stem}: _ranks disagrees with _fronts")
    expected_mask = front0_mask_from_ranks(ranks)
    backend_masks: dict[str, list[bool]] = {}
    backend_front0_golden: dict[str, bool] = {}
    golden = load_csharp_golden(kit_root, stem)
    golden_ranks = ranks_from_fronts(golden, n)
    golden_front0 = front0_mask_from_ranks(golden_ranks)
    for backend in backends:
        mask = np.asarray(nondominated_mask(objs, backend=backend), dtype=bool)
        if mask.shape != (n,):
            raise KitError(f"{stem}: backend {backend} mask shape {mask.shape} != {(n,)}")
        if not np.array_equal(mask, expected_mask):
            raise KitError(
                f"{stem}: backend {backend} front-0 mask "
                f"{np.flatnonzero(mask).tolist()} != ranks front-0 "
                f"{np.flatnonzero(expected_mask).tolist()}"
            )
        backend_masks[backend] = mask.tolist()
        backend_front0_golden[backend] = bool(np.array_equal(mask, golden_front0))

    ordered_match = fronts == golden
    ranks_match = (n == 0) or bool(np.array_equal(ranks, golden_ranks))
    declared = stem in DECLARED_EXCEPTION_CASES
    detail: list[str] = []
    if not ordered_match:
        detail.append("ordered fronts differ from C# golden")
    if not ranks_match:
        detail.append("ranks differ from C# golden")
    if ordered_match and ranks_match:
        status = "match"
        if declared:
            raise KitError(
                f"{stem}: declared exception did not diverge from the C# golden"
            )
    else:
        status = "mismatch"
        if not declared:
            raise KitError(
                f"{stem}: undeclared parity divergence: " + "; ".join(detail)
                + f"; Extropic fronts={fronts}; golden={golden}"
            )
    reason = DECLARED_EXCEPTION_CASES[stem] if declared else None
    feasible_subset = None
    if declared and reason == REASON_CV:
        feasible_subset = check_feasible_subset(stem, objs, cv, golden, backends)
    return {
        "case": stem,
        "n": n,
        "m": m,
        "status": status,
        "detail": detail,
        "exception_reason": reason,
        "ordered_match": ordered_match,
        "ranks_match": ranks_match,
        "fronts": fronts,
        "ranks": ranks.tolist(),
        "front0_mask": expected_mask.tolist(),
        "backends": backend_masks,
        "backend_front0_golden": backend_front0_golden,
        "feasible_subset": feasible_subset,
    }


def evaluate_kit(kit_root: Path) -> dict:
    verify_kit_root(kit_root)
    backends = available_mask_backends()
    if not backends:
        raise KitError("no mask backends available")
    cases_dir = kit_root / "nds" / "v1" / "cases"
    paths = sorted(cases_dir.glob("*.nds"))
    if not paths:
        raise KitError("0 cases ran")
    results = [evaluate_case(kit_root, path, backends) for path in paths]
    if len(results) == 0:
        raise KitError("0 cases ran")

    observed_exceptions: list[dict[str, str]] = []
    match = 0
    mismatch = 0
    ordered_matches = 0
    rank_matches = 0
    front0_matches = {backend: 0 for backend in backends}
    feasible_checked = 0
    feasible_matched = 0
    feasible_skipped: list[str] = []
    feasible_excluded_nan: list[str] = []
    for item in results:
        if item["ordered_match"]:
            ordered_matches += 1
        if item["ranks_match"]:
            rank_matches += 1
        for backend, ok in item["backend_front0_golden"].items():
            if ok:
                front0_matches[backend] += 1
        subset = item.get("feasible_subset")
        if subset is not None:
            subset_status = subset["status"]
            if subset_status == "matched":
                feasible_checked += 1
                feasible_matched += 1
            elif subset_status == "skipped_no_feasible":
                feasible_skipped.append(item["case"])
            elif subset_status == "excluded_nan":
                feasible_excluded_nan.append(item["case"])
            else:
                raise KitError(
                    f"{item['case']}: unknown feasible-subset status {subset_status}"
                )
        if item["status"] == "match":
            match += 1
        elif item["status"] == "mismatch":
            mismatch += 1
            observed_exceptions.append(
                {"case": item["case"], "reason": item["exception_reason"]}
            )
        else:
            raise KitError(f"{item['case']}: unknown status {item['status']}")

    observed_names = {item["case"] for item in observed_exceptions}
    declared_names = set(DECLARED_EXCEPTION_CASES)
    if observed_names != declared_names:
        extra = sorted(observed_names - declared_names)
        unused = sorted(declared_names - observed_names)
        raise KitError(
            "observed exception set must equal DECLARED_EXCEPTION_CASES; "
            f"extra={extra} unused={unused}"
        )

    return {
        "cases": len(results),
        "match": match,
        "mismatch": mismatch,
        "pending": 0,
        "exceptions": observed_exceptions,
        "backends": backends,
        "declared_exception_cases": sorted(DECLARED_EXCEPTION_CASES),
        "ordered_front_matches": ordered_matches,
        "rank_matches": rank_matches,
        "front0_matches": front0_matches,
        "feasible_subset": {
            "checked": feasible_checked,
            "matched": feasible_matched,
            "skipped_no_feasible": feasible_skipped,
            "excluded_nan": feasible_excluded_nan,
        },
        "results": results,
    }
