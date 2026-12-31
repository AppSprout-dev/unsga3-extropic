"""Load bench-kit nds/v1 fixtures and compare Extropic ranking to kit goldens.

Fixture parsing follows nds/v1/FORMAT.md. Golden comparison follows PARITY.md.
This module does not import C# or Bend code.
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

KIT_TAG = "bench-kit-v1"
KIT_COMMIT = "e1d54a770483606444bb3991fe0a2aa533bad1a6"
KIT_TAG_OBJECT = "65e8d1b647e09b6c72db7f125a6f9c2fb1870a10"
MANIFEST_SHA256 = "33fc2a0e464ae9fe7e028c4152ee6313ff73fa66fe18c1f09608fea5d41fbeb7"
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

# Named fixtures that exercise a PARITY.md Extropic exception. Each stem must
# exist in the kit. Seeded cases with infeasible or NaN rows are classified
# from the fixture bytes when a golden comparison diverges.
DECLARED_EXCEPTION_CASES: dict[str, str] = {
    "constraint_prefers_feasible": REASON_CV,
    "equal_cv": REASON_CV,
    "equal_cv_smaller_violation": REASON_CV,
    "nan_cv": REASON_CV,
    "nan_objectives": REASON_NAN,
    "normalization_feasible_beats_infeasible": REASON_CV,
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
    missing = [
        stem
        for stem in DECLARED_EXCEPTION_CASES
        if not (kit_root / "nds" / "v1" / "cases" / f"{stem}.nds").is_file()
    ]
    if missing:
        raise KitError(
            "declared exception case missing from the kit: " + ", ".join(missing)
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


def apply_partial_checks(fronts: list[list[int]], checks: list[dict]) -> list[str]:
    failures: list[str] = []
    for i, check in enumerate(checks):
        keys = set(check)
        if keys == {"front_count"}:
            if len(fronts) != check["front_count"]:
                failures.append(
                    f"checks[{i}]: front_count {len(fronts)} != {check['front_count']}"
                )
            continue
        front_index = check["front"]
        front = fronts[front_index] if 0 <= front_index < len(fronts) else None
        if keys == {"front", "indices"}:
            if front != check["indices"]:
                failures.append(
                    f"checks[{i}]: front {front_index} indices {front} != {check['indices']}"
                )
            continue
        if keys == {"front", "count"}:
            count = None if front is None else len(front)
            if count != check["count"]:
                failures.append(
                    f"checks[{i}]: front {front_index} count {count} != {check['count']}"
                )
            continue
        failures.append(f"checks[{i}]: unsupported keys {sorted(keys)}")
    return failures


def load_csharp_golden(kit_root: Path, stem: str) -> list[list[int]] | None:
    path = kit_root / "nds" / "v1" / "golden_csharp" / f"{stem}.json"
    if not path.is_file():
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, list):
        raise KitError(f"{path}: C# golden must be an array of fronts")
    return payload


def load_partial_golden(kit_root: Path, stem: str) -> dict | None:
    path = kit_root / "nds" / "v1" / "golden_from_csharp_tests" / f"{stem}.json"
    if not path.is_file():
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise KitError(f"{path}: test golden must be an object")
    return payload


def fixture_exception_reason(stem: str, objs: np.ndarray, cv: np.ndarray) -> str | None:
    if stem in DECLARED_EXCEPTION_CASES:
        return DECLARED_EXCEPTION_CASES[stem]
    if objs.size and np.isnan(objs).any():
        return REASON_NAN
    if cv.size and (np.isnan(cv).any() or np.any(cv > 0)):
        return REASON_CV
    return None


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

    csharp = load_csharp_golden(kit_root, stem)
    partial = load_partial_golden(kit_root, stem)
    status = "pending"
    detail: list[str] = []
    if csharp is not None:
        if fronts != csharp:
            status = "mismatch"
            detail.append(f"full C# golden fronts {csharp} != Extropic {fronts}")
        else:
            status = "match"
    elif partial is not None:
        checks = partial.get("checks")
        if not isinstance(checks, list) or not checks:
            raise KitError(f"{stem}: partial golden checks must be a non-empty array")
        detail = apply_partial_checks(fronts, checks)
        if detail:
            status = "mismatch"
        else:
            # PARITY.md: a partial check is not a full match.
            status = "pending"
            detail = ["partial C# test checks held; full golden_csharp is absent"]
    reason = fixture_exception_reason(stem, objs, cv)
    return {
        "case": stem,
        "n": n,
        "m": m,
        "status": status,
        "detail": detail,
        "exception_reason": reason,
        "fronts": fronts,
        "ranks": ranks.tolist(),
        "front0_mask": expected_mask.tolist(),
        "backends": backend_masks,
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
    undeclared: list[str] = []
    match = 0
    mismatch = 0
    pending = 0
    for item in results:
        status = item["status"]
        if status == "match":
            match += 1
        elif status == "mismatch":
            mismatch += 1
            reason = item["exception_reason"]
            if reason:
                observed_exceptions.append({"case": item["case"], "reason": reason})
            else:
                undeclared.append(
                    f"{item['case']}: {'; '.join(item['detail']) or 'diverged'}"
                )
        elif status == "pending":
            pending += 1
        else:
            raise KitError(f"{item['case']}: unknown status {status}")

    if undeclared:
        raise KitError(
            "undeclared parity divergence:\n  " + "\n  ".join(undeclared)
        )

    return {
        "cases": len(results),
        "match": match,
        "mismatch": mismatch,
        "pending": pending,
        "exceptions": observed_exceptions,
        "backends": backends,
        "declared_exception_cases": sorted(DECLARED_EXCEPTION_CASES),
        "results": results,
    }
