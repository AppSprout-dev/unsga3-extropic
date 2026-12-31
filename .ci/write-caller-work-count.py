#!/usr/bin/env python3
"""Write a caller work-count JSON from pytest JUnit XML files.

ci-workflows accepts {"executed": N} at CI_WORK_COUNT_PATH when a JUnit path is
not passed to actions/work-count. Counts follow the shared JUnit rules:
executed = tests - skipped.
"""

from __future__ import annotations

import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path


def _int_attr(element: ET.Element, name: str) -> int | None:
    raw = element.attrib.get(name)
    if raw is None or raw == "":
        return None
    if not raw.isdigit():
        return None
    return int(raw)


def counts_from_junit(path: Path) -> tuple[int, int, int]:
    tree = ET.parse(path)
    root = tree.getroot()
    tests = 0
    skipped = 0
    failed = 0

    suites: list[ET.Element]
    if root.tag == "testsuites":
        header_tests = _int_attr(root, "tests")
        if header_tests is not None:
            header_skipped = _int_attr(root, "skipped") or 0
            header_failed = (_int_attr(root, "failures") or 0) + (_int_attr(root, "errors") or 0)
            if header_skipped > header_tests:
                raise SystemExit(f"{path}: skipped count is larger than tests")
            return header_tests - header_skipped, header_skipped, header_failed
        suites = list(root.findall("testsuite"))
    elif root.tag == "testsuite":
        suites = [root]
    else:
        suites = list(root.findall(".//testsuite"))

    if not suites:
        cases = list(root.findall(".//testcase"))
        if not cases:
            raise SystemExit(f"{path}: no testsuite or testcase elements")
        skipped_cases = sum(1 for case in cases if case.find("skipped") is not None)
        failed_cases = sum(
            1
            for case in cases
            if case.find("failure") is not None or case.find("error") is not None
        )
        return len(cases) - skipped_cases, skipped_cases, failed_cases

    for suite in suites:
        suite_tests = _int_attr(suite, "tests")
        suite_skipped = _int_attr(suite, "skipped") or 0
        suite_failed = (_int_attr(suite, "failures") or 0) + (_int_attr(suite, "errors") or 0)
        if suite_tests is None:
            cases = list(suite.findall("testcase"))
            suite_tests = len(cases)
            suite_skipped = sum(1 for case in cases if case.find("skipped") is not None)
            suite_failed = sum(
                1
                for case in cases
                if case.find("failure") is not None or case.find("error") is not None
            )
        tests += suite_tests
        skipped += suite_skipped
        failed += suite_failed

    if skipped > tests:
        raise SystemExit(f"{path}: skipped count is larger than tests")
    return tests - skipped, skipped, failed


def main(argv: list[str]) -> int:
    if len(argv) < 3:
        print(
            "usage: write-caller-work-count.py OUTPUT.json JUNIT.xml [JUNIT.xml ...]",
            file=sys.stderr,
        )
        return 2

    output = Path(argv[1])
    executed = 0
    skipped = 0
    failed = 0
    seen = 0
    for raw in argv[2:]:
        path = Path(raw)
        if not path.is_file():
            continue
        file_executed, file_skipped, file_failed = counts_from_junit(path)
        executed += file_executed
        skipped += file_skipped
        failed += file_failed
        seen += 1

    if seen == 0:
        print("no JUnit XML files found; leaving caller work-count unwritten")
        return 0

    output.parent.mkdir(parents=True, exist_ok=True)
    payload = {"executed": executed, "skipped": skipped, "failed": failed}
    output.write_text(json.dumps(payload) + "\n", encoding="utf-8")
    print(f"wrote {output} from {seen} JUnit file(s): {payload}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
