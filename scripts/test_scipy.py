#!/usr/bin/env python
"""Run the suite with live SciPy present, and prove nothing was skipped.

scipy is the reference, never a runtime dependency, so the scipy-backed
tests guard themselves with ``pytest.importorskip``. That is the right
default for `pixi run -e dev test` — and it also means those tests report
green in an environment that never ran them.

This task closes that hole. It hard-fails when the optional reference
dependency is missing instead of skipping, prints the reference versions so
a report can cite them, and treats *any* skip as a failure: in the scipy
environment every guard should open.
"""

from __future__ import annotations

import importlib
import sys


class _SkipIsFailure:
    """Collect skip reasons so the runner can reject them."""

    def __init__(self) -> None:
        self.skipped: list[str] = []

    def pytest_runtest_logreport(self, report) -> None:
        if report.skipped:
            # report.longrepr is (path, lineno, reason) for a skip.
            longrepr = report.longrepr
            reason = longrepr[2] if isinstance(longrepr, tuple) else str(longrepr)
            self.skipped.append(f"{report.nodeid}: {reason}")


def main() -> int:
    try:
        numpy = importlib.import_module("numpy")
        scipy = importlib.import_module("scipy")
    except ImportError as exc:
        print(
            f"test-scipy requires the optional reference dependencies: {exc}\n"
            "run it as `pixi run -e scipy test-scipy`",
            file=sys.stderr,
        )
        return 1

    print(f"test-scipy reference versions: scipy={scipy.__version__} numpy={numpy.__version__}")

    from pytest import main as pytest_main

    collector = _SkipIsFailure()
    status = pytest_main(["tests/", "-q", "-rs"], plugins=[collector])
    if status != 0:
        return status

    if collector.skipped:
        print(
            "test-scipy: the scipy environment must leave no test skipped, but "
            f"{len(collector.skipped)} were:",
            file=sys.stderr,
        )
        for entry in collector.skipped:
            print(f"  {entry}", file=sys.stderr)
        return 1

    print("test-scipy: no test skipped; every scipy-gated path ran")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
