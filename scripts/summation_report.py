#!/usr/bin/env python
"""Report the exact and compatibility contracts introduced by T2.4b."""

from __future__ import annotations

import argparse
import importlib
from pathlib import Path
import sys
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
TESTS = ROOT / "tests"
for search_path in (ROOT, TESTS):
    if str(search_path) not in sys.path:
        sys.path.insert(0, str(search_path))

from _accuracy import run_case  # noqa: E402
from _summation_cases import SUMMATION_CASES  # noqa: E402


class NativeUnavailable(RuntimeError):
    """Raised when a specifically requested local native extension is absent."""


def _interpreted_modules() -> dict[str, Any]:
    return {"descriptive": importlib.import_module("ppstats._descriptive")}


def _native_module() -> Any:
    guidance = "run a fresh `pixi run -e dev build-ext` and retry"
    try:
        native = importlib.import_module("ppstats_native")
    except Exception as exc:
        raise NativeUnavailable(
            f"native mode requested but ppstats_native is unavailable ({exc}); {guidance}"
        ) from exc

    module_path = getattr(native, "__file__", None)
    try:
        extension = Path(module_path).resolve(strict=True) if module_path else None
    except (OSError, RuntimeError) as exc:
        raise NativeUnavailable(
            f"native mode requested but its module path is unusable ({module_path!r}: {exc})"
        ) from exc
    if extension is None or extension.parent != ROOT.resolve():
        raise NativeUnavailable(
            "native mode requested but ppstats_native is not local to this checkout "
            f"({ROOT.resolve()}); imported {module_path!r}; {guidance}"
        )

    try:
        newest_source = max((ROOT / "ppstats").glob("*.py"),
                            key=lambda path: path.stat().st_mtime_ns)
        if extension.stat().st_mtime_ns < newest_source.stat().st_mtime_ns:
            raise NativeUnavailable(
                f"native mode requested but {extension.name} is older than "
                f"{newest_source.relative_to(ROOT)}; {guidance}"
            )
    except OSError as exc:
        raise NativeUnavailable(f"native source-current check failed ({exc}); {guidance}") from exc
    return native


def _modes(requested: str) -> list[tuple[str, Any]]:
    modes: list[tuple[str, Any]] = []
    if requested in ("interpreted", "both"):
        modes.append(("interpreted", _interpreted_modules()))
    if requested in ("native", "both"):
        modes.append(("native", _native_module()))
    return modes


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("interpreted", "native", "both"),
                        default="interpreted")
    args = parser.parse_args(argv)
    try:
        modes = _modes(args.mode)
    except NativeUnavailable as exc:
        print(f"summation-report setup error: {exc}", file=sys.stderr)
        return 2

    print("case\tlabel\tfunction\tmode\trtol\tatol\tworst tolerance-unit error\tstatus")
    failures = 0
    for entry in SUMMATION_CASES:
        case = entry.accuracy_case()
        for mode_name, modules in modes:
            result = run_case(case, modules, source="hardcoded")
            if result.error is not None:
                status, worst = f"ERROR ({result.error})", "n/a"
            elif result.passed:
                status, worst = "PASS", f"{result.worst_error:.6g}"
            else:
                status = f"FAIL ({result.comparison.reason})"
                worst = f"{result.worst_error:.6g}"
            print(
                f"{entry.case_id}\t{entry.label}\t{entry.name}\t{mode_name}\t"
                f"{case.rtol:.0e}\t{case.atol:.0e}\t{worst}\t{status}"
            )
            if not result.passed:
                failures += 1
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
