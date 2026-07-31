#!/usr/bin/env python
"""Emit the canonical ppstats baseline-case accuracy report."""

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

from _accuracy import ACCURACY_CASES, ReferenceUnavailable, run_case  # noqa: E402


class NativeUnavailable(RuntimeError):
    """Raised when explicitly requested native mode cannot be imported."""


def _interpreted_modules() -> dict[str, Any]:
    """Load family modules directly rather than selecting via the package root."""

    return {
        "descriptive": importlib.import_module("ppstats._descriptive"),
        "distributions": importlib.import_module("ppstats._distributions"),
        "correlation": importlib.import_module("ppstats._correlation"),
    }


def _native_module() -> Any:
    """Import a local, source-current extension without fallback."""

    guidance = (
        "only a local/source-current extension is accepted; run a fresh "
        "`pixi run -e dev build-ext` for authoritative validation"
    )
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
            f"native mode requested but ppstats_native has an unusable module path "
            f"({module_path!r}: {exc}); {guidance}"
        ) from exc

    root = ROOT.resolve()
    if extension is None or extension.parent != root:
        raise NativeUnavailable(
            "native mode requested but ppstats_native is not local to this checkout "
            f"({root}); imported {module_path!r}; {guidance}"
        )

    try:
        sources = tuple((root / "ppstats").glob("*.py"))
        if not sources:
            raise NativeUnavailable(
                "native mode requested but no local ppstats/*.py sources were found; "
                f"{guidance}"
            )
        newest_source = max(sources, key=lambda path: path.stat().st_mtime_ns)
        extension_mtime = extension.stat().st_mtime_ns
        source_mtime = newest_source.stat().st_mtime_ns
    except OSError as exc:
        raise NativeUnavailable(
            f"native mode requested but local/source-current status could not be checked "
            f"({exc}); {guidance}"
        ) from exc

    if extension_mtime < source_mtime:
        raise NativeUnavailable(
            f"native mode requested but {extension.name} is not source-current: it is "
            f"older than local source {newest_source.relative_to(root)}; {guidance}"
        )

    return native


def _modes(requested: str) -> list[tuple[str, Any]]:
    modes: list[tuple[str, Any]] = []
    if requested in ("interpreted", "both"):
        modes.append(("interpreted", _interpreted_modules()))
    if requested in ("native", "both"):
        modes.append(("native", _native_module()))
    return modes


def _check_reference_setup(reference: str) -> None:
    if reference != "scipy":
        return
    try:
        importlib.import_module("numpy")
        importlib.import_module("scipy.stats")
    except ImportError as exc:
        raise ReferenceUnavailable(
            "live scipy reference requested but numpy/scipy are unavailable; "
            "install both (for example `python -m pip install numpy scipy`) "
            "or use `--reference hardcoded`"
        ) from exc


def _clean(value: str) -> str:
    return value.replace("\t", " ").replace("\n", " ")


def _format_error(value: float) -> str:
    if value == float("inf"):
        return "inf"
    return f"{value:.6g}"


def _print_header() -> None:
    print(
        "function\tmode\tsource\tdomain\trtol\tatol\t"
        "worst tolerance-unit error\tstatus"
    )


def _print_row(case: Any, mode_name: str, reference: str, result: Any) -> None:
    source = f"{reference}:{case.reference_label}"
    if result.error is not None:
        worst = "n/a"
        status = f"ERROR ({result.error})"
    elif result.passed:
        worst = _format_error(result.worst_error)
        status = "PASS"
    else:
        worst = _format_error(result.worst_error)
        status = f"FAIL ({result.comparison.reason})"

    print(
        f"{case.name}\t{mode_name}\t{source}\t{_clean(case.domain)}\t"
        f"{case.rtol:.0e}\t{case.atol:.0e}\t{worst}\t{_clean(status)}"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--reference",
        choices=("hardcoded", "scipy"),
        default="hardcoded",
        help="reference source (default: hardcoded scipy 1.18 constants)",
    )
    parser.add_argument(
        "--mode",
        choices=("interpreted", "native", "both"),
        default="interpreted",
        help="kernel execution mode (default: interpreted)",
    )
    args = parser.parse_args(argv)

    try:
        modes = _modes(args.mode)
        _check_reference_setup(args.reference)
    except (NativeUnavailable, ReferenceUnavailable) as exc:
        print(f"accuracy-report setup error: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:
        print(f"accuracy-report execution error: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1

    _print_header()
    failures = 0
    for case in ACCURACY_CASES:
        for mode_name, modules in modes:
            try:
                result = run_case(case, modules, source=args.reference)
            except ReferenceUnavailable as exc:
                # The preflight normally catches this; retain the setup code if
                # an environment changes while the report is running.
                print(f"accuracy-report setup error: {exc}", file=sys.stderr)
                return 2
            _print_row(case, mode_name, args.reference, result)
            if not result.passed:
                failures += 1

    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
