#!/usr/bin/env python
"""Study T2.4 summation candidates with exact Fraction references.

Candidate arithmetic is deliberately plain Python so every retained algorithm
can be compared side-by-side.  ``--mode`` additionally validates the selected
ppstats production kernel in the requested interpreted/native lane; native is
never substituted with interpreted execution when it is unavailable.
"""

from __future__ import annotations

import argparse
from fractions import Fraction
import math
from pathlib import Path
import sys
from time import perf_counter
from typing import Callable, Sequence

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
TESTS = ROOT / "tests"
for search_path in (ROOT, TESTS, ROOT / "scripts"):
    if str(search_path) not in sys.path:
        sys.path.insert(0, str(search_path))

from _accuracy import compare  # noqa: E402
from summation_report import NativeUnavailable, _interpreted_modules, _native_module  # noqa: E402


def naive(values: Sequence[float]) -> float:
    s = 0.0
    for value in values:
        s += value
    return s


def pairwise(values: Sequence[float], cutoff: int, lo: int = 0, hi: int | None = None) -> float:
    if hi is None:
        hi = len(values)
    if hi - lo <= cutoff:
        s = 0.0
        for i in range(lo, hi):
            s += values[i]
        return s
    mid = lo + (hi - lo) // 2
    return pairwise(values, cutoff, lo, mid) + pairwise(values, cutoff, mid, hi)


def guarded_neumaier(values: Sequence[float]) -> float:
    s = 0.0
    c = 0.0
    for x in values:
        t = s + x
        if abs(s) >= abs(x):
            c += (s - t) + x
        else:
            c += (x - t) + s
        s = t
    return s if not math.isfinite(s) else s + c


CANDIDATES: tuple[tuple[str, Callable[[Sequence[float]], float]], ...] = (
    ("naive", naive),
    *((f"pairwise-{cutoff}", lambda values, cutoff=cutoff: pairwise(values, cutoff))
      for cutoff in (8, 32, 64, 128, 256)),
    ("guarded-neumaier", guarded_neumaier),
)

EDGE_MATRIX = (
    ("empty", []), ("singleton", [5.0]), ("+0/+0", [0.0, 0.0]),
    ("-0/-0", [-0.0, -0.0]), ("+inf", [math.inf]), ("-inf", [-math.inf]),
    ("inf/-inf", [math.inf, -math.inf]), ("nan-first", [math.nan, 1.0]),
    ("nan-last", [1.0, math.nan]), ("constant", [3.0, 3.0, 3.0]),
    ("inf/inf", [math.inf, math.inf]),
)


def _exact_sum(values: Sequence[float]) -> Fraction:
    total = Fraction(0)
    for value in values:
        total += Fraction.from_float(float(value))
    return total


def _relative_error(got: float, exact: Fraction) -> float:
    reference = float(exact)
    if reference == 0.0:
        return abs(got - reference)
    return abs(got - reference) / abs(reference)


def _edge_ok(got: float, expected: float) -> bool:
    return compare(got, expected, rtol=0.0, atol=0.0,
                   check_signed_zero=True).passed


def _time(fn: Callable[[], float], repeats: int = 3) -> float:
    best = math.inf
    for _ in range(repeats):
        start = perf_counter()
        fn()
        best = min(best, perf_counter() - start)
    return best


def _modes(requested: str):
    modes = []
    if requested in ("interpreted", "both"):
        modes.append(("interpreted", _interpreted_modules()))
    if requested in ("native", "both"):
        modes.append(("native", _native_module()))
    return modes


def _validate_selected_kernel(modes) -> int:
    """Check the selected lane separately from the portable candidate study."""
    failures = 0
    cancellation = [1.0e16] + [1.0] * 10_000 + [-1.0e16]
    expected = float.fromhex("0x1.ffe5ca749c3b3p-1")
    for mode_name, modules in modes:
        kernel = modules["descriptive"] if isinstance(modules, dict) else modules
        got = kernel.mean(np.asarray(cancellation, dtype=float))
        ok = compare(got, expected, rtol=0.0, atol=0.0).passed
        print(f"production-mean-cancellation\t{mode_name}\t{'PASS' if ok else 'FAIL'}")
        failures += not ok
    return failures


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("interpreted", "native", "both"),
                        default="interpreted")
    args = parser.parse_args(argv)
    try:
        modes = _modes(args.mode)
    except NativeUnavailable as exc:
        print(f"summation-study setup error: {exc}", file=sys.stderr)
        return 2

    # Explicit provenance makes this random construction a reproducible study,
    # not an unpinned test contract.
    print(f"RNG algorithm=PCG64 seed=0 numpy={np.__version__}")
    failures = _validate_selected_kernel(modes)
    print("n\tcandidate\trelative error\tedge matrix")
    timing_values: Sequence[float] | None = None
    timing_results: dict[str, float] = {}
    for n in (1_000, 10_000, 100_000, 1_000_000):
        values = np.random.Generator(np.random.PCG64(0)).standard_normal(n) * 1.0e6
        exact = _exact_sum(values)
        for name, candidate in CANDIDATES:
            got = candidate(values)
            error = _relative_error(got, exact)
            with np.errstate(invalid="ignore"):
                edge_ok = all(
                    _edge_ok(candidate(edge_values), np.sum(np.asarray(edge_values)))
                    for _case_id, edge_values in EDGE_MATRIX
                )
            print(f"{n}\t{name}\t{error:.6e}\t{'PASS' if edge_ok else 'FAIL'}")
            if not math.isfinite(error) or error > 1e-12 or not edge_ok:
                failures += 1
        if n == 1_000_000:
            timing_values = values

    assert timing_values is not None
    for name, candidate in CANDIDATES:
        timing_results[name] = _time(lambda candidate=candidate: candidate(timing_values))
    naive_time = timing_results["naive"]
    numpy_time = _time(lambda: float(np.sum(timing_values)))
    print("\nperformance at n=1000000 (best of 3)")
    print("candidate\tseconds\tregression-vs-naive\tabsolute-gap-vs-numpy")
    for name, elapsed in timing_results.items():
        # These are intentionally separate: a candidate can be close to naive
        # and still be far behind NumPy.
        print(f"{name}\t{elapsed:.6g}\t{elapsed / naive_time:.6g}\t{numpy_time / elapsed:.6g}")
    print(f"numpy.sum\t{numpy_time:.6g}\t1\t1")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
