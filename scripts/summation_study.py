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

SQUARED_ERROR_GATE = 5e-14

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


def _sumsq_growth(n: int) -> list[float]:
    """The exact dyadic squared-deviation construction used by T2.4b."""
    epsilon = 2.0 ** -26
    return [1.0, -1.0] + [epsilon, -epsilon] * ((n - 2) // 2)


def _exact_sumsq_growth(n: int) -> Fraction:
    """Exact population variance of :func:`_sumsq_growth`."""
    return (Fraction(2) + (n - 2) * Fraction(1, 2 ** 52)) / n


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
    growth = np.asarray(_sumsq_growth(1_000_000), dtype=float)
    growth_expected = float(_exact_sumsq_growth(1_000_000))
    for mode_name, modules in modes:
        kernel = modules["descriptive"] if isinstance(modules, dict) else modules
        got = kernel.mean(np.asarray(cancellation, dtype=float))
        ok = compare(got, expected, rtol=0.0, atol=0.0).passed
        print(f"production-mean-cancellation\t{mode_name}\t{'PASS' if ok else 'FAIL'}")
        failures += not ok
        sumsq_ok = compare(
            kernel.variance(growth), growth_expected,
            rtol=SQUARED_ERROR_GATE, atol=0.0,
        ).passed
        print(f"production-sumsq-growth\t{mode_name}\t{'PASS' if sumsq_ok else 'FAIL'}")
        failures += not sumsq_ok
    return failures


def _production_timing(modes, values: np.ndarray) -> None:
    """Report the actual selected-kernel NumPy gap for every requested lane."""
    numpy_mean = _time(lambda: float(np.mean(values)))
    numpy_variance = _time(lambda: float(np.var(values)))
    print("\nproduction timing at n=1000000 (best of 3)")
    print("kernel\tmode\tseconds\tabsolute-gap-vs-numpy (numpy/production)")
    for mode_name, modules in modes:
        kernel = modules["descriptive"] if isinstance(modules, dict) else modules
        mean_time = _time(lambda: float(kernel.mean(values)))
        variance_time = _time(lambda: float(kernel.variance(values)))
        print(f"mean\t{mode_name}\t{mean_time:.6g}\t{numpy_mean / mean_time:.6g}")
        print(f"variance\t{mode_name}\t{variance_time:.6g}\t{numpy_variance / variance_time:.6g}")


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
            if not math.isfinite(error) or not edge_ok:
                failures += 1
        if n == 1_000_000:
            timing_values = values

    print("\nsquared-deviation candidates (exact Fraction population variance)")
    print("n\tcandidate\trelative error\tstatus")
    naive_regression_detected = False
    for n in (1_000, 10_000, 100_000, 1_000_000):
        values = _sumsq_growth(n)
        m = guarded_neumaier(values) / n
        squared = [(value - m) * (value - m) for value in values]
        exact = _exact_sumsq_growth(n)
        for name, candidate in CANDIDATES:
            error = _relative_error(candidate(squared) / n, exact)
            passed = math.isfinite(error) and error <= SQUARED_ERROR_GATE
            # Naive is a deliberately retained baseline.  Its expected FAIL
            # demonstrates that the tightened production gate catches a
            # regression; selected production validation above is fatal.
            status = "PASS" if passed else ("BASELINE-FAIL" if name == "naive" else "FAIL")
            print(f"{n}\t{name}\t{error:.6e}\t{status}")
            if name == "naive" and not passed:
                naive_regression_detected = True
            if not passed and name != "naive":
                failures += 1
    if not naive_regression_detected:
        print("squared-deviation naive-regression gate\tFAIL")
        failures += 1
    else:
        print("squared-deviation naive-regression gate\tPASS (naive baseline rejected)")

    assert timing_values is not None
    for name, candidate in CANDIDATES:
        timing_results[name] = _time(lambda candidate=candidate: candidate(timing_values))
    naive_time = timing_results["naive"]
    print("\nportable Python candidate timing at n=1000000 (best of 3; not production)")
    print("candidate\tseconds\tregression-vs-naive")
    for name, elapsed in timing_results.items():
        print(f"{name}\t{elapsed:.6g}\t{elapsed / naive_time:.6g}")
    _production_timing(modes, np.asarray(timing_values, dtype=float))
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
