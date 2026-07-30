#!/usr/bin/env python
"""Compile and study disposable POST long-mean candidates.

The production kernel is never edited.  Each candidate is compiled from
``_summation_mean_candidates.py`` into a temporary extension, checked against
the exact cancellation gate and complete T2.4 non-finite/signed-zero matrix,
then compared with the selected native kernel and ``numpy.mean``.

Timing uses all six permutations of the three timed functions.  Every function
therefore occupies each timing position twice per cycle.  Raw samples and
median/MAD/range dispersion are printed; candidate timing is diagnostic only.
"""

from __future__ import annotations

import argparse
import importlib.util
from itertools import permutations
import math
import os
from pathlib import Path
import sys
import sysconfig
import tempfile
from time import perf_counter_ns
from typing import Any, Callable
import warnings

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
TESTS = ROOT / "tests"
SCRIPTS = ROOT / "scripts"
for search_path in (ROOT, TESTS, SCRIPTS):
    if str(search_path) not in sys.path:
        sys.path.insert(0, str(search_path))

from _accuracy import compare  # noqa: E402
from _summation_cases import cancellation_gate  # noqa: E402
from summation_report import NativeUnavailable, _native_module  # noqa: E402


SOURCE = Path(__file__).with_name("_summation_mean_candidates.py")
MODULE_NAME = "ppstats_t24_mean_candidates"
SEED = 20_240_728
DEFAULT_SIZES = (100_000, 1_000_000)
CANCELLATION_EXPECTED = float.fromhex("0x1.ffe5ca749c3b3p-1")
CANDIDATES = (
    "mean_serial_unroll",
    "mean_two_lane",
    "mean_four_lane",
)
EDGE_MATRIX = (
    ("empty", []),
    ("singleton", [5.0]),
    ("positive-zero-pair", [0.0, 0.0]),
    ("negative-zero-pair", [-0.0, -0.0]),
    ("positive-infinity", [math.inf]),
    ("negative-infinity", [-math.inf]),
    ("opposite-infinities", [math.inf, -math.inf]),
    ("nan-first", [math.nan, 1.0]),
    ("nan-last", [1.0, math.nan]),
    ("constant", [3.0, 3.0, 3.0]),
    ("same-infinities", [math.inf, math.inf]),
)


def _build_candidates(work_dir: Path) -> Any:
    from postpyc.build import BuildError, build_file

    os.environ.setdefault(
        "CCACHE_DIR",
        str(Path(tempfile.gettempdir()) / "ppstats-t24-candidate-ccache"),
    )
    extension = work_dir / f"{MODULE_NAME}{sysconfig.get_config_var('EXT_SUFFIX')}"
    try:
        built = build_file(
            SOURCE,
            ext_module=True,
            module_name=MODULE_NAME,
            output=extension,
        )
    except BuildError as exc:
        raise NativeUnavailable(
            "candidate extension build failed: " + str(exc).splitlines()[0]
        ) from exc
    spec = importlib.util.spec_from_file_location(MODULE_NAME, str(built))
    if spec is None or spec.loader is None:
        raise NativeUnavailable(f"could not load candidate extension {built}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _strict_equal(got: float, expected: float) -> bool:
    return compare(
        got,
        expected,
        rtol=0.0,
        atol=0.0,
        check_signed_zero=True,
    ).passed


def _correctness_gates(module: Any) -> bool:
    """Run fatal exact-cancellation and full edge-matrix checks."""
    failures = 0
    cancellation = np.asarray(cancellation_gate(), dtype=float)
    print("correctness\tcandidate\tcase\tstatus\tgot")
    for name in CANDIDATES:
        fn = getattr(module, name)
        got = float(fn(cancellation))
        ok = _strict_equal(got, CANCELLATION_EXPECTED)
        print(
            f"correctness\t{name}\texact-cancellation\t"
            f"{'PASS' if ok else 'FAIL'}\t{got.hex()}"
        )
        failures += not ok
        for case_id, raw in EDGE_MATRIX:
            values = np.asarray(raw, dtype=float)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                got = float(fn(values))
                expected = float(np.mean(values))
            ok = _strict_equal(got, expected)
            print(
                f"correctness\t{name}\t{case_id}\t"
                f"{'PASS' if ok else 'FAIL'}\t{got.hex()}"
            )
            failures += not ok
    return failures == 0


def _validate_timed_outputs(
    functions: dict[str, Callable[[], object]], reference: float
) -> None:
    """Reject broken/no-op kernels before collecting performance samples."""
    for name, fn in functions.items():
        got_array = np.asarray(fn(), dtype=float)
        if got_array.shape != ():
            raise ValueError(f"{name} returned shape {got_array.shape}, expected scalar")
        got = float(got_array)
        if not math.isfinite(got) or not math.isclose(
            got, reference, rel_tol=1e-10, abs_tol=1e-15
        ):
            raise ValueError(
                f"{name} output validation failed: got {got!r}, "
                f"math.fsum reference {reference!r}"
            )


def _elapsed_per_call(fn: Callable[[], object], loops: int) -> float:
    start = perf_counter_ns()
    for _ in range(loops):
        fn()
    return (perf_counter_ns() - start) / loops


def _measure_six_order(
    functions: dict[str, Callable[[], object]], *, warmups: int, cycles: int,
    target_ns: int,
) -> tuple[dict[str, list[float]], dict[str, int], list[tuple[str, ...]]]:
    """Measure every permutation, balancing all three timing positions."""
    for fn in functions.values():
        for _ in range(warmups):
            fn()

    loops = {
        name: max(1, math.ceil(target_ns / max(_elapsed_per_call(fn, 1), 1.0)))
        for name, fn in functions.items()
    }
    orders = list(permutations(tuple(functions)))
    samples = {name: [] for name in functions}
    executed_orders: list[tuple[str, ...]] = []
    for _cycle in range(cycles):
        for order in orders:
            executed_orders.append(order)
            for name in order:
                samples[name].append(_elapsed_per_call(functions[name], loops[name]))
    return samples, loops, executed_orders


def _median(values: list[float]) -> float:
    return float(np.median(np.asarray(values, dtype=float)))


def _mad(values: list[float]) -> float:
    center = _median(values)
    return float(np.median(np.abs(np.asarray(values, dtype=float) - center)))


def _report_candidate(
    n: int, candidate: str, samples: dict[str, list[float]],
    loops: dict[str, int], orders: list[tuple[str, ...]],
) -> None:
    print(f"\ntiming n={n} candidate={candidate}")
    print("orders=" + " | ".join(",".join(order) for order in orders))
    print("kernel\tloops/sample\traw_us")
    for name, values in samples.items():
        raw = ",".join(f"{value / 1_000:.3f}" for value in values)
        print(f"{name}\t{loops[name]}\t[{raw}]")

    print("kernel\tmedian_us\tmad_us\tmin_us\tmax_us\tp10_us\tp90_us")
    for name, values in samples.items():
        data = np.asarray(values, dtype=float)
        print(
            f"{name}\t{_median(values) / 1_000:.3f}\t{_mad(values) / 1_000:.3f}\t"
            f"{min(values) / 1_000:.3f}\t{max(values) / 1_000:.3f}\t"
            f"{np.percentile(data, 10) / 1_000:.3f}\t"
            f"{np.percentile(data, 90) / 1_000:.3f}"
        )
    selected = _median(samples["selected"])
    candidate_time = _median(samples[candidate])
    numpy_time = _median(samples["numpy"])
    print(f"candidate/selected={candidate_time / selected:.6f}")
    print(f"numpy/candidate={numpy_time / candidate_time:.6f}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--n",
        dest="sizes",
        action="append",
        type=int,
        help="vector length; repeat to override defaults 100000 and 1000000",
    )
    parser.add_argument("--warmups", type=int, default=3)
    parser.add_argument(
        "--cycles",
        type=int,
        default=2,
        help="complete six-permutation cycles (default: 2)",
    )
    parser.add_argument(
        "--target-ms",
        type=float,
        default=25.0,
        help="target work per raw sample after calibration (default: 25)",
    )
    args = parser.parse_args(argv)
    sizes = tuple(args.sizes or DEFAULT_SIZES)
    if (
        any(n < 1 for n in sizes)
        or args.warmups < 1
        or args.cycles < 1
        or args.target_ms <= 0
    ):
        parser.error("n, warmups, cycles, and target-ms must all be positive")

    try:
        selected = _native_module()
        with tempfile.TemporaryDirectory(prefix="ppstats-t24-candidates-") as tmp:
            candidates = _build_candidates(Path(tmp))
            if not _correctness_gates(candidates):
                print("candidate correctness gate failed", file=sys.stderr)
                return 1

            print(
                "\nmethod: production source unchanged; PCG64 seed=20240728; "
                f"warmups={args.warmups}; cycles={args.cycles}; "
                f"six permutations/cycle; target={args.target_ms:g} ms"
            )
            for n in sizes:
                values = np.random.Generator(np.random.PCG64(SEED)).standard_normal(n)
                reference = math.fsum(values) / n
                for candidate in CANDIDATES:
                    functions = {
                        "selected": lambda values=values: selected.mean(values),
                        candidate: (
                            lambda candidate=candidate, values=values:
                            getattr(candidates, candidate)(values)
                        ),
                        "numpy": lambda values=values: np.mean(values),
                    }
                    _validate_timed_outputs(functions, reference)
                    samples, loops, orders = _measure_six_order(
                        functions,
                        warmups=args.warmups,
                        cycles=args.cycles,
                        target_ns=round(args.target_ms * 1_000_000),
                    )
                    _report_candidate(n, candidate, samples, loops, orders)
    except (NativeUnavailable, ValueError) as exc:
        print(f"summation-mean-candidates setup error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
