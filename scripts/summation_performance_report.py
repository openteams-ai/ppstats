#!/usr/bin/env python
"""Machine-enforced native T2.4 performance report.

Metric 1 is a hard regression guard: at both configured long-vector sizes,
the selected native mean may take no more than 3.0 times a native naive
baseline compiled by the same postpyc toolchain.  The script exits nonzero
only for that guard (or an unusable native setup).

Metric 2, NumPy time / selected-native time, is the T2.4 throughput goal.
It is deliberately diagnostic: no ratio has been promised as an acceptance
threshold, so a report cannot turn ordinary benchmark variance into a flaky
failure.  The reported method is fixed and uses position-balanced median
samples.

Run after ``python scripts/build_ext.py``:
``python scripts/summation_performance_report.py``.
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

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = Path(__file__).resolve().parent
for search_path in (ROOT, SCRIPTS):
    if str(search_path) not in sys.path:
        sys.path.insert(0, str(search_path))

from summation_report import NativeUnavailable, _native_module  # noqa: E402


SIZES = (100_000, 1_000_000)
SEED = 20_240_728
HARD_MAX_SELECTED_OVER_NAIVE = 3.0

# This reproduces the pre-T2.4b native mean shape: a static scalar helper
# called by a gufunc kernel.  Keeping it in a temporary, separately compiled
# module means the public ppstats extension remains exactly its production API.
_NAIVE_SOURCE = """\
from postyp import Array, Float64
from postpyc import guvectorize


def _naive_sum(a: Array[Float64]) -> Float64:
    s: Float64 = 0.0
    for i in range(len(a)):
        s += a[i]
    return s


def _mean_naive(a: Array[Float64]) -> Float64:
    return _naive_sum(a) / len(a)


@guvectorize([], "(n)->()")
def mean_naive(a: Array[Float64], out: Array[Float64]) -> None:
    out[0] = _mean_naive(a)
"""


def _build_native_naive_baseline(work_dir: Path) -> Any:
    """Compile and import the same-toolchain native naive mean baseline."""
    from postpyc.build import BuildError, build_file

    # The workspace sandbox can make the user's default ccache read-only.
    # This is only a compiler cache; keep this report's transient cache local
    # to the system temp area without overriding an explicit user choice.
    os.environ.setdefault(
        "CCACHE_DIR",
        str(Path(tempfile.gettempdir()) / "ppstats-t24-ccache"),
    )
    source = work_dir / "naive_baseline.py"
    source.write_text(_NAIVE_SOURCE)
    module_name = "ppstats_t24_naive_baseline"
    extension = work_dir / f"{module_name}{sysconfig.get_config_var('EXT_SUFFIX')}"
    try:
        built = build_file(
            source,
            ext_module=True,
            module_name=module_name,
            output=extension,
        )
    except BuildError as exc:
        raise NativeUnavailable(
            "could not compile the temporary native naive baseline: "
            + str(exc).splitlines()[0]
        ) from exc
    spec = importlib.util.spec_from_file_location(module_name, str(built))
    if spec is None or spec.loader is None:
        raise NativeUnavailable(f"could not load baseline extension {built}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _elapsed_per_call(fn: Callable[[], object], loops: int) -> float:
    start = perf_counter_ns()
    for _ in range(loops):
        fn()
    return (perf_counter_ns() - start) / loops


def _validate_timed_outputs(
    functions: dict[str, Callable[[], object]], reference: float
) -> None:
    """Reject broken or no-op kernels before collecting timing samples."""
    for name, fn in functions.items():
        raw = fn()
        # A 0-d ndarray satisfies `shape == ()` but is not the scalar the timed
        # contract describes, so require an actual scalar rather than coercing.
        if not isinstance(raw, (float, int, np.floating, np.integer)):
            raise NativeUnavailable(
                f"{name} returned {type(raw).__name__}, expected a scalar"
            )
        got = float(raw)
        if not math.isfinite(got) or not math.isclose(
            got, reference, rel_tol=1e-10, abs_tol=1e-15
        ):
            raise NativeUnavailable(
                f"{name} output validation failed: got {got!r}, "
                f"math.fsum reference {reference!r}"
            )


def _measure_interleaved(
    functions: dict[str, Callable[[], object]], *, warmups: int, samples: int,
    target_ns: int,
) -> tuple[dict[str, list[float]], dict[str, int]]:
    """Collect samples through every permutation of the three timers.

    Each timer gets a short warmup, then a one-call calibration that chooses a
    loop count near ``target_ns``.  A complete six-sample cycle puts selected,
    naive, and NumPy in each timing position exactly twice.
    """
    for fn in functions.values():
        for _ in range(warmups):
            fn()

    loops = {
        name: max(1, math.ceil(target_ns / max(_elapsed_per_call(fn, 1), 1.0)))
        for name, fn in functions.items()
    }
    results = {name: [] for name in functions}
    names = tuple(functions)
    orders = tuple(permutations(names))
    for sample in range(samples):
        order = orders[sample % len(orders)]
        for name in order:
            results[name].append(_elapsed_per_call(functions[name], loops[name]))
    return results, loops


def _median(samples: list[float]) -> float:
    return float(np.median(np.asarray(samples, dtype=float)))


def _print_metric(
    n: int, samples: dict[str, list[float]], loops: dict[str, int]
) -> bool:
    selected = _median(samples["selected"])
    naive = _median(samples["naive"])
    numpy_mean = _median(samples["numpy"])
    selected_over_naive = selected / naive
    numpy_over_selected = numpy_mean / selected
    hard_ok = selected_over_naive <= HARD_MAX_SELECTED_OVER_NAIVE

    print(f"n={n}")
    print("  kernel\tmedian us\tmin..max us\tloops/sample")
    for name in ("selected", "naive", "numpy"):
        values = samples[name]
        print(
            f"  {name}\t{_median(values) / 1_000:.3f}\t"
            f"{min(values) / 1_000:.3f}..{max(values) / 1_000:.3f}\t{loops[name]}"
        )
    print(
        "  metric-1 selected/native-naive = "
        f"{selected_over_naive:.3f}x (hard <= {HARD_MAX_SELECTED_OVER_NAIVE:.1f}x): "
        f"{'PASS' if hard_ok else 'FAIL'}"
    )
    print(
        "  metric-2 numpy/selected-native = "
        f"{numpy_over_selected:.3f}x (diagnostic throughput goal; no hard threshold)"
    )
    return hard_ok


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--warmups", type=int, default=3)
    parser.add_argument("--samples", type=int, default=12)
    parser.add_argument(
        "--target-ms", type=float, default=100.0,
        help=(
            "target timed work per sample and kernel after calibration "
            "(default: 100)"
        ),
    )
    args = parser.parse_args(argv)
    if (
        args.warmups < 1
        or args.samples < 6
        or args.samples % 6 != 0
        or args.target_ms <= 0
    ):
        parser.error(
            "warmups >= 1, samples >= 6 divisible by 6, and target-ms > 0 "
            "are required"
        )

    try:
        selected_module = _native_module()
        with tempfile.TemporaryDirectory(prefix="ppstats-t24-perf-") as tmp:
            naive_module = _build_native_naive_baseline(Path(tmp))
            print(
                "method: PCG64 seed=20240728; contiguous float64 normals; "
                f"warmups={args.warmups}; samples={args.samples}; "
                f"target={args.target_ms:g} ms; all six selected/naive/numpy orders"
            )
            passed = True
            for n in SIZES:
                values = np.random.Generator(np.random.PCG64(SEED)).standard_normal(n)
                functions = {
                    "selected": lambda values=values: selected_module.mean(values),
                    "naive": lambda values=values: naive_module.mean_naive(values),
                    "numpy": lambda values=values: np.mean(values),
                }
                _validate_timed_outputs(functions, math.fsum(values) / n)
                samples, loops = _measure_interleaved(
                    functions,
                    warmups=args.warmups,
                    samples=args.samples,
                    target_ns=round(args.target_ms * 1_000_000),
                )
                passed = _print_metric(n, samples, loops) and passed
    except NativeUnavailable as exc:
        print(f"summation-performance-report setup error: {exc}", file=sys.stderr)
        return 2
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
