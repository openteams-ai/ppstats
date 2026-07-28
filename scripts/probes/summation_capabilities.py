"""POST/postpyc capability probes for the T2.4 summation decision.

Each probe is a minimal standalone POST source string exercising exactly one
language or compiler capability that a candidate summation strategy needs.
Probes are written to a temp directory and compiled with ``postpyc.build``;
the recorded outcome distinguishes checking/lowering failures (``BuildError``)
from other errors.

Run: ``python scripts/probes/summation_capabilities.py``
Exit status is 0 when every probe's outcome matches its recorded expectation,
1 otherwise — so a compiler change that silently gains or loses a capability
fails loudly instead of going unnoticed.

Findings are written up in ``docs/target-2-summation-capabilities.md``.
"""

import sys
import tempfile
from pathlib import Path

from postpyc.build import build_file, BuildError
import ppspecial

PPSPECIAL_ROOT = Path(ppspecial.__file__).resolve().parent.parent

# Each entry: name, expectation ("compiles" | "fails"), source, why it matters.
PROBES = [
    (
        "recursion",
        "compiles",
        """
from postyp import Array, Float64, Int64
from postpyc import guvectorize


def _rsum(a: Array[Float64], lo: Int64, hi: Int64) -> Float64:
    if hi - lo <= 8:
        acc: Float64 = 0.0
        for i in range(lo, hi):
            acc += a[i]
        return acc
    mid: Int64 = lo + (hi - lo) // 2
    return _rsum(a, lo, mid) + _rsum(a, mid, hi)


@guvectorize([], "(n)->()")
def s(a: Array[Float64], out: Array[Float64]) -> None:
    out[0] = _rsum(a, 0, len(a))
""",
        "Recursive pairwise summation needs self-calls and dynamic range bounds.",
    ),
    (
        "while_loop",
        "compiles",
        """
from postyp import Array, Float64
from postpyc import guvectorize


@guvectorize([], "(n)->()")
def s(a: Array[Float64], out: Array[Float64]) -> None:
    acc: Float64 = 0.0
    i: int = 0
    while i < len(a):
        acc += a[i]
        i += 1
    out[0] = acc
""",
        "Iterative carry-propagation variants need while loops.",
    ),
    (
        "local_array_attribute",
        "fails",
        """
from postyp import Array, Float64
from postpyc import guvectorize
import numpy as np


@guvectorize([], "(n)->()")
def s(a: Array[Float64], out: Array[Float64]) -> None:
    buf = np.zeros(64)
    acc: Float64 = 0.0
    for i in range(len(a)):
        buf[i % 64] += a[i]
    for j in range(64):
        acc += buf[j]
    out[0] = acc
""",
        "Bottom-up/streaming pairwise would need a local workspace. PP900.",
    ),
    (
        "local_array_named_import",
        "fails",
        """
from postyp import Array, Float64
from postpyc import guvectorize
from numpy import zeros


@guvectorize([], "(n)->()")
def s(a: Array[Float64], out: Array[Float64]) -> None:
    buf: Array[Float64] = zeros(64)
    acc: Float64 = 0.0
    for i in range(len(a)):
        buf[i % 64] += a[i]
    for j in range(64):
        acc += buf[j]
    out[0] = acc
""",
        "The PP900 hint suggests importing by name; numpy itself cannot be "
        "ingested by POST (PP008), so no workspace route exists.",
    ),
    (
        "isfinite",
        "compiles",
        """
from postyp import Array, Float64
from postpyc import guvectorize
from postpyc.math import isfinite


@guvectorize([], "(n)->()")
def s(a: Array[Float64], out: Array[Float64]) -> None:
    out[0] = 1.0 if isfinite(a[0]) else 0.0
""",
        "Compensated summation must skip its correction term when the running "
        "sum is non-finite, or inf input yields NaN. Avoids #36's NAN/INF.",
    ),
    (
        "neumaier_guarded",
        "compiles",
        """
from postyp import Array, Float64
from postpyc import guvectorize
from postpyc.math import fabs, isfinite


def _nsum(a: Array[Float64]) -> Float64:
    s: Float64 = 0.0
    c: Float64 = 0.0
    for i in range(len(a)):
        x: Float64 = a[i]
        t: Float64 = s + x
        if fabs(s) >= fabs(x):
            c += (s - t) + x
        else:
            c += (x - t) + s
        s = t
    if not isfinite(s):
        return s
    return s + c


@guvectorize([], "(n)->()")
def s(a: Array[Float64], out: Array[Float64]) -> None:
    out[0] = _nsum(a)
""",
        "The full guarded Neumaier candidate, end to end.",
    ),
]


def main() -> int:
    out_dir = Path(tempfile.mkdtemp(prefix="ppstats-probe-"))
    src_dir = out_dir / "src"
    src_dir.mkdir()
    mismatches = []

    for name, expected, source, why in PROBES:
        path = src_dir / f"probe_{name}.py"
        path.write_text(source.lstrip())
        try:
            build_file(
                path,
                output=out_dir / f"{name}.so",
                search_paths=[PPSPECIAL_ROOT],
            )
            actual, detail = "compiles", ""
        except BuildError as exc:
            actual = "fails"
            diags = [ln.strip() for ln in str(exc).splitlines()[1:] if ln.strip()]
            detail = diags[0] if diags else str(exc).strip()

        ok = actual == expected
        if not ok:
            mismatches.append((name, expected, actual))
        print(f"  {name:26s} {actual:9s} {'OK' if ok else '*** UNEXPECTED ***'}")
        print(f"      {why}")
        if detail:
            print(f"      -> {detail}")

    if mismatches:
        print(f"\n{len(mismatches)} probe(s) did not match expectations:")
        for name, expected, actual in mismatches:
            print(f"  {name}: expected {expected}, got {actual}")
        return 1

    print(f"\nAll {len(PROBES)} probes matched recorded expectations.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
