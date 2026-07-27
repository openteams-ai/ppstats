#!/usr/bin/env python3
"""Exhaustively probe the continuous-distribution compatibility boundary.

Run after ``pixi run -e dev build-ext`` (and in an environment with SciPy)
to regenerate ``tests/_distribution_edge_registry.py``::

    pixi exec -e dev -s numpy -s "scipy=1.18.0" python \
        scripts/distribution_edge_probe.py --write

The value sets are deliberately role-based.  In particular, x values are
rebuilt for every (loc, scale) pair, so each kernel sees both sides of its
loc boundary and, for uniform, both sides of loc + scale.  The generated file
is a checked-in pin: running this probe is an explicit refresh, never a test
time dependency on SciPy.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Iterator
from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any


FAMILIES = ("norm", "logistic", "expon", "uniform", "laplace", "cauchy")
PDF_CDF_KERNELS = tuple(
    f"{family}_{method}" for family in FAMILIES for method in ("pdf", "cdf")
)
PPF_KERNELS = tuple(f"{family}_ppf" for family in FAMILIES)
KERNELS = PDF_CDF_KERNELS + PPF_KERNELS

# These are values by parameter role, not representatives selected per test.
SCALES = (-math.inf, -2.0, -0.0, 0.0, 1e-300, 2.0, math.inf, math.nan)
LOCS = (-math.inf, -0.0, 0.0, 0.5, math.inf, math.nan)
PPF_QS = (
    -math.inf,
    math.nextafter(0.0, -math.inf),
    -0.0,
    0.0,
    math.nextafter(0.0, math.inf),
    0.5,
    math.nextafter(1.0, -math.inf),
    1.0,
    math.nextafter(1.0, math.inf),
    math.inf,
    math.nan,
)


@dataclass(frozen=True)
class ProbeInput:
    """One exact kernel/input triple; floats retain zero signs in ``key``."""

    name: str
    inputs: tuple[float, float, float]

    @property
    def key(self) -> tuple[str, tuple[str, str, str]]:
        return self.name, tuple(float_token(value) for value in self.inputs)  # type: ignore[return-value]

    @property
    def case_id(self) -> str:
        value_role = "q" if self.name.endswith("_ppf") else "x"
        value, loc, scale = (float_token(item) for item in self.inputs)
        return f"{self.name}:{value_role}={value}:loc={loc}:scale={scale}"


def float_token(value: float) -> str:
    """A deterministic, signed-zero-preserving Python-float spelling."""

    if math.isnan(value):
        return "nan"
    if value == math.inf:
        return "+inf"
    if value == -math.inf:
        return "-inf"
    if value == 0.0:
        return "-0.0" if math.copysign(1.0, value) < 0.0 else "+0.0"
    return value.hex()


def float_from_token(token: str) -> float:
    if token == "nan":
        return math.nan
    if token == "+inf":
        return math.inf
    if token == "-inf":
        return -math.inf
    if token == "+0.0":
        return 0.0
    if token == "-0.0":
        return -0.0
    return float.fromhex(token)


def _unique(values: tuple[float, ...]) -> tuple[float, ...]:
    """Deduplicate only identical IEEE input spellings, including zero sign."""

    seen: set[str] = set()
    result: list[float] = []
    for value in values:
        token = float_token(value)
        if token not in seen:
            seen.add(token)
            result.append(value)
    return tuple(result)


def x_values(loc: float, scale: float) -> tuple[float, ...]:
    """Return the branch-straddling x set for one (loc, scale) pair."""

    upper = loc + scale
    return _unique((
        -math.inf,
        math.inf,
        math.nan,
        -0.0,
        0.0,
        loc,
        math.nextafter(loc, -math.inf),
        math.nextafter(loc, math.inf),
        math.nextafter(upper, -math.inf),
        upper,
        math.nextafter(upper, math.inf),
    ))


def exhaustive_inputs() -> tuple[ProbeInput, ...]:
    """The complete role-derived cross product, in stable order."""

    result: list[ProbeInput] = []
    for name in PDF_CDF_KERNELS:
        for loc in LOCS:
            for scale in SCALES:
                result.extend(ProbeInput(name, (x, loc, scale)) for x in x_values(loc, scale))
    for name in PPF_KERNELS:
        for loc in LOCS:
            for scale in SCALES:
                result.extend(ProbeInput(name, (q, loc, scale)) for q in PPF_QS)
    keys = [case.key for case in result]
    assert len(keys) == len(set(keys)), "generator emitted duplicate (kernel, inputs) pairs"
    return tuple(result)


def classify(call: Callable[[], Any]) -> tuple[str, str | None]:
    """Classify every observed execution through one canonical outcome path."""

    try:
        value = float(call())
    except Exception as exc:  # Pins retain the actual exception class.
        return "raises", type(exc).__name__
    if math.isnan(value):
        return "nan", None
    if value == math.inf:
        return "+inf", None
    if value == -math.inf:
        return "-inf", None
    return "value", float_token(value)


def _blocker(case: ProbeInput, outcome: tuple[str, str | None]) -> str | None:
    value, _loc, scale = case.inputs
    if math.isnan(scale) or math.isnan(value):
        return None
    if case.name.endswith("_ppf") and (value < 0.0 or value > 1.0):
        return "postpython#36: finite out-of-range q cannot compile to NaN"
    if not (scale > 0.0):
        return "postpython#36: finite invalid scale cannot compile to NaN"
    if outcome[0] in {"+inf", "-inf"} and case.name.endswith("_ppf"):
        return "postpython#36: true infinity endpoint unavailable"
    return None


def _render(rows: list[tuple[ProbeInput, tuple[str, str | None], tuple[str, str | None], tuple[str, str | None], str | None]]) -> str:
    lines = [
        '"""Generated by scripts/distribution_edge_probe.py; do not edit by hand."""',
        "",
        "# (kernel, (value-or-q, loc, scale) tokens, scipy, interpreted, native, blocker)",
        "EDGE_ROWS = (",
    ]
    for case, scipy, interpreted, native, blocker in rows:
        rendered_outcomes = ", ".join(repr(item) for item in (scipy, interpreted, native))
        lines.append(
            f"    ({case.name!r}, {tuple(float_token(value) for value in case.inputs)!r}, "
            f"{rendered_outcomes}, {blocker!r}),"
        )
    lines.extend(")\n")
    return "\n".join(lines)


def generate(output: Path) -> int:
    """Probe both ppstats modes and SciPy, then write the checked-in pins."""

    from ppstats import _distributions as interpreted
    import ppstats_native as native
    from scipy import stats

    rows = []
    for case in exhaustive_inputs():
        family, method = case.name.rsplit("_", 1)
        scipy = classify(lambda: getattr(getattr(stats, family), method)(
            case.inputs[0], loc=case.inputs[1], scale=case.inputs[2]
        ))
        observed_interpreted = classify(
            lambda: getattr(interpreted, case.name)(*case.inputs)
        )
        observed_native = classify(lambda: getattr(native, case.name)(*case.inputs))
        rows.append((case, scipy, observed_interpreted, observed_native, _blocker(case, scipy)))
    output.write_text(_render(rows), encoding="utf-8")
    return len(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--write",
        nargs="?",
        type=Path,
        default=Path("tests/_distribution_edge_registry.py"),
        const=Path("tests/_distribution_edge_registry.py"),
        help="generated registry path (default: tests/_distribution_edge_registry.py)",
    )
    args = parser.parse_args()
    count = generate(args.write)
    print(f"wrote {count} exhaustive distribution edge rows to {args.write}")


if __name__ == "__main__":
    main()
