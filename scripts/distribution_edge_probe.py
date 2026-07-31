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
    1.0e-300,
    1.0e-100,
    1.0e-20,
    1.0e-17,
    1.0e-16,
    1.0e-15,
    1.0e-12,
    1.0e-10,
    1.0e-5,
    0.5,
    1.0 - 1.0e-5,
    1.0 - 1.0e-10,
    1.0 - 1.0e-12,
    1.0 - 1.0e-15,
    math.nextafter(1.0, -math.inf),
    1.0,
    math.nextafter(1.0, math.inf),
    math.inf,
    math.nan,
)

# Finite values far from every role-derived boundary catch arithmetic that
# infinity itself masks.  In particular, ``expon_*`` with a negative scale
# used to overflow for a large finite x in interpreted mode while C libm
# saturated in native mode.
_FINITE_EXTREMES = (-1.0e10, 1.0e10)

GENERAL_RTOL = 1.0e-12
GENERAL_ATOL = 1.0e-14
NORM_CDF_ATOL = 1.2e-7
NORM_PPF_ATOL_PER_SCALE = 2.5e-7

_SCALE_BLOCKER = "postpython#36: finite invalid scale cannot compile to NaN"
_Q_BLOCKER = "postpython#36: finite out-of-range q cannot compile to NaN"
_ENDPOINT_BLOCKER = "postpython#36: true infinity endpoint unavailable"
_NONFINITE_PARAMETER_BLOCKER = (
    "postpython#36: invalid non-finite parameter cannot compile to NaN"
)
_NDTRI_TAIL_BLOCKER = "ppspecial#11: ndtri valid-tail accuracy"
# The probabilities where ppspecial 0.1.2's ndtri is *observed* to leave the
# published envelope, listed literally rather than derived from a tail region.
# Deriving it would make the tag absorb any future regression at a probability
# that matches today, which is a new defect rather than this recorded debt; such
# a row must fail regeneration instead.  Every other member of ``PPF_QS`` —
# including the remaining tail values and 0.5 — stays unclassifiable.
_NDTRI_DEBT_QS = frozenset(
    {
        math.nextafter(0.0, math.inf),
        1.0e-300,
        1.0e-100,
        1.0e-20,
        1.0e-17,
        1.0e-16,
        1.0e-15,
        1.0e-12,
    }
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
        *_FINITE_EXTREMES,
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


def _within_tolerance(
    case: ProbeInput,
    observed: tuple[str, str | None],
    scipy: tuple[str, str | None],
) -> bool:
    """Whether an observed outcome is compatible with the pinned SciPy one."""

    if observed[0] != scipy[0]:
        return False
    if observed[0] != "value":
        return observed[1] == scipy[1]

    assert observed[1] is not None and scipy[1] is not None
    got = float_from_token(observed[1])
    reference = float_from_token(scipy[1])
    # Zero signs are compared, not numerically equated.  `-0.0 == +0.0` in
    # Python, so an ordinary equality short-circuit here would silently accept a
    # sign regression and leave the row unclassified -- which is how a
    # cauchy_ppf median regression at loc=-0.0 reached the artifact untagged.
    if got == 0.0 and reference == 0.0:
        return math.copysign(1.0, got) == math.copysign(1.0, reference)
    if got == reference:
        return True
    if not math.isfinite(got) or not math.isfinite(reference):
        return False

    rtol = GENERAL_RTOL
    scale = case.inputs[2]
    atol = NORM_CDF_ATOL if case.name == "norm_cdf" else GENERAL_ATOL
    if case.name == "norm_ppf" and math.isfinite(scale):
        atol = NORM_PPF_ATOL_PER_SCALE * abs(scale)
    if case.name in {"norm_cdf", "norm_ppf"}:
        rtol = 0.0
    return abs(got - reference) <= atol + rtol * abs(reference)


def _blocker(
    case: ProbeInput,
    scipy: tuple[str, str | None],
    interpreted: tuple[str, str | None],
    native: tuple[str, str | None],
) -> str | None:
    """Classify every beyond-tolerance SciPy difference, or reject it.

    The generated artifact is intentionally SciPy-free at test time, so this
    is the only point where a newly observed difference can enter it.  A tag
    must explain every mismatch in either execution mode; otherwise refresh
    fails instead of silently pinning unspecified behavior.
    """

    if _within_tolerance(case, interpreted, scipy) and _within_tolerance(
        case, native, scipy
    ):
        return None

    value, loc, scale = case.inputs

    # Each #36 tag says a NaN result cannot be compiled for an invalid input, so
    # it may only be worn where SciPy actually produces NaN or raises.  Without
    # this precondition the invalid-domain tags absorb any regression at an
    # input SciPy is perfectly happy with -- `scale=+inf` satisfies SciPy's
    # `scale > 0`, so those rows carry real reference values -- and #36 becomes
    # the catch-all that _NDTRI_DEBT_QS was deliberately narrowed to avoid.
    scipy_is_invalid = scipy[0] in {"nan", "raises"}

    # The endpoint tag is tested before the parameter-domain tags: a
    # ±1e308-vs-infinity difference is endpoint debt whatever loc and scale are,
    # and ordering it after them mislabels every infinite-loc endpoint row.
    uses_unbounded_endpoint = (
        case.name in {
            "norm_ppf", "logistic_ppf", "laplace_ppf", "cauchy_ppf",
        }
        or (case.name == "expon_ppf" and value == 1.0)
    )
    if (
        uses_unbounded_endpoint
        and value in (0.0, 1.0)
        and scipy[0] in {"-inf", "+inf"}
    ):
        return _ENDPOINT_BLOCKER
    if (
        case.name.endswith("_ppf")
        and math.isfinite(value)
        and (value < 0.0 or value > 1.0)
        and scipy_is_invalid
    ):
        return _Q_BLOCKER
    if math.isfinite(scale) and not (scale > 0.0) and scipy_is_invalid:
        return _SCALE_BLOCKER
    if (not math.isfinite(loc) or not math.isfinite(scale)) and scipy_is_invalid:
        return _NONFINITE_PARAMETER_BLOCKER
    if case.name == "norm_ppf" and value in _NDTRI_DEBT_QS:
        return _NDTRI_TAIL_BLOCKER
    raise RuntimeError(
        "unclassified beyond-tolerance SciPy difference: "
        f"{case.case_id}; scipy={scipy}, interpreted={interpreted}, native={native}"
    )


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
    lines.append(")")
    return "\n".join(lines) + "\n"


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
        rows.append((
            case,
            scipy,
            observed_interpreted,
            observed_native,
            _blocker(case, scipy, observed_interpreted, observed_native),
        ))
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
