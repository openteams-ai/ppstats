"""Deterministic T2.4b summation contracts.

The exact cases use only procedural inputs and hardcoded scalar references
derived with rational/dyadic arithmetic.  The compatibility cases retain the
existing hardcoded NumPy/SciPy 1.18 reference values; no SciPy import is
needed to run them.
"""

from __future__ import annotations

from dataclasses import dataclass
from collections.abc import Callable
from typing import Any

from _accuracy import AccuracyCase


EXACT = "exact"
COMPATIBILITY = "compatibility"
LONG_VECTOR_RTOL = 5e-14
LONG_VECTOR_ATOL = 0.0
ZERO_REFERENCE_ATOL = 1e-14

# This random-vector contract is deliberately pinned, including the NumPy
# implementation used to produce the hardcoded NumPy 2.5.1 references below.
DEPENDENT_RNG_ALGORITHM = "numpy.random.PCG64"
DEPENDENT_RNG_SEED = 20_240_728
DEPENDENT_NUMPY_VERSION = "2.5.1"


def _hardcoded_only(*_args: Any, **_kwargs: Any) -> Any:
    """AccuracyCase adapter placeholder: these contracts never use SciPy."""
    raise RuntimeError("T2.4b summation contracts use hardcoded references only")


def well_conditioned_mean_growth(n: int) -> list[float]:
    """One 1.0 followed by ``n - 1`` copies of 2**-53."""
    if n < 1:
        raise ValueError("n must be positive")
    return [1.0] + [2.0 ** -53] * (n - 1)


def sumsq_growth(n: int) -> list[float]:
    """[1, -1] followed by symmetric +/- 2**-26 pairs."""
    if n < 2 or n % 2:
        raise ValueError("n must be an even integer of at least 2")
    pair = [2.0 ** -26, -(2.0 ** -26)]
    return [1.0, -1.0] + pair * ((n - 2) // 2)


def cancellation_gate() -> list[float]:
    """The exact Neumaier selection gate from the T2.4 decision."""
    return [1.0e16] + [1.0] * 10_000 + [-1.0e16]


def long_compatibility_vector(n: int) -> list[float]:
    """Pinned PCG64 normal vector used by dependent-kernel accuracy checks."""
    import numpy as np

    return np.random.Generator(np.random.PCG64(DEPENDENT_RNG_SEED)).standard_normal(n) * 1.0e6


def skewed_tail_growth(n: int) -> list[float]:
    """One ``1.0`` followed by ``n - 1`` copies of ``2**-27``.

    Chosen so the *odd* central-moment sum has enough dynamic range that naive
    accumulation exceeds the long-vector contract while blocked pairwise stays
    well inside it. At n=100000, order 3: naive 8.0e-14, pairwise 2.4e-16.
    """
    return [1.0] + [2.0 ** -27] * (n - 1)


def signed_tail_growth(n: int) -> list[float]:
    """``[1, -1]`` then symmetric ``±2**-13`` pairs.

    The order-4 companion to :func:`skewed_tail_growth`: all quartic terms are
    positive, so the sum is long and ill-conditioned. At n=100000, order 4:
    naive 1.1e-11, pairwise 1.1e-14.
    """
    return [1.0, -1.0] + [2.0 ** -13, -(2.0 ** -13)] * ((n - 2) // 2)


def long_positive_regression_vector(n: int) -> list[float]:
    """A non-random positive vector for gmean/hmean functional regression."""
    period = (1.0, 2.0, 4.0, 8.0)
    return [period[i % len(period)] for i in range(n)]


@dataclass(frozen=True)
class SummationCase:
    """A labelled hardcoded reduction contract for summation reporting."""

    case_id: str
    label: str
    name: str
    input_factory: Callable[[], tuple[Any, ...]]
    expected: Any
    domain: str
    rtol: float = LONG_VECTOR_RTOL
    atol: float = LONG_VECTOR_ATOL

    def accuracy_case(self) -> AccuracyCase:
        """Materialize the case only when a report/test elects to run it."""
        return AccuracyCase(
            self.name, "descriptive", self.input_factory(), self.expected,
            "hardcoded", _hardcoded_only, self.domain, self.rtol, self.atol,
        )


def _case(
    case_id: str,
    label: str,
    name: str,
    input_factory: Callable[[], tuple[Any, ...]],
    expected: Any,
    domain: str,
    *,
    rtol: float = LONG_VECTOR_RTOL,
    atol: float = LONG_VECTOR_ATOL,
) -> SummationCase:
    return SummationCase(
        case_id,
        label,
        name, input_factory, expected, domain, rtol, atol,
    )


# These values are intentionally verbatim from target-2-summation-decision.md.
EXACT_CASES: tuple[SummationCase, ...] = (
    _case(
        "mean-growth-n1000000", EXACT, "mean",
        lambda: (well_conditioned_mean_growth(1_000_000),),
        float.fromhex("0x1.0c6f7a0bded8dp-20"),
        "exact dyadic mean growth; n=1000000", rtol=0.0, atol=0.0,
    ),
    _case(
        "sumsq-growth-n1000000", EXACT, "variance",
        lambda: (sumsq_growth(1_000_000),),
        float.fromhex("0x1.0c6f7a0bded8cp-19"),
        # Blocked pairwise is not bit-exact: its tree rounding is permitted
        # 5e-14 relative error against this exact dyadic reference.
        "exact dyadic population variance; n=1000000", rtol=5e-14, atol=0.0,
    ),
    # Higher-order companions to the variance case.  The dependent-kernel
    # compatibility vector is structurally exact, so naive accumulation passes
    # it; these two are constructed so it does not, giving moment orders 3 and 4
    # (and hence skew/kurtosis) a contract that actually discriminates blocked
    # pairwise from naive.  References are exact central moments about the exact
    # rational mean, correctly rounded — derived with fractions.Fraction, not by
    # float summation and not from SciPy.
    _case(
        "moment3-skewed-tail-n100000", EXACT, "moment",
        lambda: (skewed_tail_growth(100_000), 3),
        float.fromhex("0x1.4f88c45c87140p-17"),
        "exact order-3 central moment; n=100000 (naive 8.0e-14 vs "
        "pairwise 2.4e-16)", rtol=5e-14, atol=0.0,
    ),
    _case(
        "moment4-signed-tail-n100000", EXACT, "moment",
        lambda: (signed_tail_growth(100_000), 4),
        float.fromhex("0x1.4f8b588e468efp-16"),
        "exact order-4 central moment; n=100000 (naive 1.1e-11 vs "
        "pairwise 1.1e-14)", rtol=5e-14, atol=0.0,
    ),
    _case(
        "mean-cancellation-gate", EXACT, "mean",
        lambda: (cancellation_gate(),),
        float.fromhex("0x1.ffe5ca749c3b3p-1"),
        "exact sum=10000 over 10002 values", rtol=0.0, atol=0.0,
    ),
)


# Short, pinned compatibility cases preserve the published baseline semantics.
_A1 = (1.0, 2.0, 3.0, 4.0, 5.0)
_A2 = (1.0, 2.0, 3.0, 4.0, 10.0)
_A3 = (0.5, 1.5, 2.5, 3.5, 4.5, 10.0)
COMPATIBILITY_CASES: tuple[SummationCase, ...] = (
    _case("mean-baseline", COMPATIBILITY, "mean", lambda: (_A3,), 3.75,
          "hardcoded numpy.mean baseline", rtol=1e-12, atol=1e-14),
    _case("variance-baseline", COMPATIBILITY, "variance", lambda: (_A3,), 9.479166666666666,
          "hardcoded numpy.var baseline", rtol=1e-12, atol=1e-14),
    _case("moment-2-baseline", COMPATIBILITY, "moment", lambda: (_A2, 2), 10.0,
          "hardcoded scipy.stats.moment baseline", rtol=1e-12, atol=1e-14),
    _case("moment-3-baseline", COMPATIBILITY, "moment", lambda: (_A2, 3), 36.0,
          "hardcoded scipy.stats.moment baseline", rtol=1e-12, atol=1e-14),
    _case("moment-4-baseline", COMPATIBILITY, "moment", lambda: (_A2, 4), 278.8,
          "hardcoded scipy.stats.moment baseline", rtol=1e-12, atol=1e-14),
    _case("skew-baseline", COMPATIBILITY, "skew", lambda: (_A3,), 1.124304844072362,
          "hardcoded scipy.stats.skew baseline", rtol=1e-12, atol=1e-14),
    _case("kurtosis-baseline", COMPATIBILITY, "kurtosis", lambda: (_A3,), 0.08987320371935814,
          "hardcoded scipy.stats.kurtosis baseline", rtol=1e-12, atol=1e-14),
    _case("sem-ddof0-baseline", COMPATIBILITY, "sem", lambda: (_A3, 0), 1.256925260749863,
          "hardcoded scipy.stats.sem baseline", rtol=1e-12, atol=1e-14),
    _case("sem-ddof1-baseline", COMPATIBILITY, "sem", lambda: (_A3, 1), 1.3768926368215257,
          "hardcoded scipy.stats.sem baseline", rtol=1e-12, atol=1e-14),
    _case("zscore-baseline", COMPATIBILITY, "zscore", lambda: (_A1, 0),
          (-1.4142135623730951, -0.7071067811865476, 0.0,
           0.7071067811865476, 1.4142135623730951),
          "hardcoded scipy.stats.zscore baseline", rtol=1e-12, atol=1e-14),
    _case("gmean-regression", COMPATIBILITY, "gmean", lambda: (_A3,), 2.5805580817082,
          "hardcoded scipy.stats.gmean regression", rtol=1e-12, atol=1e-14),
    _case("hmean-regression", COMPATIBILITY, "hmean", lambda: (_A3,), 1.632829373650108,
          "hardcoded scipy.stats.hmean regression", rtol=1e-12, atol=1e-14),
)


SUMMATION_CASES = EXACT_CASES + COMPATIBILITY_CASES
