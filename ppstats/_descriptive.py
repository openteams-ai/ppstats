"""Descriptive statistics — ppstats._descriptive

Public API
----------
mean(a)         — arithmetic mean                       (n)->()
variance(a)     — population variance (ddof = 0)        (n)->()
gmean(a)        — geometric mean                        (n)->()
hmean(a)        — harmonic mean                         (n)->()
moment(a, k)    — k-th central moment, integer k        (n),()->()
skew(a)         — Fisher–Pearson g1, biased             (n)->()
kurtosis(a)     — Fisher (excess) kurtosis, biased      (n)->()
sem(a, ddof)    — standard error of the mean            (n),()->()
zscore(a, ddof) — standardized values                   (n),()->(n)

Conventions
-----------
Boolean scipy modes are fixed to their scipy defaults: ``skew`` is the
biased Fisher–Pearson coefficient (``scipy.stats.skew(a)``), ``kurtosis``
is the biased Fisher/excess definition (``scipy.stats.kurtosis(a)``).
Numeric scipy parameters are ordinary positional inputs (like
ppspecial's ``polygamma(n, x)``): ``moment`` takes its order, ``sem``
and ``zscore`` take ``ddof``. scipy defaults are ``sem(a, 1)`` and
``zscore(a, 0)``.

``mean`` and ``variance`` mirror ``numpy.mean`` / ``numpy.var`` (scipy
has no top-level equivalents); they are exposed as public conveniences
and used as building blocks throughout.

Algorithms
----------
Definitional formulas with two-pass central moments (mean first, then
deviations). ``_mean`` uses guarded Neumaier compensated summation, scanning
every element and returning its primary sum directly when that sum is
non-finite (so opposite infinities still produce NaN). ``_sumsq`` uses
recursive blocked pairwise summation of its non-negative squared deviations.
skew and kurtosis use the corresponding pairwise power reductions. Indicative
interpreted T2.4b timings at n=10^6 put guarded mean at about 4.4x naive and
variance at about 0.81 s; this accuracy slice does not resolve the
mean-throughput objective.

Domain behavior
---------------
gmean/hmean: any negative element yields NaN; otherwise any zero
element yields 0.0 (matching scipy, including mixed zero/negative
input). moment computes negative orders as reciprocal powers, as
scipy does. skew/kurtosis/zscore of a constant vector are NaN.
NaN is produced arithmetically (0/0) because the reference compiler
cannot yet lower ``postpyc.math.NAN`` (upstream issue; see ROADMAP).
"""

from postyp import Array, Float64, Int64
from postpyc import guvectorize
from postpyc.math import exp, fabs, isfinite, log, sqrt


# ---------------------------------------------------------------------------
# Shared helpers (plain POST functions, compiled with the kernels)
# ---------------------------------------------------------------------------

_SUMSQ_PAIRWISE_CUTOFF = 128


def _neumaier_sum(a: Array[Float64]) -> Float64:
    """Guarded Neumaier sum of a 1-D view."""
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
    # Do not return early when s becomes infinite: a later opposite infinity
    # must still make the primary sum NaN.  The correction itself is undefined
    # around infinities, so it is only applied to a finite final primary sum.
    if not isfinite(s):
        return s
    return s + c


def _mean(a: Array[Float64]) -> Float64:
    """Arithmetic mean of a 1-D view."""
    return _neumaier_sum(a) / len(a)


def _sumsq_pairwise(
    a: Array[Float64], m: Float64, lo: Int64, hi: Int64
) -> Float64:
    """Blocked pairwise sum of squared deviations over ``[lo, hi)``."""
    if hi - lo <= _SUMSQ_PAIRWISE_CUTOFF:
        acc: Float64 = 0.0
        for i in range(lo, hi):
            d: Float64 = a[i] - m
            acc += d * d
        return acc
    mid: Int64 = lo + (hi - lo) // 2
    return _sumsq_pairwise(a, m, lo, mid) + _sumsq_pairwise(a, m, mid, hi)


def _sumsq(a: Array[Float64], m: Float64) -> Float64:
    """Sum of squared deviations from m."""
    return _sumsq_pairwise(a, m, 0, len(a))


def _sumpow_pairwise(
    a: Array[Float64], m: Float64, order: Int64, lo: Int64, hi: Int64
) -> Float64:
    """Blocked pairwise sum of positive-order central-deviation powers."""
    if hi - lo <= _SUMSQ_PAIRWISE_CUTOFF:
        acc: Float64 = 0.0
        for i in range(lo, hi):
            d: Float64 = a[i] - m
            p: Float64 = 1.0
            for _ in range(order):
                p *= d
            acc += p
        return acc
    mid: Int64 = lo + (hi - lo) // 2
    return (
        _sumpow_pairwise(a, m, order, lo, mid)
        + _sumpow_pairwise(a, m, order, mid, hi)
    )


# ---------------------------------------------------------------------------
# Means
# ---------------------------------------------------------------------------

@guvectorize([], "(n)->()")
def mean(a: Array[Float64], out: Array[Float64]) -> None:
    """Arithmetic mean: sum(a) / n.  Mirrors numpy.mean."""
    out[0] = _mean(a)


@guvectorize([], "(n)->()")
def gmean(a: Array[Float64], out: Array[Float64]) -> None:
    """Geometric mean: exp(mean(log(a))).

    Matches scipy.stats.gmean for the unweighted case: any negative
    element gives NaN; otherwise any zero element gives 0.0.
    """
    for i in range(len(a)):
        if a[i] < 0.0:
            out[0] = (a[i] - a[i]) / (a[i] - a[i])   # NaN
            return
    for i in range(len(a)):
        if a[i] == 0.0:
            out[0] = 0.0
            return
    acc: Float64 = 0.0
    for i in range(len(a)):
        acc += log(a[i])
    out[0] = exp(acc / len(a))


@guvectorize([], "(n)->()")
def hmean(a: Array[Float64], out: Array[Float64]) -> None:
    """Harmonic mean: n / sum(1/a).

    Matches scipy.stats.hmean for the unweighted case: any negative
    element gives NaN; otherwise any zero element gives 0.0.
    """
    for i in range(len(a)):
        if a[i] < 0.0:
            out[0] = (a[i] - a[i]) / (a[i] - a[i])   # NaN
            return
    for i in range(len(a)):
        if a[i] == 0.0:
            out[0] = 0.0
            return
    acc: Float64 = 0.0
    for i in range(len(a)):
        acc += 1.0 / a[i]
    out[0] = len(a) / acc


# ---------------------------------------------------------------------------
# Central moments
# ---------------------------------------------------------------------------

@guvectorize([], "(n)->()")
def variance(a: Array[Float64], out: Array[Float64]) -> None:
    """Population variance (ddof = 0): mean((a - mean(a))**2).

    Mirrors numpy.var; equals moment(a, 2). Two-pass algorithm.
    """
    m: Float64 = _mean(a)
    out[0] = _sumsq(a, m) / len(a)


@guvectorize([], "(n),()->()")
def moment(a: Array[Float64], order: Int64, out: Array[Float64]) -> None:
    """k-th central moment: mean((a - mean(a))**k) for integer k.

    moment(a, 0) == 1.0 and moment(a, 1) == 0.0 by definition; like scipy,
    these are returned exactly rather than computed (numerically summing
    the deviations leaves cancellation residue, e.g. for [1e20, 1, 1]).
    Negative orders are reciprocal powers, as in scipy: a zero deviation
    then yields inf/NaN.
    """
    if order == 0:
        out[0] = 1.0
        return
    if order == 1:
        out[0] = 0.0
        return
    m: Float64 = _mean(a)
    if order == 2:
        out[0] = _sumsq(a, m) / len(a)
        return
    if order > 0:
        out[0] = _sumpow_pairwise(a, m, order, 0, len(a)) / len(a)
        return
    acc: Float64 = 0.0
    for i in range(len(a)):
        d: Float64 = a[i] - m
        p: Float64 = 1.0
        for _ in range(0 - order):
            p *= d
        acc += 1.0 / p
    out[0] = acc / len(a)


# ---------------------------------------------------------------------------
# Shape statistics
# ---------------------------------------------------------------------------

@guvectorize([], "(n)->()")
def skew(a: Array[Float64], out: Array[Float64]) -> None:
    """Fisher–Pearson coefficient of skewness g1 = m3 / m2**1.5 (biased).

    Matches scipy.stats.skew(a) with the default bias=True. A constant
    input yields NaN (0/0).
    """
    m: Float64 = _mean(a)
    m2: Float64 = _sumsq(a, m) / len(a)
    m3: Float64 = _sumpow_pairwise(a, m, 3, 0, len(a)) / len(a)
    out[0] = m3 / (m2 * sqrt(m2))


@guvectorize([], "(n)->()")
def kurtosis(a: Array[Float64], out: Array[Float64]) -> None:
    """Fisher (excess) kurtosis g2 = m4 / m2**2 - 3 (biased).

    Matches scipy.stats.kurtosis(a) with the defaults fisher=True,
    bias=True. A constant input yields NaN (0/0).
    """
    m: Float64 = _mean(a)
    m2: Float64 = _sumsq(a, m) / len(a)
    m4: Float64 = _sumpow_pairwise(a, m, 4, 0, len(a)) / len(a)
    out[0] = m4 / (m2 * m2) - 3.0


# ---------------------------------------------------------------------------
# Standard error / standardization
# ---------------------------------------------------------------------------

@guvectorize([], "(n),()->()")
def sem(a: Array[Float64], ddof: Int64, out: Array[Float64]) -> None:
    """Standard error of the mean: sqrt(var(a, ddof) / n).

    scipy default is sem(a, 1); ddof = 0 gives the population form.
    """
    m: Float64 = _mean(a)
    ss: Float64 = _sumsq(a, m)
    n: Float64 = 1.0 * len(a)
    out[0] = sqrt(ss / (n - ddof) / n)


@guvectorize([], "(n),()->(n)")
def zscore(a: Array[Float64], ddof: Int64, out: Array[Float64]) -> None:
    """Standardized values: (a - mean(a)) / std(a, ddof).

    scipy default is zscore(a, 0). A constant input yields NaN (0/0).
    """
    # Empty input: nothing to standardize. Return the empty output before
    # _mean divides by len(a); interpreted mode would otherwise raise
    # ZeroDivisionError while compiled/native and scipy return an empty
    # array. Unlike the scalar reductions, this needs no NaN sentinel, so
    # it is safe to fix now (the scalar-empty NaN parity is gated on
    # postpython #36; see docs/issues/ppstats-empty-vector-divergence.md).
    if len(a) == 0:
        return
    m: Float64 = _mean(a)
    ss: Float64 = _sumsq(a, m)
    n: Float64 = 1.0 * len(a)
    s: Float64 = sqrt(ss / (n - ddof))
    for i in range(len(a)):
        out[i] = (a[i] - m) / s
