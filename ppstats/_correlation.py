"""Correlation statistics — ppstats._correlation

Public API
----------
pearsonr_statistic(x, y) — Pearson correlation coefficient    (n),(n)->()

Conventions
-----------
This module implements only the statistic component of ``scipy.stats.pearsonr``.
The p-value/result object, weighted variants, and ``nan_policy`` remain outside
this slice.

Algorithms
----------
Pearson's coefficient is computed with two-pass central moments.  The local
mean and sum-of-squares helpers mirror ``_descriptive`` because POST modules
cannot call underscore-private helpers across a module boundary.

Domain behavior
---------------
Constant or non-finite inputs yield NaN.  Finite nonconstant pairs of length
two return exact ``-1.0`` or ``1.0`` *within the double-precision-safe
magnitude range* (roughly a per-element deviation from the mean of
``1e-162`` to ``1e150``); outside that range the direct sum-of-squares
computation underflows or overflows before the length-two shortcut runs, and
this kernel yields NaN where scipy still returns an exact value (see
``docs/issues/ppstats-correlation-domain-boundary.md``).  A singleton input
also yields NaN in both modes (scipy raises ``ValueError`` for ``n < 2``; see
the same doc for why this is a domain choice, not the postpython#36 pattern).
Empty scalar reductions retain the interpreted/compiled NaN divergence
documented for POST Python (``docs/issues/ppstats-empty-vector-divergence.md``).
"""

from postyp import Array, Float64, Int64
from postpyc import guvectorize
from postpyc.math import fabs, isfinite, sqrt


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


def _cross_product_sum(
    x: Array[Float64], y: Array[Float64], mx: Float64, my: Float64
) -> Float64:
    """Guarded Neumaier sum of centered cross products."""
    s: Float64 = 0.0
    c: Float64 = 0.0
    for i in range(len(x)):
        value: Float64 = (x[i] - mx) * (y[i] - my)
        t: Float64 = s + value
        if fabs(s) >= fabs(value):
            c += (s - t) + value
        else:
            c += (value - t) + s
        s = t
    if not isfinite(s):
        return s
    return s + c


@guvectorize([], "(n),(n)->()")
def pearsonr_statistic(
    x: Array[Float64], y: Array[Float64], out: Array[Float64]
) -> None:
    """Pearson correlation coefficient of paired vectors x and y."""
    n: Int64 = len(x)
    mx: Float64 = _mean(x)
    my: Float64 = _mean(y)
    ssx: Float64 = _sumsq(x, mx)
    ssy: Float64 = _sumsq(y, my)

    if ssx == 0.0 or ssy == 0.0:
        out[0] = (ssx - ssx) / (ssx - ssx)
        return

    if not (isfinite(mx) and isfinite(my) and isfinite(ssx) and isfinite(ssy)):
        out[0] = (ssx - ssx) / (ssx - ssx)
        return

    if n == 2:
        sx: Float64 = 1.0 if x[1] - x[0] >= 0.0 else -1.0
        sy: Float64 = 1.0 if y[1] - y[0] >= 0.0 else -1.0
        out[0] = sx * sy
        return

    sp: Float64 = _cross_product_sum(x, y, mx, my)
    nf: Float64 = 1.0 * n
    r: Float64 = (sp / nf) / (sqrt(ssx / nf) * sqrt(ssy / nf))
    if isfinite(r):
        if r > 1.0:
            r = 1.0
        elif r < -1.0:
            r = -1.0
    out[0] = r


__all__ = ["pearsonr_statistic"]
