"""Disposable POST sources for the T2.4c long-mean candidate probe.

This module is compiled directly by ``summation_mean_candidates.py``.  It is
not imported by ppstats and none of these kernels are part of the package API.
"""

from postyp import Array, Float64, Int64
from postpyc import guvectorize
from postpyc.math import fabs, isfinite


def _serial_unroll_sum(a: Array[Float64]) -> Float64:
    """Serial Neumaier arithmetic, four source additions per loop trip."""
    s: Float64 = 0.0
    c: Float64 = 0.0
    i: Int64 = 0
    n: Int64 = len(a)
    while i + 3 < n:
        x: Float64 = a[i]
        t: Float64 = s + x
        if fabs(s) >= fabs(x):
            c += (s - t) + x
        else:
            c += (x - t) + s
        s = t

        x = a[i + 1]
        t = s + x
        if fabs(s) >= fabs(x):
            c += (s - t) + x
        else:
            c += (x - t) + s
        s = t

        x = a[i + 2]
        t = s + x
        if fabs(s) >= fabs(x):
            c += (s - t) + x
        else:
            c += (x - t) + s
        s = t

        x = a[i + 3]
        t = s + x
        if fabs(s) >= fabs(x):
            c += (s - t) + x
        else:
            c += (x - t) + s
        s = t
        i += 4

    while i < n:
        x = a[i]
        t = s + x
        if fabs(s) >= fabs(x):
            c += (s - t) + x
        else:
            c += (x - t) + s
        s = t
        i += 1
    if not isfinite(s):
        return s
    return s + c


def _two_lane_sum(a: Array[Float64]) -> Float64:
    """Two independent Neumaier lanes with a guarded compensated merge."""
    s0: Float64 = 0.0
    c0: Float64 = 0.0
    s1: Float64 = 0.0
    c1: Float64 = 0.0
    i: Int64 = 0
    n: Int64 = len(a)
    while i + 1 < n:
        x: Float64 = a[i]
        t: Float64 = s0 + x
        if fabs(s0) >= fabs(x):
            c0 += (s0 - t) + x
        else:
            c0 += (x - t) + s0
        s0 = t

        x = a[i + 1]
        t = s1 + x
        if fabs(s1) >= fabs(x):
            c1 += (s1 - t) + x
        else:
            c1 += (x - t) + s1
        s1 = t
        i += 2

    if i < n:
        x = a[i]
        t = s0 + x
        if fabs(s0) >= fabs(x):
            c0 += (s0 - t) + x
        else:
            c0 += (x - t) + s0
        s0 = t

    # Merge every primary first: opposite infinities in different lanes must
    # still produce NaN.  A lane correction is meaningful only when that
    # lane's primary is finite.
    s: Float64 = s0
    c: Float64 = 0.0
    x = s1
    t = s + x
    if fabs(s) >= fabs(x):
        c += (s - t) + x
    else:
        c += (x - t) + s
    s = t
    if isfinite(s0):
        x = c0
        t = s + x
        if fabs(s) >= fabs(x):
            c += (s - t) + x
        else:
            c += (x - t) + s
        s = t
    if isfinite(s1):
        x = c1
        t = s + x
        if fabs(s) >= fabs(x):
            c += (s - t) + x
        else:
            c += (x - t) + s
        s = t
    if not isfinite(s):
        return s
    return s + c


def _four_lane_sum(a: Array[Float64]) -> Float64:
    """Four independent Neumaier lanes with a guarded compensated merge."""
    s0: Float64 = 0.0
    c0: Float64 = 0.0
    s1: Float64 = 0.0
    c1: Float64 = 0.0
    s2: Float64 = 0.0
    c2: Float64 = 0.0
    s3: Float64 = 0.0
    c3: Float64 = 0.0
    i: Int64 = 0
    n: Int64 = len(a)
    while i + 3 < n:
        x: Float64 = a[i]
        t: Float64 = s0 + x
        if fabs(s0) >= fabs(x):
            c0 += (s0 - t) + x
        else:
            c0 += (x - t) + s0
        s0 = t

        x = a[i + 1]
        t = s1 + x
        if fabs(s1) >= fabs(x):
            c1 += (s1 - t) + x
        else:
            c1 += (x - t) + s1
        s1 = t

        x = a[i + 2]
        t = s2 + x
        if fabs(s2) >= fabs(x):
            c2 += (s2 - t) + x
        else:
            c2 += (x - t) + s2
        s2 = t

        x = a[i + 3]
        t = s3 + x
        if fabs(s3) >= fabs(x):
            c3 += (s3 - t) + x
        else:
            c3 += (x - t) + s3
        s3 = t
        i += 4

    if i < n:
        x = a[i]
        t = s0 + x
        if fabs(s0) >= fabs(x):
            c0 += (s0 - t) + x
        else:
            c0 += (x - t) + s0
        s0 = t
    if i + 1 < n:
        x = a[i + 1]
        t = s1 + x
        if fabs(s1) >= fabs(x):
            c1 += (s1 - t) + x
        else:
            c1 += (x - t) + s1
        s1 = t
    if i + 2 < n:
        x = a[i + 2]
        t = s2 + x
        if fabs(s2) >= fabs(x):
            c2 += (s2 - t) + x
        else:
            c2 += (x - t) + s2
        s2 = t

    # All four primaries are merged before finite-only lane corrections.
    s: Float64 = s0
    c: Float64 = 0.0
    x = s1
    t = s + x
    if fabs(s) >= fabs(x):
        c += (s - t) + x
    else:
        c += (x - t) + s
    s = t
    x = s2
    t = s + x
    if fabs(s) >= fabs(x):
        c += (s - t) + x
    else:
        c += (x - t) + s
    s = t
    x = s3
    t = s + x
    if fabs(s) >= fabs(x):
        c += (s - t) + x
    else:
        c += (x - t) + s
    s = t

    if isfinite(s0):
        x = c0
        t = s + x
        if fabs(s) >= fabs(x):
            c += (s - t) + x
        else:
            c += (x - t) + s
        s = t
    if isfinite(s1):
        x = c1
        t = s + x
        if fabs(s) >= fabs(x):
            c += (s - t) + x
        else:
            c += (x - t) + s
        s = t
    if isfinite(s2):
        x = c2
        t = s + x
        if fabs(s) >= fabs(x):
            c += (s - t) + x
        else:
            c += (x - t) + s
        s = t
    if isfinite(s3):
        x = c3
        t = s + x
        if fabs(s) >= fabs(x):
            c += (s - t) + x
        else:
            c += (x - t) + s
        s = t
    if not isfinite(s):
        return s
    return s + c


@guvectorize([], "(n)->()")
def mean_serial_unroll(a: Array[Float64], out: Array[Float64]) -> None:
    out[0] = _serial_unroll_sum(a) / len(a)


@guvectorize([], "(n)->()")
def mean_two_lane(a: Array[Float64], out: Array[Float64]) -> None:
    out[0] = _two_lane_sum(a) / len(a)


@guvectorize([], "(n)->()")
def mean_four_lane(a: Array[Float64], out: Array[Float64]) -> None:
    out[0] = _four_lane_sum(a) / len(a)
