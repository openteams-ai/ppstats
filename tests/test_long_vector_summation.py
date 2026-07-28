"""T2.4b long-vector, non-finite, and dependent-kernel summation checks."""

from __future__ import annotations

import math
import warnings

import numpy as np
import pytest

from _accuracy import compare
from _summation_cases import (
    LONG_VECTOR_ATOL,
    LONG_VECTOR_RTOL,
    cancellation_gate,
    long_compatibility_vector,
    sumsq_growth,
    well_conditioned_mean_growth,
)
from ppstats._descriptive import (
    _mean,
    _sumsq,
    gmean,
    hmean,
    kurtosis,
    mean,
    moment,
    sem,
    skew,
    variance,
    zscore,
)


def assert_contract(got, expected, *, rtol=LONG_VECTOR_RTOL, atol=LONG_VECTOR_ATOL,
                    signed_zero=False):
    result = compare(got, expected, rtol=rtol, atol=atol,
                     check_signed_zero=signed_zero)
    assert result.passed, result.reason


EDGE_MATRIX = (
    ("empty", []),
    ("singleton", [5.0]),
    ("positive-zero-pair", [0.0, 0.0]),
    ("negative-zero-pair", [-0.0, -0.0]),
    ("positive-infinity", [float("inf")]),
    ("negative-infinity", [float("-inf")]),
    ("opposite-infinities", [float("inf"), float("-inf")]),
    ("nan-first", [float("nan"), 1.0]),
    ("nan-last", [1.0, float("nan")]),
    ("constant", [3.0, 3.0, 3.0]),
    ("same-infinities", [float("inf"), float("inf")]),
)


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
@pytest.mark.parametrize(
    "_case_id,values", EDGE_MATRIX, ids=[case_id for case_id, _ in EDGE_MATRIX]
)
def test_guarded_neumaier_edge_matrix_matches_numpy_sum(_case_id, values):
    """The mean helper's primary sum preserves all 11 NumPy sum outcomes."""
    expected = np.sum(np.asarray(values, dtype=float))
    if not values:
        # _mean deliberately retains the interpreted empty-vector exception.
        assert_contract(_sumsq([], 0.0), expected, rtol=0.0, atol=0.0, signed_zero=True)
        return
    got = _mean(values) * len(values)
    assert_contract(got, expected, rtol=0.0, atol=0.0, signed_zero=True)


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_t22_nonfinite_and_empty_pins_are_unchanged():
    assert mean([float("inf"), 1.0]) == float("inf")
    assert mean([float("-inf"), 1.0]) == float("-inf")
    assert math.isnan(mean([float("inf"), float("-inf")]))
    assert math.isnan(mean([float("nan"), 1.0]))
    assert math.copysign(1.0, mean([-0.0, -0.0])) == 1.0

    for kernel, args in (
        (mean, ([],)), (variance, ([],)), (gmean, ([],)), (hmean, ([],)),
        (moment, ([], 2)), (skew, ([],)), (kurtosis, ([],)), (sem, ([], 1)),
    ):
        with pytest.raises(ZeroDivisionError):
            kernel(*args)
    assert len(zscore([], 0)) == 0


def test_exact_long_cases_at_100k():
    assert_contract(
        mean(well_conditioned_mean_growth(100_000)),
        float.fromhex("0x1.4f8b588e468f0p-17"),
    )
    assert_contract(
        variance(sumsq_growth(100_000)),
        float.fromhex("0x1.4f8b588e468efp-16"),
    )
    assert_contract(
        mean(cancellation_gate()),
        float.fromhex("0x1.ffe5ca749c3b3p-1"), rtol=0.0, atol=0.0,
    )


@pytest.mark.long_vector
def test_exact_long_cases_at_1m():
    assert_contract(
        mean(well_conditioned_mean_growth(1_000_000)),
        float.fromhex("0x1.0c6f7a0bded8dp-20"), rtol=0.0, atol=0.0,
    )
    assert_contract(
        variance(sumsq_growth(1_000_000)),
        float.fromhex("0x1.0c6f7a0bded8cp-19"), rtol=0.0, atol=0.0,
    )


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_dependent_kernels_on_long_vector():
    values = np.asarray(long_compatibility_vector(100_000), dtype=float)
    ref_mean = np.mean(values)
    deviations = values - ref_mean
    ref_variance = np.mean(deviations * deviations)
    ref_moment = {order: np.mean(deviations ** order) for order in (2, 3, 4)}
    ref_skew = ref_moment[3] / (ref_moment[2] * np.sqrt(ref_moment[2]))
    ref_kurtosis = ref_moment[4] / (ref_moment[2] * ref_moment[2]) - 3.0

    assert_contract(mean(values), ref_mean)
    assert_contract(variance(values), ref_variance)
    for order in (2, 3, 4):
        assert_contract(moment(values, order), ref_moment[order])
    assert_contract(skew(values), ref_skew)
    assert_contract(kurtosis(values), ref_kurtosis)
    for ddof in (0, 1):
        ref_sem = np.sqrt(ref_variance / (len(values) - ddof))
        assert_contract(sem(values, ddof), ref_sem)
        ref_zscore = deviations / np.sqrt(ref_variance * len(values) / (len(values) - ddof))
        assert_contract(zscore(values, ddof), ref_zscore)


def test_gmean_hmean_regression_on_long_positive_vector():
    values = np.asarray(
        [1.0 + (i % 257) * 0.125 + (i % 11) * 2.0 ** -20 for i in range(100_000)],
        dtype=float,
    )
    assert_contract(gmean(values), np.exp(np.mean(np.log(values))))
    assert_contract(hmean(values), len(values) / np.sum(1.0 / values))
