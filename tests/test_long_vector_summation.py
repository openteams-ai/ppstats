"""T2.4b long-vector, non-finite, and dependent-kernel summation checks."""

from __future__ import annotations

import math
import numpy as np
import pytest

from _accuracy import compare
from _summation_cases import (
    LONG_VECTOR_ATOL,
    LONG_VECTOR_RTOL,
    DEPENDENT_NUMPY_VERSION,
    cancellation_gate,
    long_compatibility_vector,
    long_positive_regression_vector,
    sumsq_growth,
    well_conditioned_mean_growth,
)
from ppstats._descriptive import (
    _mean,
    _neumaier_sum,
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
        assert_contract(_neumaier_sum([]), expected, rtol=0.0, atol=0.0,
                        signed_zero=True)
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
        float.fromhex("0x1.4f8b588e468f0p-17"), rtol=LONG_VECTOR_RTOL, atol=0.0,
    )
    assert_contract(
        variance(sumsq_growth(100_000)),
        float.fromhex("0x1.4f8b588e468efp-16"), rtol=LONG_VECTOR_RTOL, atol=0.0,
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
        # Pairwise-tree rounding is allowed; unlike guarded Neumaier's mean,
        # this exact dyadic reference is not a bit-exact implementation pin.
        float.fromhex("0x1.0c6f7a0bded8cp-19"), rtol=LONG_VECTOR_RTOL, atol=0.0,
    )


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_dependent_kernels_on_long_vector():
    # References are hardcoded from NumPy 2.5.1 on a PCG64(seed=20240728)
    # standard_normal(100000) * 1e6 vector.  The version pin stops an RNG or
    # NumPy algorithm change from silently changing this contract.
    assert np.__version__ == DEPENDENT_NUMPY_VERSION
    values = np.asarray(long_compatibility_vector(100_000), dtype=float)
    ref_mean = 3082.7659421819494                     # np.mean(values)
    ref_variance = 995169456820.2128                  # np.var(values)
    ref_moment = {
        2: 995169456820.2128,                         # np.mean((values - mean)**2)
        3: -5189133150531576.0,                       # np.mean((values - mean)**3)
        4: 2.9354865528953533e24,                     # np.mean((values - mean)**4)
    }
    ref_skew = -0.005226960967113793                  # scipy.stats.skew(values)
    ref_kurtosis = -0.03594663523137953               # scipy.stats.kurtosis(values)
    ref_sem = {0: 3154.630654799723, 1: 3154.646428071296}
    ref_zscore = {
        0: (-1.0094197922552788, 0.7049206823946792, -0.9006028067925842),
        1: (-1.0094147451436997, 0.7049171577824557, -0.9005983037672927),
    }

    assert_contract(mean(values), ref_mean)
    assert_contract(variance(values), ref_variance)
    for order in (2, 3, 4):
        assert_contract(moment(values, order), ref_moment[order])
    assert_contract(skew(values), ref_skew)
    assert_contract(kurtosis(values), ref_kurtosis)
    for ddof in (0, 1):
        assert_contract(sem(values, ddof), ref_sem[ddof])
        got = zscore(values, ddof)
        assert_contract(got[[0, 50_000, 99_999]], ref_zscore[ddof])


def test_variance_and_second_moment_are_bit_exact_on_ill_conditioned_vector():
    values = sumsq_growth(100_000)
    assert variance(values) == moment(values, 2)


def test_naive_sumsq_fails_the_growth_contract():
    values = sumsq_growth(100_000)
    m = _mean(values)
    naive = 0.0
    for value in values:
        d = value - m
        naive += d * d
    result = compare(
        naive / len(values), float.fromhex("0x1.4f8b588e468efp-16"),
        rtol=LONG_VECTOR_RTOL, atol=0.0,
    )
    assert not result.passed, "naive summation must not satisfy the growth contract"


def test_gmean_hmean_functional_regression_on_long_positive_vector():
    # 10k repeats of [1, 2, 4, 8]; NumPy/SciPy reference values are hardcoded.
    # This is functional regression coverage, not a compensated-sum contract.
    values = long_positive_regression_vector(10_000)
    assert_contract(gmean(values), 2.8284271247461903, rtol=1e-12, atol=0.0)
    assert_contract(hmean(values), 2.1333333333333333, rtol=1e-12, atol=0.0)
