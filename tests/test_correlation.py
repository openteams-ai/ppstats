"""Tests for ppstats Pearson-correlation reductions.

Imports come from ``ppstats._correlation`` so these tests always exercise the
interpreted kernel source; compiled behavior is covered separately.
"""

import math
import warnings

import pytest

from _accuracy import compare
from ppstats import _descriptive
from ppstats._correlation import _mean, _sumsq, pearsonr_statistic
from test_descriptive import A1, A2, A3


def assert_close(got, expected, rtol=1e-12, atol=1e-14):
    result = compare(got, expected, rtol=rtol, atol=atol)
    assert result.passed, result.reason


class TestPearsonrStatistic:
    def test_general_case(self):
        assert_close(
            pearsonr_statistic([1.0, 2.0, 3.0, 4.0, 10.0], [2.0, 1.0, 4.0, 3.0, 8.0]),
            0.9421630606623848,
        )  # scipy.stats.pearsonr([1,2,3,4,10], [2,1,4,3,8]).statistic

    def test_perfect_positive(self):
        assert_close(pearsonr_statistic(A1, A1), 1.0)  # scipy.stats.pearsonr(A1, A1).statistic

    def test_perfect_negative(self):
        assert_close(pearsonr_statistic(A1, [5.0, 4.0, 3.0, 2.0, 1.0]), -1.0)  # scipy.stats.pearsonr(A1, [5,4,3,2,1]).statistic

    def test_orthogonal_is_zero(self):
        assert float(pearsonr_statistic([-1.0, 0.0, 1.0], [1.0, -2.0, 1.0])) == 0.0  # scipy.stats.pearsonr([-1,0,1], [1,-2,1]).statistic

    def test_translation_scale_and_sign_invariance(self):
        x = [1.0, 2.0, 3.0, 4.0, 10.0]
        y = [2.0, 1.0, 4.0, 3.0, 8.0]
        expected = pearsonr_statistic(x, y)
        assert_close(pearsonr_statistic([3.0 * value + 7.0 for value in x], [5.0 * value - 2.0 for value in y]), expected)
        assert_close(pearsonr_statistic(x, [-2.0 * value + 1.0 for value in y]), -expected)


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
class TestPearsonrStatisticEdgeCases:
    @staticmethod
    def _isnan(value):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            return math.isnan(value)

    @pytest.mark.parametrize(
        "x,y",
        [
            ([3.0, 3.0, 3.0], [1.0, 2.0, 3.0]),
            ([1.0, 2.0, 3.0], [3.0, 3.0, 3.0]),
            ([3.0, 3.0, 3.0], [3.0, 3.0, 3.0]),
        ],
    )
    def test_constant_input_is_nan(self, x, y):
        assert self._isnan(pearsonr_statistic(x, y))  # scipy.stats.pearsonr(x, y).statistic → nan

    def test_singleton_is_nan(self):
        assert self._isnan(pearsonr_statistic([1.0], [2.0]))  # scipy.stats.pearsonr([1], [2]) raises ValueError

    def test_empty_raises_zero_division_error(self):
        with pytest.raises(ZeroDivisionError):
            pearsonr_statistic([], [])

    @pytest.mark.parametrize("index", [0, 1, 2])
    @pytest.mark.parametrize("argument", [0, 1])
    def test_nan_input_is_nan(self, argument, index):
        x = [1.0, 2.0, 3.0]
        y = [3.0, 2.0, 1.0]
        (x if argument == 0 else y)[index] = float("nan")
        assert self._isnan(pearsonr_statistic(x, y))  # scipy.stats.pearsonr(x, y).statistic → nan

    @pytest.mark.parametrize("infinity", [float("inf"), float("-inf")])
    @pytest.mark.parametrize("argument", [0, 1])
    def test_inf_input_is_nan(self, argument, infinity):
        x = [1.0, 2.0, 3.0]
        y = [3.0, 2.0, 1.0]
        (x if argument == 0 else y)[1] = infinity
        assert self._isnan(pearsonr_statistic(x, y))  # scipy.stats.pearsonr(x, y).statistic → nan

    def test_mismatched_lengths_raise_value_error(self):
        with pytest.raises(ValueError):
            pearsonr_statistic([1.0, 2.0], [1.0, 2.0, 3.0])

    @pytest.mark.parametrize(
        "x,y,expected",
        [
            # scipy.stats.pearsonr([1,2], [4,3]).statistic
            ([1.0, 2.0], [4.0, 3.0], -1.0),
            # scipy.stats.pearsonr([2,1], [4,3]).statistic
            ([2.0, 1.0], [4.0, 3.0], 1.0),
            # Non-round-number pair: the general two-pass formula computes
            # -0.9999999999999998 here (ULP residue from two sqrt calls),
            # so this specifically exercises the n==2 exact-sign shortcut
            # rather than passing vacuously like the two cases above.
            # scipy.stats.pearsonr(
            #     [-7.038124288650347, -7.451089614357224],
            #     [-3.8348330013973264, 7.9796297748518015],
            # ).statistic
            (
                [-7.038124288650347, -7.451089614357224],
                [-3.8348330013973264, 7.9796297748518015],
                -1.0,
            ),
            # scipy.stats.pearsonr(
            #     [4.83900155678953, 3.41257008865999],
            #     [-2.7155705643747163, -8.600523777473796],
            # ).statistic
            (
                [4.83900155678953, 3.41257008865999],
                [-2.7155705643747163, -8.600523777473796],
                1.0,
            ),
        ],
    )
    def test_two_element_result_is_exact(self, x, y, expected):
        assert float(pearsonr_statistic(x, y)) == expected  # scipy.stats.pearsonr(x, y).statistic


class TestPearsonrStatisticBroadcasting:
    def test_batch_against_vector(self):
        x = [[1.0, 2.0, 3.0], [1.0, 3.0, 2.0]]
        y = [2.0, 4.0, 6.0]
        # scipy.stats.pearsonr([[1,2,3],[1,3,2]], [2,4,6], axis=-1).statistic
        assert_close(pearsonr_statistic(x, y), [1.0, 0.5])  # scipy.stats.pearsonr(x, y, axis=-1).statistic

    def test_outer_dimension_expansion(self):
        x = [[[1.0, 2.0, 3.0]], [[3.0, 2.0, 1.0]]]
        y = [[2.0, 4.0, 6.0], [1.0, 3.0, 2.0], [3.0, 2.0, 1.0]]
        # scipy.stats.pearsonr([[[1,2,3]],[[3,2,1]]], [[2,4,6],[1,3,2],[3,2,1]], axis=-1).statistic
        expected = [[1.0, 0.5, -1.0], [-1.0, -0.5, 1.0]]
        assert_close(pearsonr_statistic(x, y), expected)  # scipy.stats.pearsonr(x, y, axis=-1).statistic


def test_local_mean_and_sumsq_match_descriptive_bit_exactly():
    for values in (A1, A2, A3):
        local_mean = _mean(values)
        assert float(local_mean).hex() == float(_descriptive.mean(values)).hex()
        assert float(_sumsq(values, local_mean) / len(values)).hex() == float(
            _descriptive.variance(values)
        ).hex()
