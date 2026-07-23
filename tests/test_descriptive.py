"""Tests for ppstats descriptive-statistics reductions.

Reference values are hardcoded, pre-computed with scipy 1.18.0 /
numpy (cited per value) so the suite runs without scipy installed.
Boolean-mode defaults follow scipy: skew is the biased Fisher–Pearson
g1, kurtosis is the biased Fisher (excess) definition.

Imports come from ``ppstats._descriptive`` (not the package root) so these
tests always exercise the interpreted kernel source: the root namespace swaps
in ``ppstats_native`` when a built extension is importable, which would make
this suite silently validate a possibly stale binary instead.  Compiled
behavior is covered by test_native_ext.py and test_native_abi.py.
"""

import math
import warnings

import pytest

from _accuracy import compare
from ppstats._descriptive import (
    mean,
    variance,
    gmean,
    hmean,
    moment,
    skew,
    kurtosis,
    sem,
    zscore,
)

# Fixed sample vectors (float64-exact inputs)
A1 = [1.0, 2.0, 3.0, 4.0, 5.0]           # symmetric
A2 = [1.0, 2.0, 3.0, 4.0, 10.0]          # right-skewed
A3 = [0.5, 1.5, 2.5, 3.5, 4.5, 10.0]     # longer, skewed


def assert_close(got, expected, rtol=1e-12, atol=1e-300):
    result = compare(got, expected, rtol=rtol, atol=atol)
    assert result.passed, result.reason


class TestMean:
    def test_symmetric(self):
        assert_close(mean(A1), 3.0)                      # np.mean(A1)

    def test_skewed(self):
        assert_close(mean(A2), 4.0)                      # np.mean(A2)

    def test_longer(self):
        assert_close(mean(A3), 3.75)                     # np.mean(A3)


class TestVariance:
    def test_symmetric(self):
        assert_close(variance(A1), 2.0)                  # np.var(A1)

    def test_skewed(self):
        assert_close(variance(A2), 10.0)                 # np.var(A2)

    def test_longer(self):
        assert_close(variance(A3), 9.479166666666666)    # np.var(A3)

    def test_matches_second_central_moment(self):
        assert_close(variance(A3), moment(A3, 2))


class TestGmean:
    def test_powers_of_two(self):
        assert_close(gmean([2.0, 4.0, 8.0]), 4.0)        # scipy.stats.gmean([2,4,8])

    def test_symmetric(self):
        assert_close(gmean(A1), 2.6051710846973517)      # scipy.stats.gmean(A1)

    def test_skewed(self):
        assert_close(gmean(A2), 2.9925557394776896)      # scipy.stats.gmean(A2)

    def test_longer(self):
        assert_close(gmean(A3), 2.5805580817082)         # scipy.stats.gmean(A3)

    def test_zero_element_gives_zero(self):
        assert gmean([2.0, 0.0, 4.0]) == 0.0             # scipy.stats.gmean([2,0,4])

    def test_negative_dominates_zero(self):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            assert math.isnan(gmean([0.0, -1.0]))        # scipy.stats.gmean([0,-1]) → nan


class TestHmean:
    def test_exact_fraction(self):
        # scipy.stats.hmean([1,2,4]) == 3 / (1 + 1/2 + 1/4) == 12/7
        assert_close(hmean([1.0, 2.0, 4.0]), 12.0 / 7.0)

    def test_symmetric(self):
        assert_close(hmean(A1), 2.18978102189781)        # scipy.stats.hmean(A1)

    def test_skewed(self):
        assert_close(hmean(A2), 2.290076335877863)       # scipy.stats.hmean(A2)

    def test_longer(self):
        assert_close(hmean(A3), 1.632829373650108)       # scipy.stats.hmean(A3)

    def test_zero_element_gives_zero(self):
        assert hmean([1.0, 0.0, 2.0]) == 0.0             # scipy.stats.hmean([1,0,2])

    def test_negative_dominates_zero(self):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            assert math.isnan(hmean([0.0, -1.0]))        # scipy.stats.hmean([0,-1]) → nan


class TestMoment:
    def test_order_zero_is_one(self):
        assert moment(A1, 0) == 1.0                      # scipy.stats.moment(A1, order=0)

    def test_order_one_is_zero(self):
        assert moment(A1, 1) == 0.0                      # scipy.stats.moment(A1, order=1)

    def test_orders_zero_and_one_exact_under_cancellation(self):
        # scipy returns 1.0 / 0.0 exactly by shortcut; summing deviations
        # numerically would leave residue (~2730.67 for order 1 here).
        prone = [1e20, 1.0, 1.0]
        assert moment(prone, 0) == 1.0                   # scipy.stats.moment(prone, order=0)
        assert moment(prone, 1) == 0.0                   # scipy.stats.moment(prone, order=1)

    def test_second(self):
        assert_close(moment(A2, 2), 10.0)                # scipy.stats.moment(A2, order=2)

    def test_third(self):
        assert_close(moment(A2, 3), 36.0)                # scipy.stats.moment(A2, order=3)

    def test_fourth(self):
        assert_close(moment(A2, 4), 278.8)               # scipy.stats.moment(A2, order=4)

    def test_third_symmetric_vanishes(self):
        assert_close(moment(A1, 3), 0.0, rtol=0.0, atol=1e-12)  # scipy.stats.moment(A1, order=3)

    def test_fourth_longer(self):
        assert_close(moment(A3, 4), 277.6393229166667)   # scipy.stats.moment(A3, order=4)

    def test_negative_order_reciprocal(self):
        # scipy.stats.moment([1,2,4], order=-1) / order=-2
        assert_close(moment([1.0, 2.0, 4.0], -1), -1.0499999999999996, rtol=1e-10)
        assert_close(moment([1.0, 2.0, 4.0], -2), 3.3074999999999974, rtol=1e-10)

    def test_negative_order_zero_deviation_is_inf(self):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            # scipy.stats.moment([1,2,3], order=-1) → inf (zero deviation)
            assert math.isinf(moment([1.0, 2.0, 3.0], -1))


class TestSkew:
    def test_symmetric_is_zero(self):
        assert_close(skew(A1), 0.0, rtol=0.0, atol=1e-12)  # scipy.stats.skew(A1)

    def test_skewed(self):
        assert_close(skew(A2), 1.1384199576606167)       # scipy.stats.skew(A2)

    def test_longer(self):
        assert_close(skew(A3), 1.124304844072362)        # scipy.stats.skew(A3)

    def test_constant_input_is_nan(self):
        with warnings.catch_warnings():
            # interpreted mode surfaces the intentional 0/0 as a RuntimeWarning
            warnings.simplefilter("ignore", RuntimeWarning)
            assert math.isnan(skew([3.0, 3.0, 3.0]))     # scipy.stats.skew([3,3,3]) → nan


class TestKurtosis:
    def test_symmetric(self):
        assert_close(kurtosis(A1), -1.3)                 # scipy.stats.kurtosis(A1)

    def test_skewed(self):
        assert_close(kurtosis(A2), -0.21199999999999974) # scipy.stats.kurtosis(A2)

    def test_longer(self):
        assert_close(kurtosis(A3), 0.08987320371935814)  # scipy.stats.kurtosis(A3)

    def test_constant_input_is_nan(self):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            assert math.isnan(kurtosis([3.0, 3.0, 3.0])) # scipy.stats.kurtosis([3,3,3]) → nan


class TestSem:
    def test_default_ddof_one(self):
        assert_close(sem(A1, 1), 0.7071067811865476)     # scipy.stats.sem(A1)

    def test_ddof_zero(self):
        assert_close(sem(A1, 0), 0.6324555320336759)     # scipy.stats.sem(A1, ddof=0)

    def test_skewed(self):
        assert_close(sem(A2, 1), 1.5811388300841895)     # scipy.stats.sem(A2)

    def test_longer(self):
        assert_close(sem(A3, 1), 1.3768926368215257)     # scipy.stats.sem(A3)
        assert_close(sem(A3, 0), 1.256925260749863)      # scipy.stats.sem(A3, ddof=0)


class TestZscore:
    # scipy.stats.zscore(A1) — population std (ddof=0) by default
    REF_A1_DDOF0 = [
        -1.4142135623730951,
        -0.7071067811865476,
        0.0,
        0.7071067811865476,
        1.4142135623730951,
    ]
    REF_A1_DDOF1 = [
        -1.2649110640673518,
        -0.6324555320336759,
        0.0,
        0.6324555320336759,
        1.2649110640673518,
    ]  # scipy.stats.zscore(A1, ddof=1)

    def test_ddof_zero(self):
        out = zscore(A1, 0)
        for got, ref in zip(out, self.REF_A1_DDOF0):
            assert_close(got, ref, rtol=1e-10, atol=1e-12)

    def test_ddof_one(self):
        out = zscore(A1, 1)
        for got, ref in zip(out, self.REF_A1_DDOF1):
            assert_close(got, ref, rtol=1e-10, atol=1e-12)

    def test_output_is_standardized(self):
        out = list(zscore(A3, 0))
        n = len(out)
        m = sum(out) / n
        v = sum((z - m) ** 2 for z in out) / n
        assert_close(m, 0.0, rtol=0.0, atol=1e-12)
        assert_close(v, 1.0, rtol=1e-10)


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
class TestReductionEdgeCases:
    """Edge inputs for the nine descriptive kernels, interpreted mode.

    Every value below is empirically confirmed to agree across interpreted
    and compiled/native modes and to match scipy/numpy, EXCEPT the empty
    input vector: interpreted scalar reductions raise ``ZeroDivisionError``
    (Python raises on scalar 0.0/0) while compiled/native and scipy return
    NaN. That divergence is documented and temporarily pinned here (see
    ``docs/issues/ppstats-empty-vector-divergence.md``); the compiled side
    is covered in test_native_ext.py.
    """

    # Edge vectors (float64-exact inputs)
    SINGLE = [5.0]
    POS_ZERO = [0.0, 0.0]
    NEG_ZERO = [-0.0, -0.0]
    POSINF = [float("inf"), 1.0]
    NEGINF = [float("-inf"), 1.0]
    NAN_FIRST = [float("nan"), 1.0, 2.0]
    NAN_MIDDLE = [1.0, float("nan"), 2.0]
    NAN_LAST = [1.0, 2.0, float("nan")]
    CONSTANT = [3.0, 3.0, 3.0]

    @staticmethod
    def _isnan(value):
        # Kernels return 0-d numpy arrays; math.isnan accepts the scalar.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            return math.isnan(value)

    @classmethod
    def _all_nan(cls, out):
        return all(cls._isnan(z) for z in out)

    # -- single element --------------------------------------------------
    def test_single(self):
        # np.mean/np.var([5]); scipy.stats.gmean/hmean/moment/sem([5])
        assert_close(mean(self.SINGLE), 5.0)
        assert_close(variance(self.SINGLE), 0.0, rtol=0.0, atol=1e-300)
        assert_close(gmean(self.SINGLE), 5.0)
        assert_close(hmean(self.SINGLE), 5.0)
        assert moment(self.SINGLE, 2) == 0.0            # scipy.stats.moment([5], order=2)
        assert self._isnan(skew(self.SINGLE))           # scipy.stats.skew([5]) → nan
        assert self._isnan(kurtosis(self.SINGLE))       # scipy.stats.kurtosis([5]) → nan
        assert self._isnan(sem(self.SINGLE, 1))         # scipy.stats.sem([5]) → nan (ddof=1==n)
        out = zscore(self.SINGLE, 0)                    # scipy.stats.zscore([5]) → [nan]
        assert len(out) == 1
        assert self._all_nan(out)

    # -- signed zeros ----------------------------------------------------
    def _check_all_zero(self, vec):
        # numpy/scipy: mean/var/gmean/hmean/moment(,2)/sem all 0.0;
        # skew/kurtosis/zscore NaN (0/0). numpy mean([-0.,-0.]) is +0.0,
        # so no signed-zero divergence to check here.
        assert mean(vec) == 0.0
        assert variance(vec) == 0.0
        assert gmean(vec) == 0.0
        assert hmean(vec) == 0.0
        assert moment(vec, 2) == 0.0
        assert sem(vec, 1) == 0.0
        assert self._isnan(skew(vec))
        assert self._isnan(kurtosis(vec))
        assert self._all_nan(zscore(vec, 0))

    def test_pos_zero(self):
        self._check_all_zero(self.POS_ZERO)

    def test_neg_zero(self):
        self._check_all_zero(self.NEG_ZERO)

    # -- infinities ------------------------------------------------------
    def test_posinf(self):
        # [inf, 1]: mean inf, variance nan, gmean inf, hmean 2.0,
        # skew/kurtosis/moment(,2)/sem nan, zscore all-nan.
        vec = self.POSINF
        assert math.isinf(mean(vec)) and mean(vec) > 0
        assert self._isnan(variance(vec))
        assert math.isinf(gmean(vec)) and gmean(vec) > 0
        assert_close(hmean(vec), 2.0)                   # 2 / (1/inf + 1/1) == 2.0
        assert self._isnan(skew(vec))
        assert self._isnan(kurtosis(vec))
        assert self._isnan(moment(vec, 2))
        assert self._isnan(sem(vec, 1))
        assert self._all_nan(zscore(vec, 0))

    def test_neginf(self):
        # [-inf, 1]: mean -inf, variance nan, gmean nan (negative-element
        # rule), hmean nan, skew/kurtosis/moment(,2)/sem nan, zscore all-nan.
        vec = self.NEGINF
        assert math.isinf(mean(vec)) and mean(vec) < 0
        assert self._isnan(variance(vec))
        assert self._isnan(gmean(vec))
        assert self._isnan(hmean(vec))
        assert self._isnan(skew(vec))
        assert self._isnan(kurtosis(vec))
        assert self._isnan(moment(vec, 2))
        assert self._isnan(sem(vec, 1))
        assert self._all_nan(zscore(vec, 0))

    # -- NaN propagation (first / middle / last) -------------------------
    @pytest.mark.parametrize(
        "vec",
        [NAN_FIRST, NAN_MIDDLE, NAN_LAST],
        ids=["nan_first", "nan_middle", "nan_last"],
    )
    def test_nan_propagates(self, vec):
        assert self._isnan(mean(vec))
        assert self._isnan(variance(vec))
        assert self._isnan(gmean(vec))
        assert self._isnan(hmean(vec))
        assert self._isnan(skew(vec))
        assert self._isnan(kurtosis(vec))
        assert self._isnan(moment(vec, 2))
        assert self._isnan(sem(vec, 1))
        assert self._all_nan(zscore(vec, 0))

    # -- constant vector -------------------------------------------------
    def test_constant(self):
        # scipy.stats: mean 3, variance 0, skew/kurtosis/zscore nan.
        assert_close(mean(self.CONSTANT), 3.0)
        assert variance(self.CONSTANT) == 0.0
        assert self._isnan(skew(self.CONSTANT))
        assert self._isnan(kurtosis(self.CONSTANT))
        assert self._all_nan(zscore(self.CONSTANT, 0))

    # -- empty vector: documented, temporary divergence ------------------
    # In interpreted mode the scalar reductions divide by len(a) == 0 and
    # Python raises ZeroDivisionError, whereas compiled/native and scipy
    # return NaN. Adding compile-safe NaN guards to the scalar reductions
    # is blocked on postpython #36 (fix in PR
    # https://github.com/openteams-ai/postpython/pull/43). Once a postpyc
    # release adopts it, replace these pytest.raises pins with math.isnan
    # assertions. See docs/issues/ppstats-empty-vector-divergence.md.
    @pytest.mark.parametrize(
        "call",
        [
            lambda: mean([]),
            lambda: variance([]),
            lambda: gmean([]),
            lambda: hmean([]),
            lambda: skew([]),
            lambda: kurtosis([]),
            lambda: moment([], 2),
            lambda: sem([], 1),
        ],
        ids=["mean", "variance", "gmean", "hmean", "skew", "kurtosis",
             "moment2", "sem1"],
    )
    def test_empty_scalar_reduction_raises_pending_36(self, call):
        with pytest.raises(ZeroDivisionError):
            call()

    def test_empty_moment_order_zero_and_one_are_exact(self):
        # moment(,0)/moment(,1) return early before dividing, so they agree
        # across modes and match scipy even for the empty input.
        assert moment([], 0) == 1.0                     # scipy.stats.moment([], order=0)
        assert moment([], 1) == 0.0                     # scipy.stats.moment([], order=1)

    def test_empty_zscore_returns_empty(self):
        # zscore's empty case is fixed now (early return, no NaN needed):
        # interpreted matches compiled/native and scipy.stats.zscore([]).
        out = zscore([], 0)
        assert len(out) == 0


class TestBroadcasting:
    """Batch (2-D) inputs reduce along the last axis, gufunc-style."""

    np = pytest.importorskip("numpy")

    def test_mean_batch(self):
        np = self.np
        batch = np.array([A1, A2])
        out = mean(batch)
        assert_close(out, [3.0, 4.0], rtol=1e-12, atol=0.0)

    def test_skew_batch(self):
        np = self.np
        batch = np.array([A1, A2])
        out = skew(batch)
        assert_close(out, [0.0, 1.1384199576606167], rtol=1e-10, atol=1e-12)

    def test_moment_batch_with_scalar_order(self):
        np = self.np
        batch = np.array([A1, A2])
        out = moment(batch, 2)
        assert_close(out, [2.0, 10.0], rtol=1e-12, atol=0.0)

    def test_zscore_batch_shape(self):
        np = self.np
        batch = np.array([A1, A2])
        out = zscore(batch, 0)
        assert out.shape == batch.shape
        assert_close(out.mean(axis=-1), [0.0, 0.0], rtol=1e-7, atol=1e-12)
