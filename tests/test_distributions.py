"""Continuous distribution kernels against scipy 1.18.0 references.

Imports come from ``ppstats._distributions`` (not the package root) so these
tests always exercise the interpreted kernel source: the root namespace swaps
in ``ppstats_native`` when a built extension is importable, which would make
this suite silently validate a possibly stale binary instead.  Compiled
behavior is covered by test_native_ext.py and test_native_abi.py.
"""

import math
import pytest

from _accuracy import (
    DISTRIBUTION_EDGE_CASES,
    compare,
    distribution_scipy_mismatching_modes,
    run_distribution_edge_case,
)
import ppstats._distributions as distributions
from scripts.distribution_edge_probe import _NDTRI_DEBT_QS
from ppstats._distributions import (
    cauchy_cdf,
    cauchy_pdf,
    cauchy_ppf,
    expon_cdf,
    expon_pdf,
    expon_ppf,
    logistic_cdf,
    logistic_pdf,
    logistic_ppf,
    laplace_cdf,
    laplace_pdf,
    laplace_ppf,
    norm_cdf,
    norm_pdf,
    norm_ppf,
    uniform_cdf,
    uniform_pdf,
    uniform_ppf,
)


def assert_close(got, expected, *, rtol=1e-12, atol=1e-14):
    result = compare(got, expected, rtol=rtol, atol=atol)
    assert result.passed, result.reason


class TestNorm:
    def test_pdf_cdf_ppf_with_location_and_scale(self):
        # scipy.stats.norm.pdf/cdf(1.5, loc=0.5, scale=2.0)
        assert_close(norm_pdf(1.5, 0.5, 2.0), 0.17603266338214976)
        # ppspecial.ndtr inherits erfc's <1.2e-7 absolute error bound.
        assert_close(norm_cdf(1.5, 0.5, 2.0), 0.6914624612740131, rtol=2e-7)

        # scipy.stats.norm.ppf(0.8, loc=0.5, scale=2.0)
        assert_close(norm_ppf(0.8, 0.5, 2.0), 2.1832424671458286, rtol=2e-7)

    def test_standard_distribution_identities(self):
        assert_close(norm_pdf(0.0, 0.0, 1.0), 0.3989422804014327)
        assert norm_cdf(0.0, 0.0, 1.0) == 0.5
        assert_close(norm_ppf(norm_cdf(1.25, 0.0, 1.0), 0.0, 1.0), 1.25, rtol=1e-9)

    def test_ppf_error_is_absolute_near_the_zero_crossing(self):
        # The ndtri-inherited error bound is absolute (~1.3e-7 here, times
        # scale), not relative. norm_ppf crosses zero at q = ndtr(-loc/scale)
        # (~0.40129 for loc=0.5, scale=2.0), where the reference value is
        # arbitrarily small and relative error is unbounded — a pure-rtol
        # check spuriously fails at ~8e-3 on this case. Accuracy checks for
        # ppf kernels must compare atol + rtol*|ref|.
        # scipy.stats.norm.ppf(0.4013, loc=0.5, scale=2.0)
        assert_close(norm_ppf(0.4013, 0.5, 2.0), 3.2718859991509586e-05,
                     rtol=0.0, atol=1e-6)


class TestLogistic:
    def test_pdf_cdf_ppf_with_location_and_scale(self):
        # scipy.stats.logistic.pdf/cdf(1.5, loc=0.5, scale=2.0)
        assert_close(logistic_pdf(1.5, 0.5, 2.0), 0.11750185610079725)
        assert_close(logistic_cdf(1.5, 0.5, 2.0), 0.6224593312018546)

        # scipy.stats.logistic.ppf(0.8, loc=0.5, scale=2.0)
        assert_close(logistic_ppf(0.8, 0.5, 2.0), 3.2725887222397816)

    def test_cdf_ppf_roundtrip(self):
        q = logistic_cdf(-1.25, 0.25, 1.5)
        assert_close(logistic_ppf(q, 0.25, 1.5), -1.25)


class TestExpon:
    def test_pdf_cdf_ppf_with_location_and_scale(self):
        # scipy.stats.expon.pdf/cdf(1.5, loc=0.5, scale=2.0)
        assert_close(expon_pdf(1.5, 0.5, 2.0), 0.3032653298563167)
        assert_close(expon_cdf(1.5, 0.5, 2.0), 0.3934693402873666)

        # scipy.stats.expon.ppf(0.8, loc=0.5, scale=2.0)
        assert_close(expon_ppf(0.8, 0.5, 2.0), 3.718875824868201)

    def test_support_and_roundtrip(self):
        assert expon_pdf(-1.0, 0.0, 1.0) == 0.0
        assert expon_cdf(-1.0, 0.0, 1.0) == 0.0
        q = expon_cdf(2.5, 0.5, 2.0)
        assert_close(expon_ppf(q, 0.5, 2.0), 2.5)

    def test_standardized_support_keeps_an_underflowed_negative_z_in_support(self):
        # The negative deviation rounds to -0.0 after standardization.  The
        # support test must use that z-score rather than raw x, otherwise the
        # valid density is incorrectly replaced with 0.0.
        assert expon_pdf(-1e-300, 0.0, 1e300) == 1e-300
        cdf = expon_cdf(-1e-300, 0.0, 1e300)
        assert cdf == 0.0
        assert math.copysign(1.0, cdf) == 1.0

    def test_invalid_negative_scale_never_evaluates_the_overflowing_branch(self):
        # This remains #36 invalid-scale debt, but standardizing before the
        # support guard means both execution modes now take the same support
        # path instead of interpreted Python raising from exp(+1e10).
        assert expon_pdf(1e10, 0.0, -1.0) == 0.0
        assert expon_cdf(1e10, 0.0, -1.0) == 0.0


class TestUniform:
    def test_pdf_cdf_ppf_with_location_and_scale(self):
        # scipy.stats.uniform.pdf/cdf(1.5, loc=0.5, scale=2.0)
        assert uniform_pdf(1.5, 0.5, 2.0) == 0.5
        assert uniform_cdf(1.5, 0.5, 2.0) == 0.5

        # scipy.stats.uniform.ppf(0.8, loc=0.5, scale=2.0)
        assert_close(uniform_ppf(0.8, 0.5, 2.0), 2.1)

    def test_support_boundaries(self):
        assert uniform_pdf(0.5, 0.5, 2.0) == 0.5
        assert uniform_pdf(2.5, 0.5, 2.0) == 0.5
        assert uniform_pdf(2.6, 0.5, 2.0) == 0.0
        assert uniform_cdf(0.4, 0.5, 2.0) == 0.0
        assert uniform_cdf(2.6, 0.5, 2.0) == 1.0


class TestLaplace:
    def test_pdf_cdf_ppf_with_location_and_scale(self):
        # scipy.stats.laplace.pdf/cdf(1.5, loc=0.5, scale=2.0)
        assert_close(laplace_pdf(1.5, 0.5, 2.0), 0.15163266492815836)
        assert_close(laplace_cdf(1.5, 0.5, 2.0), 0.6967346701436833)

        # scipy.stats.laplace.ppf(0.8, loc=0.5, scale=2.0)
        assert_close(laplace_ppf(0.8, 0.5, 2.0), 2.3325814637483107)

    def test_symmetry_and_roundtrip(self):
        assert laplace_cdf(0.5, 0.5, 2.0) == 0.5
        assert_close(laplace_pdf(-1.0, 0.5, 2.0), laplace_pdf(2.0, 0.5, 2.0))
        q = laplace_cdf(-1.25, 0.25, 1.5)
        assert_close(laplace_ppf(q, 0.25, 1.5), -1.25)


class TestCauchy:
    def test_pdf_cdf_ppf_with_location_and_scale(self):
        # scipy.stats.cauchy.pdf/cdf(1.5, loc=0.5, scale=2.0)
        assert_close(cauchy_pdf(1.5, 0.5, 2.0), 0.12732395447351627)
        assert_close(cauchy_cdf(1.5, 0.5, 2.0), 0.6475836176504333)

        # scipy.stats.cauchy.ppf(0.8, loc=0.5, scale=2.0)
        assert_close(cauchy_ppf(0.8, 0.5, 2.0), 3.252763840942347)

    def test_symmetry_and_roundtrip(self):
        assert cauchy_cdf(0.5, 0.5, 2.0) == 0.5
        assert_close(cauchy_pdf(-1.0, 0.5, 2.0), cauchy_pdf(2.0, 0.5, 2.0))
        q = cauchy_cdf(-1.25, 0.25, 1.5)
        assert_close(cauchy_ppf(q, 0.25, 1.5), -1.25)

    @pytest.mark.parametrize(
        "x, expected",
        [
            (-1e10, 3.183098861837907e-11),
            (-1e100, 3.183098861837907e-101),
            (-1e300, 3.183098861837907e-301),
        ],
    )
    def test_cdf_uses_the_reciprocal_left_tail_identity(self, x, expected):
        assert_close(cauchy_cdf(x, 0.0, 1.0), expected, rtol=1e-15, atol=0.0)

    @pytest.mark.parametrize(
        "q, expected",
        [
            (1e-16, -3183098861837907.0),
            (1e-17, -3.1830988618379064e16),
            (1e-300, -3.183098861837907e299),
        ],
    )
    def test_ppf_uses_the_reciprocal_left_tail_identity(self, q, expected):
        assert_close(cauchy_ppf(q, 0.0, 1.0), expected, rtol=1e-15, atol=0.0)

    @pytest.mark.parametrize(
        "q, expected",
        [
            # Hardcoded scipy.stats.cauchy.ppf values one ULP either side of the
            # median, and at it.  The reciprocal branches reproduce SciPy's own
            # error in forming an argument near pi/2 here rather than the
            # true value (true is about -1.7439e-16 / +3.4879e-16), so these
            # pin the compatibility contract, not absolute accuracy.
            (math.nextafter(0.5, 0.0), -2.83276944882399e-16),
            (0.5, 0.0),
            (math.nextafter(0.5, 1.0), 5.053215498074303e-16),
        ],
    )
    def test_ppf_matches_scipy_immediately_around_the_median(self, q, expected):
        assert cauchy_ppf(q, 0.0, 1.0) == expected

    def test_ppf_median_carries_scale_so_negative_zero_loc_yields_positive_zero(self):
        # A bare `return loc` here regressed the sign against scipy, and the
        # generic comparator could not see it because -0.0 == +0.0.
        got = cauchy_ppf(0.5, -0.0, 2.0)
        assert got == 0.0 and math.copysign(1.0, got) == 1.0
        assert math.isnan(cauchy_ppf(0.5, -0.0, math.inf))

    @pytest.mark.parametrize(
        "ppf, q",
        [(expon_ppf, 0.0), (uniform_ppf, 0.0), (laplace_ppf, 0.5), (cauchy_ppf, 0.5)],
        ids=lambda v: getattr(v, "__name__", v),
    )
    def test_valid_boundary_results_keep_scipys_positive_zero(self, ppf, q):
        got = ppf(q, -0.0, 2.0)
        assert got == 0.0 and math.copysign(1.0, got) == 1.0

    def test_cdf_and_ppf_keep_the_right_tail_symmetric(self):
        assert_close(
            cauchy_cdf(1e10, 0.0, 1.0), 0.999999999968169,
            rtol=1e-15, atol=0.0,
        )
        q = math.nextafter(1.0, 0.0)
        assert_close(
            cauchy_ppf(q, 0.0, 1.0), 2867080569611329.5,
            rtol=1e-15, atol=0.0,
        )


class TestPpfEndpoints:
    @pytest.mark.parametrize(
        "ppf",
        [norm_ppf, logistic_ppf, laplace_ppf, cauchy_ppf],
    )
    def test_unbounded_endpoints_use_finite_sentinels(self, ppf):
        assert ppf(0.0, 0.5, 2.0) == -1e308
        assert ppf(1.0, 0.5, 2.0) == 1e308

    def test_exponential_and_uniform_endpoints(self):
        assert expon_ppf(0.0, 0.5, 2.0) == 0.5
        assert math.isfinite(expon_ppf(1.0, 0.5, 2.0))
        assert uniform_ppf(0.0, 0.5, 2.0) == 0.5
        assert uniform_ppf(1.0, 0.5, 2.0) == 2.5


ALL_KERNELS = [
    norm_pdf, norm_cdf, norm_ppf,
    logistic_pdf, logistic_cdf, logistic_ppf,
    expon_pdf, expon_cdf, expon_ppf,
    uniform_pdf, uniform_cdf, uniform_ppf,
    laplace_pdf, laplace_cdf, laplace_ppf,
    cauchy_pdf, cauchy_cdf, cauchy_ppf,
]


class TestNanPropagation:
    """A NaN in any argument yields NaN, never a plausible finite value.

    Interior values (x=1.5, q=0.8) keep PPF calls off the sentinel-endpoint
    branches, whose q<=0 / q>=1 guards return constants before touching
    loc/scale (see TestPpfOutOfRangeQ).
    """

    NAN = float("nan")

    @pytest.mark.parametrize("fn", ALL_KERNELS, ids=lambda fn: fn.__name__)
    def test_nan_value_or_q(self, fn):
        assert math.isnan(fn(self.NAN, 0.5, 2.0))

    @pytest.mark.parametrize("fn", ALL_KERNELS, ids=lambda fn: fn.__name__)
    def test_nan_loc(self, fn):
        value = 0.8 if fn.__name__.endswith("_ppf") else 1.5
        assert math.isnan(fn(value, self.NAN, 2.0))

    @pytest.mark.parametrize("fn", ALL_KERNELS, ids=lambda fn: fn.__name__)
    def test_nan_scale(self, fn):
        value = 0.8 if fn.__name__.endswith("_ppf") else 1.5
        assert math.isnan(fn(value, 0.5, self.NAN))


class TestPpfOutOfRangeQ:
    """Pins current out-of-range behavior; scipy parity is deferred debt.

    scipy returns NaN for q outside [0, 1].  The kernels cannot produce an
    IEEE NaN constant until postpython#36 is fixed, so the q<=0 / q>=1
    guards fold invalid q into the q=0 / q=1 result.  Revisit with the
    Target 2 compatibility harness once #36 lands.
    """

    @pytest.mark.parametrize(
        "ppf",
        [norm_ppf, logistic_ppf, expon_ppf, uniform_ppf, laplace_ppf, cauchy_ppf],
        ids=lambda fn: fn.__name__,
    )
    def test_invalid_q_folds_to_endpoint_result(self, ppf):
        assert ppf(-0.5, 0.5, 2.0) == ppf(0.0, 0.5, 2.0)
        assert ppf(1.5, 0.5, 2.0) == ppf(1.0, 0.5, 2.0)

    @pytest.mark.parametrize(
        "ppf",
        [norm_ppf, logistic_ppf, expon_ppf, uniform_ppf, laplace_ppf, cauchy_ppf],
        ids=lambda fn: fn.__name__,
    )
    @pytest.mark.parametrize("q", [-math.inf, math.inf])
    def test_infinite_q_is_nan_without_changing_finite_invalid_q_policy(self, ppf, q):
        assert math.isnan(ppf(q, 0.5, 2.0))


@pytest.mark.parametrize(
    "case", DISTRIBUTION_EDGE_CASES, ids=lambda case: case.case_id
)
def test_distribution_edge_matrix_interpreted(case):
    diagnostic = run_distribution_edge_case(case, distributions, mode="interpreted")
    assert diagnostic is None, diagnostic


def test_ppf_nan_parameters_take_precedence_over_sentinel_branches():
    # Each row is also in the shared matrix. Returning the existing NaN input
    # is compile-safe, unlike manufacturing NaN for finite invalid inputs.
    endpoint_cases = [
        case for case in DISTRIBUTION_EDGE_CASES
        if case.name.endswith("_ppf")
        and case.inputs[0] in {
            -0.0,
            0.0,
            1.0,
            math.nextafter(0.0, -math.inf),
            math.nextafter(1.0, math.inf),
        }
        and (math.isnan(case.inputs[1]) or math.isnan(case.inputs[2]))
    ]
    assert endpoint_cases
    for case in endpoint_cases:
        diagnostic = run_distribution_edge_case(case, distributions, mode="interpreted")
        assert diagnostic is None, diagnostic


def test_every_beyond_tolerance_scipy_difference_has_a_classification():
    """The checked-in SciPy column cannot silently become documentation only."""

    unclassified = []
    stale = []
    for case in DISTRIBUTION_EDGE_CASES:
        mismatching_modes = distribution_scipy_mismatching_modes(case)
        if mismatching_modes and case.blocker is None:
            unclassified.append((case.case_id, mismatching_modes))
        if not mismatching_modes and case.blocker is not None:
            stale.append((case.case_id, case.blocker))
    assert not unclassified, f"unclassified SciPy differences: {unclassified}"
    assert not stale, f"stale SciPy classifications: {stale}"


def test_infinite_ppf_rows_are_not_mislabeled_as_finite_q_debt():
    infinite_q_cases = [
        case for case in DISTRIBUTION_EDGE_CASES
        if case.name.endswith("_ppf") and math.isinf(case.inputs[0])
    ]
    assert infinite_q_cases
    assert all(case.blocker is None for case in infinite_q_cases)


def test_norm_ppf_valid_tail_accuracy_has_its_own_registry_classification():
    # Compared against literal probabilities rather than against
    # `_NDTRI_DEBT_QS`: checking the registry against the same allowlist that
    # produced it would pass for any allowlist, however wide.
    expected_qs = {
        math.nextafter(0.0, math.inf),
        1.0e-300, 1.0e-100, 1.0e-20, 1.0e-17, 1.0e-16, 1.0e-15, 1.0e-12,
    }
    tail_cases = [
        case for case in DISTRIBUTION_EDGE_CASES
        if case.blocker == "ppspecial#11: ndtri valid-tail accuracy"
    ]
    assert tail_cases
    assert all(case.name == "norm_ppf" for case in tail_cases)
    assert {case.inputs[0] for case in tail_cases} == expected_qs
    assert expected_qs == set(_NDTRI_DEBT_QS)
    # `_blocker` keys the tag on q alone, so three rows that share an observed
    # probability while matching SciPy today would also be absorbed.  The count
    # catches a row appearing; naming those three catches a one-for-one
    # migration that would keep the count and the probability set intact.
    # 50 rows over the same eight probabilities: 45 valid-tail accuracy rows
    # plus 5 where ndtri's tiny-probability sentinel meets an infinite loc and
    # yields NaN against SciPy's +inf.  Both are ppspecial#11.
    assert len(tail_cases) == 50
    residual = {
        (1.0e-16, 0.5, 1.0e-300),
        (1.0e-15, 0.5, 1.0e-300),
        (1.0e-12, 0.5, 1.0e-300),
    }
    matching_untagged = {
        case.inputs for case in DISTRIBUTION_EDGE_CASES
        if case.name == "norm_ppf" and case.blocker is None
    }
    assert residual <= matching_untagged
