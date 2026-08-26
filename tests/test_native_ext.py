"""Compiled NumPy extension vs. interpreted mode.

Verifies that every registered gufunc agrees with the interpreted POST
Python implementation, including batch broadcasting behavior. The
extension itself comes from the session-scoped ``native`` fixture in
tests/conftest.py.

Interpreted references come from ppstats._descriptive directly — the
package namespace may already prefer an installed native module.
"""

import shutil
import warnings

import pytest

np = pytest.importorskip("numpy")

from _accuracy import (
    ACCURACY_CASES,
    DISTRIBUTION_EDGE_CASES,
    compare,
    expected_outcomes_match,
    run_case,
    run_distribution_edge_case,
)
import ppstats._descriptive as interp
import ppstats._distributions as dist_interp

cc = shutil.which("cc") or shutil.which("clang") or shutil.which("gcc")

pytestmark = pytest.mark.skipif(cc is None, reason="No C compiler available")

PUBLIC = [case.name for case in ACCURACY_CASES]


def test_all_public_gufuncs_registered(native):
    registered = {n for n in dir(native) if not n.startswith("_")}
    assert set(PUBLIC) <= registered
    for name in PUBLIC:
        assert isinstance(getattr(native, name), np.ufunc), name


@pytest.mark.parametrize("case", ACCURACY_CASES, ids=lambda case: case.name)
def test_native_matches_hardcoded_accuracy_case(native, case):
    result = run_case(case, native, source="hardcoded")
    assert result.passed, result.diagnostic


# Sample batches: rows are independent reduction inputs.
BATCH = np.array([
    [1.0, 2.0, 3.0, 4.0, 5.0],
    [1.0, 2.0, 3.0, 4.0, 10.0],
    [0.5, 1.5, 2.5, 3.5, 9.0],
    [2.0, 4.0, 8.0, 16.0, 32.0],
])

PLAIN_REDUCTIONS = ["mean", "variance", "gmean", "hmean", "skew", "kurtosis"]


@pytest.mark.parametrize("name", PLAIN_REDUCTIONS)
def test_compiled_matches_interpreted(native, name):
    compiled = getattr(native, name)
    interpreted = getattr(interp, name)
    expected = np.array([interpreted(row) for row in BATCH])
    np.testing.assert_allclose(compiled(BATCH), expected, rtol=1e-13, atol=1e-300)


@pytest.mark.parametrize("order", [0, 1, 2, 3, 4])
def test_moment_matches_interpreted(native, order):
    expected = np.array([interp.moment(row, order) for row in BATCH])
    np.testing.assert_allclose(native.moment(BATCH, order), expected, rtol=1e-13)


@pytest.mark.parametrize("ddof", [0, 1])
def test_sem_matches_interpreted(native, ddof):
    expected = np.array([interp.sem(row, ddof) for row in BATCH])
    np.testing.assert_allclose(native.sem(BATCH, ddof), expected, rtol=1e-13)


@pytest.mark.parametrize("ddof", [0, 1])
def test_zscore_matches_interpreted(native, ddof):
    expected = np.stack([interp.zscore(row, ddof) for row in BATCH])
    got = native.zscore(BATCH, ddof)
    assert got.shape == BATCH.shape
    np.testing.assert_allclose(got, expected, rtol=1e-13)


def test_batch_reduction_shape(native):
    # (2, 3, 5) reduces along the last axis → (2, 3)
    stacked = np.stack([BATCH[:3], BATCH[1:]])
    out = native.mean(stacked)
    assert out.shape == (2, 3)
    np.testing.assert_allclose(out, stacked.mean(axis=-1), rtol=1e-13)


def test_ufunc_out_parameter_and_docstring(native):
    buffer = np.empty(BATCH.shape[0])
    result = native.mean(BATCH, out=buffer)
    assert result is buffer
    assert "arithmetic mean" in native.mean.__doc__.lower()


def test_constant_input_is_nan_in_both_modes(native):
    const = np.full(4, 7.5)
    with warnings.catch_warnings():
        # the intentional 0/0 NaN trips numpy's invalid-value warning
        warnings.simplefilter("ignore", RuntimeWarning)
        assert np.isnan(native.skew(const))
        assert np.isnan(native.kurtosis(const))
        assert np.isnan(interp.skew(const))
        assert np.isnan(interp.kurtosis(const))


EMPTY_SCALAR_REDUCTIONS = [
    ("mean", ()),
    ("variance", ()),
    ("gmean", ()),
    ("hmean", ()),
    ("skew", ()),
    ("kurtosis", ()),
    ("moment", (2,)),
    ("sem", (1,)),
]


@pytest.mark.parametrize(
    "name,extra", EMPTY_SCALAR_REDUCTIONS, ids=[n for n, _ in EMPTY_SCALAR_REDUCTIONS]
)
def test_empty_scalar_reduction_is_nan(native, name, extra):
    # Compiled/native divides by zero under IEEE rules and returns NaN,
    # matching scipy where the interpreted kernel raises ZeroDivisionError.
    # Documented in docs/issues/ppstats-empty-vector-divergence.md; the
    # interpreted-side pins live in test_descriptive.py.
    empty = np.asarray([], dtype=float)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        assert np.isnan(getattr(native, name)(empty, *extra))


def test_empty_moment_order_zero_and_one_are_exact(native):
    empty = np.asarray([], dtype=float)
    assert native.moment(empty, 0) == 1.0
    assert native.moment(empty, 1) == 0.0


def test_empty_zscore_returns_empty_array(native):
    # zscore's empty case is fixed on both sides now (early return);
    # compiled returns an empty array like interpreted mode and scipy.
    empty = np.asarray([], dtype=float)
    out = native.zscore(empty, 0)
    assert out.shape == (0,)


def test_inf_nan_cross_mode_agreement(native):
    # Representative non-finite propagation: compiled matches interpreted
    # (and the scipy/numpy values recorded in test_descriptive.py).
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        posinf = np.array([np.inf, 1.0])
        neginf = np.array([-np.inf, 1.0])
        assert native.mean(posinf) == np.inf
        assert np.isnan(native.variance(posinf))
        assert np.isnan(native.gmean(neginf))
        # Cross-mode: compiled agrees with the interpreted kernel.
        assert native.mean(posinf) == interp.mean(posinf)
        assert np.isnan(native.variance(posinf)) and np.isnan(interp.variance(posinf))
        assert np.isnan(native.gmean(neginf)) and np.isnan(interp.gmean(neginf))


DISTRIBUTION_CASES = [
    ("norm_pdf", np.array([-2.0, 0.0, 1.5]), 0.5, 2.0),
    ("norm_cdf", np.array([-2.0, 0.0, 1.5]), 0.5, 2.0),
    ("norm_ppf", np.array([0.0, 0.1, 0.5, 0.9, 1.0]), 0.5, 2.0),
    ("logistic_pdf", np.array([-2.0, 0.0, 1.5]), 0.5, 2.0),
    ("logistic_cdf", np.array([-2.0, 0.0, 1.5]), 0.5, 2.0),
    ("logistic_ppf", np.array([0.0, 0.1, 0.5, 0.9, 1.0]), 0.5, 2.0),
    ("expon_pdf", np.array([-1.0, 0.5, 2.0]), 0.5, 2.0),
    ("expon_cdf", np.array([-1.0, 0.5, 2.0]), 0.5, 2.0),
    ("expon_ppf", np.array([0.0, 0.1, 0.5, 0.9, 1.0]), 0.5, 2.0),
    ("uniform_pdf", np.array([-1.0, 0.5, 2.0, 3.0]), 0.5, 2.0),
    ("uniform_cdf", np.array([-1.0, 0.5, 2.0, 3.0]), 0.5, 2.0),
    ("uniform_ppf", np.array([0.0, 0.1, 0.5, 0.9, 1.0]), 0.5, 2.0),
    ("laplace_pdf", np.array([-2.0, 0.0, 1.5]), 0.5, 2.0),
    ("laplace_cdf", np.array([-2.0, 0.0, 1.5]), 0.5, 2.0),
    ("laplace_ppf", np.array([0.0, 0.1, 0.5, 0.9, 1.0]), 0.5, 2.0),
    ("cauchy_pdf", np.array([-2.0, 0.0, 1.5]), 0.5, 2.0),
    ("cauchy_cdf", np.array([-2.0, 0.0, 1.5]), 0.5, 2.0),
    ("cauchy_ppf", np.array([0.0, 0.1, 0.5, 0.9, 1.0]), 0.5, 2.0),
]


@pytest.mark.parametrize("name,value,loc,scale", DISTRIBUTION_CASES)
def test_distribution_compiled_matches_interpreted(native, name, value, loc, scale):
    compiled = getattr(native, name)
    interpreted = getattr(dist_interp, name)
    np.testing.assert_allclose(
        compiled(value, loc, scale),
        interpreted(value, loc, scale),
        rtol=1e-13,
        atol=1e-300,
    )


def test_distribution_parameters_broadcast(native):
    x = np.array([-1.0, 0.0, 1.0])
    scale = np.array([1.0, 2.0, 4.0])
    expected = dist_interp.logistic_cdf(x, 0.0, scale)
    np.testing.assert_allclose(native.logistic_cdf(x, 0.0, scale), expected, rtol=1e-13)


def test_distribution_cdf_ppf_array_roundtrip(native):
    x = np.array([-2.0, -0.5, 0.0, 1.0, 3.0])
    q = native.cauchy_cdf(x, 0.25, 1.5)
    np.testing.assert_allclose(
        native.cauchy_ppf(q, 0.25, 1.5),
        x,
        rtol=1e-13,
        atol=1e-13,
    )


@pytest.mark.parametrize(
    "case", DISTRIBUTION_EDGE_CASES, ids=lambda case: case.case_id
)
def test_distribution_edge_matrix_native(native, case):
    with warnings.catch_warnings():
        # The matrix asserts the resulting IEEE category/value explicitly.
        warnings.simplefilter("ignore", RuntimeWarning)
        diagnostic = run_distribution_edge_case(case, native, mode="native")
    assert diagnostic is None, diagnostic


def test_zero_scale_divergences_are_pinned_per_mode(native):
    divergent = [
        case for case in DISTRIBUTION_EDGE_CASES
        if not expected_outcomes_match(case.interpreted, case.native)
    ]
    assert divergent
    for case in divergent:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            native_diagnostic = run_distribution_edge_case(case, native, mode="native")
        interpreted_diagnostic = run_distribution_edge_case(
            case, dist_interp, mode="interpreted"
        )
        assert native_diagnostic is None, native_diagnostic
        assert interpreted_diagnostic is None, interpreted_diagnostic


@pytest.mark.parametrize("case", ACCURACY_CASES, ids=lambda case: case.name)
def test_reference_error_attribution(native, case):
    """Report all three comparisons needed to localize a numerical regression.

    The declared tolerance is the contract, and the two reference legs are
    already covered case-by-case elsewhere. What this adds is the third leg
    and a single message carrying all three, so a failure says *where* the
    error entered: a regression that moves the interpreted and native legs
    together is the algorithm, one that moves only the native leg is the
    compiler, and native-vs-interpreted isolates the latter without a
    reference at all.

    These are measured errors, not portable invariants — they are evidence
    about the source of a regression, never an accuracy claim.
    """
    interpreted_modules = {"descriptive": interp, "distributions": dist_interp}

    with warnings.catch_warnings():
        # Edge inputs in the registry legitimately trip invalid-value warnings.
        warnings.simplefilter("ignore", RuntimeWarning)
        interpreted_leg = run_case(case, interpreted_modules, source="hardcoded")
        native_leg = run_case(case, native, source="hardcoded")
        cross_leg = (
            None
            if interpreted_leg.error or native_leg.error
            else compare(
                native_leg.got,
                interpreted_leg.got,
                rtol=case.rtol,
                atol=case.atol,
                check_signed_zero=case.check_signed_zero,
            )
        )

    message = (
        f"{case.name}: interpreted-vs-reference={interpreted_leg.worst_error:.6g}, "
        f"native-vs-reference={native_leg.worst_error:.6g}, "
        f"native-vs-interpreted="
        f"{'n/a' if cross_leg is None else format(cross_leg.worst_error, '.6g')} "
        f"tolerance units"
    )
    assert interpreted_leg.passed, f"{message}\n  {interpreted_leg.diagnostic}"
    assert native_leg.passed, f"{message}\n  {native_leg.diagnostic}"
    assert cross_leg is not None and cross_leg.passed, message
