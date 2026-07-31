"""Compiled NumPy extension vs. interpreted mode.

Builds ppstats as a CPython extension module once per session, then
verifies that every registered gufunc agrees with the interpreted POST
Python implementation, including batch broadcasting behavior.

Interpreted references come from ppstats._descriptive directly — the
package namespace may already prefer an installed native module.
"""

import importlib.util
import math
import shutil
import warnings

import pytest
import ppspecial

np = pytest.importorskip("numpy")

from _accuracy import (
    ACCURACY_CASES,
    DISTRIBUTION_EDGE_CASES,
    expected_outcomes_match,
    run_case,
    run_distribution_edge_case,
)
from _summation_cases import SUMMATION_CASES, sumsq_growth
import ppstats._descriptive as interp
import ppstats._distributions as dist_interp
import ppstats._correlation as correlation_interp

cc = shutil.which("cc") or shutil.which("clang") or shutil.which("gcc")

pytestmark = pytest.mark.skipif(cc is None, reason="No C compiler available")

PUBLIC = [case.name for case in ACCURACY_CASES]


@pytest.fixture(scope="module")
def native(tmp_path_factory):
    from postpyc.build import build_file
    from pathlib import Path
    import sysconfig
    import ppstats

    out_dir = tmp_path_factory.mktemp("ppstats-ext")
    # Use the interpreter's extension suffix (.pyd on Windows) so
    # spec_from_file_location resolves an extension loader everywhere.
    ext_suffix = sysconfig.get_config_var("EXT_SUFFIX")
    ext = build_file(
        Path(ppstats.__file__),
        ext_module=True,
        module_name="ppstats_native_test",
        output=out_dir / f"ppstats_native_test{ext_suffix}",
        search_paths=[Path(ppspecial.__file__).resolve().parent.parent],
    )
    spec = importlib.util.spec_from_file_location("ppstats_native_test", str(ext))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_all_public_gufuncs_registered(native):
    registered = {n for n in dir(native) if not n.startswith("_")}
    assert set(PUBLIC) <= registered
    for name in PUBLIC:
        assert isinstance(getattr(native, name), np.ufunc), name


@pytest.mark.parametrize("case", ACCURACY_CASES, ids=lambda case: case.name)
def test_native_matches_hardcoded_accuracy_case(native, case):
    result = run_case(case, native, source="hardcoded")
    assert result.passed, result.diagnostic


# The T2.4 summation contracts, pinned against *absolute* hardcoded references
# in compiled mode.  Most other native tests here assert cross-mode agreement,
# which by construction cannot catch a defect present in both modes — if a
# summation strategy regresses, interpreted and native regress together and
# still agree.  These cases close that gap.  Verified by scripts/mutation_check.py.
@pytest.mark.parametrize(
    "entry", SUMMATION_CASES, ids=lambda entry: entry.case_id
)
def test_native_matches_summation_contract(native, entry):
    result = run_case(entry.accuracy_case(), native, source="hardcoded")
    assert result.passed, result.diagnostic


def test_native_variance_equals_moment_two_on_ill_conditioned_vector(native):
    """variance(a) and moment(a, 2) must agree bit-exactly in compiled mode.

    Compensating ``_sumsq`` while leaving the moment accumulator naive made
    these diverge by 1.11e-11 — worse than the published 1e-12 contract — where
    previously both were naive and agreed exactly.  Pinned here for the compiled
    path as well as the interpreted one.
    """
    values = np.asarray(sumsq_growth(100_000), dtype=float)
    assert float(native.variance(values)).hex() == float(
        native.moment(values, 2)
    ).hex()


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


def test_pearsonr_statistic_compiled_matches_interpreted_and_broadcasts(native):
    x = np.array([[1.0, 2.0, 3.0], [1.0, 3.0, 2.0]])
    y = np.array([2.0, 4.0, 6.0])
    expected = correlation_interp.pearsonr_statistic(x, y)
    np.testing.assert_allclose(native.pearsonr_statistic(x, y), expected, rtol=1e-13)


def test_pearsonr_statistic_compiled_edge_cases(native):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        assert np.isnan(native.pearsonr_statistic([3.0, 3.0], [1.0, 2.0]))
        assert np.isnan(native.pearsonr_statistic(np.asarray([]), np.asarray([])))
    assert native.pearsonr_statistic([1.0, 2.0], [4.0, 3.0]) == -1.0
    # Non-round-number n==2 pair: exact only if the compiled kernel's
    # exact-sign shortcut actually runs (the general formula alone lands
    # one ULP off exact here). scipy.stats.pearsonr(
    #     [-7.038124288650347, -7.451089614357224],
    #     [-3.8348330013973264, 7.9796297748518015],
    # ).statistic
    assert native.pearsonr_statistic(
        [-7.038124288650347, -7.451089614357224],
        [-3.8348330013973264, 7.9796297748518015],
    ) == -1.0
    with pytest.raises(ValueError):
        native.pearsonr_statistic([1.0, 2.0], [1.0, 2.0, 3.0])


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


def test_native_distribution_tail_and_standardized_support_regressions(native):
    ppf_names = (
        "norm_ppf", "logistic_ppf", "expon_ppf", "uniform_ppf",
        "laplace_ppf", "cauchy_ppf",
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for name in ppf_names:
            got = getattr(native, name)(np.array([-np.inf, np.inf]), 0.0, 1.0)
            assert np.all(np.isnan(got)), (name, got)

    assert native.expon_pdf(-1e-300, 0.0, 1e300) == 1e-300
    # Sign-checked, not just `== 0.0`: the interpreted test requires +0.0 here,
    # so accepting either zero sign natively would hide a cross-mode divergence.
    native_cdf = float(native.expon_cdf(-1e-300, 0.0, 1e300))
    assert native_cdf == 0.0 and math.copysign(1.0, native_cdf) == 1.0
    assert native.expon_pdf(1e10, 0.0, -1.0) == 0.0
    assert native.expon_cdf(1e10, 0.0, -1.0) == 0.0

    # The valid-boundary signed-zero contract, pinned in compiled mode too.
    for name, q in (
        ("expon_ppf", 0.0), ("uniform_ppf", 0.0),
        ("laplace_ppf", 0.5), ("cauchy_ppf", 0.5),
    ):
        got = float(getattr(native, name)(q, -0.0, 2.0))
        assert got == 0.0 and math.copysign(1.0, got) == 1.0, (name, got)

    np.testing.assert_allclose(
        native.cauchy_cdf(np.array([-1e10, -1e100, -1e300]), 0.0, 1.0),
        np.array([3.183098861837907e-11, 3.183098861837907e-101,
                  3.183098861837907e-301]),
        rtol=1e-15,
        atol=0.0,
    )
    np.testing.assert_allclose(
        native.cauchy_ppf(np.array([1e-16, 1e-17, 1e-300]), 0.0, 1.0),
        np.array([-3183098861837907.0, -3.1830988618379064e16,
                  -3.183098861837907e299]),
        rtol=1e-15,
        atol=0.0,
    )
    assert native.cauchy_cdf(1e10, 0.0, 1.0) == pytest.approx(
        0.999999999968169, rel=1e-15, abs=0.0
    )
    assert native.cauchy_ppf(np.nextafter(1.0, 0.0), 0.0, 1.0) == pytest.approx(
        2867080569611329.5, rel=1e-15, abs=0.0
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
