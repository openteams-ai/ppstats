"""Canonical baseline accuracy cases and comparison logic for ppstats.

The registry supplies one representative case per public kernel; it is baseline
coverage, not a full domain table. The default reference path is deliberately
scipy-free: every expected value is copied from the cited scipy 1.18.0/numpy
calls in the existing kernel tests. Live scipy references are an explicit,
lazy adapter selected by callers.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
import importlib
import math
from typing import Any

from _distribution_edge_registry import EDGE_ROWS
from scripts.distribution_edge_probe import ProbeInput, float_from_token


GENERAL_RTOL = 1e-12
GENERAL_ATOL = 1e-14
NORM_CDF_RTOL = 0.0
NORM_CDF_ATOL = 1.2e-7
NORM_PPF_RTOL = 0.0
NORM_PPF_ATOL = 5e-7
NORM_PPF_ATOL_PER_SCALE = 2.5e-7


class ReferenceUnavailable(RuntimeError):
    """Raised when an explicitly requested live reference cannot be loaded."""


LiveAdapter = Callable[[Any, Any, tuple[Any, ...]], Any]


@dataclass(frozen=True)
class AccuracyCase:
    """One deterministic public-kernel baseline accuracy contract."""

    name: str
    family: str
    inputs: tuple[Any, ...]
    expected: Any
    reference_label: str
    live_adapter: LiveAdapter
    domain: str
    rtol: float = GENERAL_RTOL
    atol: float = GENERAL_ATOL
    check_signed_zero: bool = False


@dataclass(frozen=True)
class Comparison:
    """Structured diagnostics for one exact-shape elementwise comparison."""

    passed: bool
    got_shape: tuple[int, ...]
    reference_shape: tuple[int, ...]
    worst_error: float
    worst_index: tuple[int, ...] | None
    got_value: Any = None
    reference_value: Any = None
    mismatch_count: int = 0
    reason: str | None = None


@dataclass(frozen=True)
class CaseResult:
    """Result of evaluating one case against one module adapter."""

    case: AccuracyCase
    source: str
    got: Any = None
    reference: Any = None
    comparison: Comparison | None = None
    error: str | None = None

    @property
    def passed(self) -> bool:
        return self.error is None and self.comparison is not None and self.comparison.passed

    @property
    def worst_error(self) -> float:
        if self.comparison is None:
            return math.inf
        return self.comparison.worst_error

    @property
    def diagnostic(self) -> str:
        prefix = f"{self.case.name} [{self.source}]"
        if self.error is not None:
            return f"{prefix}: {self.error}"
        if self.comparison is None:
            return f"{prefix}: no comparison result"
        if self.comparison.passed:
            return f"{prefix}: pass ({self.comparison.worst_error:.6g} tolerance units)"
        return f"{prefix}: {self.comparison.reason}"


def _as_array(np: Any, value: Any) -> Any:
    return np.asarray(value, dtype=float)


def _numpy_mean(np: Any, _stats: Any, inputs: tuple[Any, ...]) -> Any:
    return np.mean(_as_array(np, inputs[0]), axis=-1)


def _numpy_variance(np: Any, _stats: Any, inputs: tuple[Any, ...]) -> Any:
    return np.var(_as_array(np, inputs[0]), axis=-1)


def _stats_reduction(method: str, *, parameter: str | None = None) -> LiveAdapter:
    def evaluate(np: Any, stats: Any, inputs: tuple[Any, ...]) -> Any:
        values = _as_array(np, inputs[0])
        kwargs: dict[str, Any] = {"axis": -1}
        if parameter is not None:
            kwargs[parameter] = inputs[1]
        return getattr(stats, method)(values, **kwargs)

    return evaluate


def _stats_distribution(family: str, method: str) -> LiveAdapter:
    def evaluate(_np: Any, stats: Any, inputs: tuple[Any, ...]) -> Any:
        value, loc, scale = inputs
        return getattr(getattr(stats, family), method)(value, loc=loc, scale=scale)

    return evaluate


def _pearsonr_statistic(np: Any, stats: Any, inputs: tuple[Any, ...]) -> Any:
    return stats.pearsonr(_as_array(np, inputs[0]), _as_array(np, inputs[1]), axis=-1).statistic


_GMEAN = _stats_reduction("gmean")
_HMEAN = _stats_reduction("hmean")
_MOMENT = _stats_reduction("moment", parameter="order")
_SKEW = _stats_reduction("skew")
_KURTOSIS = _stats_reduction("kurtosis")
_SEM = _stats_reduction("sem", parameter="ddof")
_ZSCORE = _stats_reduction("zscore", parameter="ddof")

_A1 = (1.0, 2.0, 3.0, 4.0, 5.0)
_A2 = (1.0, 2.0, 3.0, 4.0, 10.0)
_A3 = (0.5, 1.5, 2.5, 3.5, 4.5, 10.0)


# This single ordered registry provides one canonical baseline case per public
# kernel; it is deliberately not a full domain table. Expected values are
# copied from the scipy 1.18.0/numpy calls cited beside the same constants in
# test_descriptive.py and test_distributions.py.
ACCURACY_CASES: tuple[AccuracyCase, ...] = (
    AccuracyCase("mean", "descriptive", (_A3,), 3.75, "numpy.mean", _numpy_mean,
                 "finite non-empty real vector"),
    AccuracyCase("variance", "descriptive", (_A3,), 9.479166666666666,
                 "numpy.var", _numpy_variance, "finite non-empty real vector; ddof=0"),
    AccuracyCase("gmean", "descriptive", (_A3,), 2.5805580817082,
                 "scipy.stats.gmean", _GMEAN, "positive finite non-empty vector"),
    AccuracyCase("hmean", "descriptive", (_A3,), 1.632829373650108,
                 "scipy.stats.hmean", _HMEAN, "positive finite non-empty vector"),
    AccuracyCase("moment", "descriptive", (_A2, 3), 36.0,
                 "scipy.stats.moment", _MOMENT, "finite non-empty vector; integer order=3"),
    AccuracyCase("skew", "descriptive", (_A3,), 1.124304844072362,
                 "scipy.stats.skew", _SKEW, "finite non-constant vector; biased Fisher-Pearson"),
    AccuracyCase("kurtosis", "descriptive", (_A3,), 0.08987320371935814,
                 "scipy.stats.kurtosis", _KURTOSIS, "finite non-constant vector; biased Fisher excess"),
    AccuracyCase("sem", "descriptive", (_A3, 1), 1.3768926368215257,
                 "scipy.stats.sem", _SEM, "finite non-empty vector; ddof=1 < n"),
    AccuracyCase(
        "zscore",
        "descriptive",
        (_A1, 0),
        (-1.4142135623730951, -0.7071067811865476, 0.0,
         0.7071067811865476, 1.4142135623730951),
        "scipy.stats.zscore",
        _ZSCORE,
        "finite non-constant vector; ddof=0",
    ),
    AccuracyCase("norm_pdf", "distributions", (1.5, 0.5, 2.0),
                 0.17603266338214976, "scipy.stats.norm.pdf",
                 _stats_distribution("norm", "pdf"), "scale > 0; finite x"),
    AccuracyCase("norm_cdf", "distributions", (1.5, 0.5, 2.0),
                 0.6914624612740131, "scipy.stats.norm.cdf",
                 _stats_distribution("norm", "cdf"), "scale > 0; finite x",
                 NORM_CDF_RTOL, NORM_CDF_ATOL),
    AccuracyCase("norm_ppf", "distributions", (0.4013, 0.5, 2.0),
                 3.2718859991509586e-05, "scipy.stats.norm.ppf",
                 _stats_distribution("norm", "ppf"),
                 "scale > 0; 0 < q < 1; canonical zero crossing",
                 NORM_PPF_RTOL, NORM_PPF_ATOL),
    AccuracyCase("logistic_pdf", "distributions", (1.5, 0.5, 2.0),
                 0.11750185610079725, "scipy.stats.logistic.pdf",
                 _stats_distribution("logistic", "pdf"), "scale > 0; finite x"),
    AccuracyCase("logistic_cdf", "distributions", (1.5, 0.5, 2.0),
                 0.6224593312018546, "scipy.stats.logistic.cdf",
                 _stats_distribution("logistic", "cdf"), "scale > 0; finite x"),
    AccuracyCase("logistic_ppf", "distributions", (0.8, 0.5, 2.0),
                 3.2725887222397816, "scipy.stats.logistic.ppf",
                 _stats_distribution("logistic", "ppf"), "scale > 0; 0 < q < 1"),
    AccuracyCase("expon_pdf", "distributions", (1.5, 0.5, 2.0),
                 0.3032653298563167, "scipy.stats.expon.pdf",
                 _stats_distribution("expon", "pdf"), "scale > 0; x >= loc"),
    AccuracyCase("expon_cdf", "distributions", (1.5, 0.5, 2.0),
                 0.3934693402873666, "scipy.stats.expon.cdf",
                 _stats_distribution("expon", "cdf"), "scale > 0; x >= loc"),
    AccuracyCase("expon_ppf", "distributions", (0.8, 0.5, 2.0),
                 3.718875824868201, "scipy.stats.expon.ppf",
                 _stats_distribution("expon", "ppf"), "scale > 0; 0 < q < 1"),
    AccuracyCase("uniform_pdf", "distributions", (1.5, 0.5, 2.0),
                 0.5, "scipy.stats.uniform.pdf",
                 _stats_distribution("uniform", "pdf"), "scale > 0; loc <= x <= loc + scale"),
    AccuracyCase("uniform_cdf", "distributions", (1.5, 0.5, 2.0),
                 0.5, "scipy.stats.uniform.cdf",
                 _stats_distribution("uniform", "cdf"), "scale > 0; finite x"),
    AccuracyCase("uniform_ppf", "distributions", (0.8, 0.5, 2.0),
                 2.1, "scipy.stats.uniform.ppf",
                 _stats_distribution("uniform", "ppf"), "scale > 0; 0 < q < 1"),
    AccuracyCase("laplace_pdf", "distributions", (1.5, 0.5, 2.0),
                 0.15163266492815836, "scipy.stats.laplace.pdf",
                 _stats_distribution("laplace", "pdf"), "scale > 0; finite x"),
    AccuracyCase("laplace_cdf", "distributions", (1.5, 0.5, 2.0),
                 0.6967346701436833, "scipy.stats.laplace.cdf",
                 _stats_distribution("laplace", "cdf"), "scale > 0; finite x"),
    AccuracyCase("laplace_ppf", "distributions", (0.8, 0.5, 2.0),
                 2.3325814637483107, "scipy.stats.laplace.ppf",
                 _stats_distribution("laplace", "ppf"), "scale > 0; 0 < q < 1"),
    AccuracyCase("cauchy_pdf", "distributions", (1.5, 0.5, 2.0),
                 0.12732395447351627, "scipy.stats.cauchy.pdf",
                 _stats_distribution("cauchy", "pdf"), "scale > 0; finite x"),
    AccuracyCase("cauchy_cdf", "distributions", (1.5, 0.5, 2.0),
                 0.6475836176504333, "scipy.stats.cauchy.cdf",
                 _stats_distribution("cauchy", "cdf"), "scale > 0; finite x"),
    AccuracyCase("cauchy_ppf", "distributions", (0.8, 0.5, 2.0),
                 3.252763840942347, "scipy.stats.cauchy.ppf",
                 _stats_distribution("cauchy", "ppf"), "scale > 0; 0 < q < 1"),
    # scipy.stats.pearsonr([1,2,3,4,10], [2,1,4,3,8], axis=-1).statistic
    AccuracyCase("pearsonr_statistic", "correlation",
                 (_A2, (2.0, 1.0, 4.0, 3.0, 8.0)), 0.9421630606623848,
                 "scipy.stats.pearsonr", _pearsonr_statistic,
                 "finite paired nonconstant vectors with per-element deviation "
                 "from the mean in roughly [1e-162, 1e150] (see "
                 "docs/issues/ppstats-correlation-domain-boundary.md for the "
                 "underflow/overflow boundary outside that range)"),
)


def reference_for(
    case: AccuracyCase,
    *,
    source: str = "hardcoded",
    importer: Callable[[str], Any] | None = None,
) -> Any:
    """Return a hardcoded or explicitly requested live scipy reference."""

    if source == "hardcoded":
        return case.expected
    if source != "scipy":
        raise ValueError(f"unknown reference source {source!r}; use 'hardcoded' or 'scipy'")

    import_module = importer or importlib.import_module
    try:
        np = import_module("numpy")
        stats = import_module("scipy.stats")
    except ImportError as exc:
        raise ReferenceUnavailable(
            "live scipy reference requested but numpy/scipy are unavailable; "
            "install both (for example `python -m pip install numpy scipy`) "
            "or use `--reference hardcoded`"
        ) from exc
    return case.live_adapter(np, stats, case.inputs)


def _shape_and_values(value: Any) -> tuple[tuple[int, ...], list[Any]]:
    shape_attr = getattr(value, "shape", None)
    if shape_attr is not None:
        shape = tuple(int(size) for size in shape_attr)
        if shape == ():
            item = value.item() if hasattr(value, "item") else value
            return (), [item]
        flat = getattr(value, "flat", None)
        if flat is not None:
            return shape, list(flat)

    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        if len(value) == 0:
            return (0,), []
        children = [_shape_and_values(item) for item in value]
        child_shape = children[0][0]
        if any(shape != child_shape for shape, _values in children[1:]):
            raise ValueError("ragged arrays do not have an exact comparable shape")
        values = [item for _shape, child_values in children for item in child_values]
        return (len(value),) + child_shape, values

    return (), [value]


def _unravel_index(flat_index: int, shape: tuple[int, ...]) -> tuple[int, ...]:
    if not shape:
        return ()
    result = [0] * len(shape)
    for axis in range(len(shape) - 1, -1, -1):
        result[axis] = flat_index % shape[axis]
        flat_index //= shape[axis]
    return tuple(result)


def _is_nan(value: Any) -> bool:
    try:
        return math.isnan(value)
    except TypeError:
        return False


def _is_infinite(value: Any) -> bool:
    try:
        return math.isinf(value)
    except TypeError:
        return False


def _element_error(
    got: Any,
    reference: Any,
    rtol: float,
    atol: float,
    check_signed_zero: bool,
) -> tuple[float, str | None]:
    got_nan = _is_nan(got)
    reference_nan = _is_nan(reference)
    if got_nan or reference_nan:
        if got_nan and reference_nan:
            return 0.0, None
        return math.inf, "NaN mismatch"

    got_inf = _is_infinite(got)
    reference_inf = _is_infinite(reference)
    if got_inf or reference_inf:
        if got_inf and reference_inf and got == reference:
            return 0.0, None
        if got_inf and reference_inf:
            return math.inf, "opposite-sign infinity mismatch"
        return math.inf, "finite/infinite mismatch"

    if check_signed_zero and got == reference == 0:
        try:
            signs_match = math.copysign(1.0, got) == math.copysign(1.0, reference)
        except TypeError:
            signs_match = True
        if not signs_match:
            return math.inf, "signed-zero mismatch"

    denominator = atol + rtol * abs(reference)
    if denominator == 0.0:
        if got == reference:  # Includes +0.0 and -0.0 unless sign checks are enabled.
            return 0.0, None
        return math.inf, "unequal values with zero tolerance"

    error = abs(got - reference) / denominator
    if error <= 1.0:
        return float(error), None
    return float(error), "tolerance exceeded"


def compare(
    got: Any,
    reference: Any,
    *,
    rtol: float = GENERAL_RTOL,
    atol: float = GENERAL_ATOL,
    check_signed_zero: bool = False,
) -> Comparison:
    """Compare exact-shape scalar/array values in tolerance units.

    The elementwise criterion is ``abs(got-ref)/(atol+rtol*abs(ref)) <= 1``.
    Matching NaNs and same-sign infinities are equal; every other non-finite
    pairing is a mismatch. Matching empty arrays pass with zero worst error.
    Numerically equal signed zeros compare equal by default; callers may opt
    into sign-sensitive checks with ``check_signed_zero=True``.
    """

    if rtol < 0.0 or atol < 0.0:
        raise ValueError("rtol and atol must be non-negative")

    try:
        got_shape, got_values = _shape_and_values(got)
    except ValueError as exc:
        return Comparison(False, (), (), math.inf, None, reason=f"invalid got value: {exc}")
    try:
        reference_shape, reference_values = _shape_and_values(reference)
    except ValueError as exc:
        return Comparison(False, got_shape, (), math.inf, None,
                          reason=f"invalid reference value: {exc}")

    if got_shape != reference_shape:
        return Comparison(
            False,
            got_shape,
            reference_shape,
            math.inf,
            None,
            mismatch_count=1,
            reason=f"shape mismatch: got {got_shape}, reference {reference_shape}",
        )

    if not got_values:
        return Comparison(True, got_shape, reference_shape, 0.0, None)

    worst_error = -1.0
    worst_flat_index = 0
    worst_reason: str | None = None
    mismatch_count = 0
    for flat_index, (got_value, reference_value) in enumerate(zip(got_values, reference_values)):
        error, reason = _element_error(
            got_value, reference_value, rtol, atol, check_signed_zero
        )
        if reason is not None:
            mismatch_count += 1
        if error > worst_error:
            worst_error = error
            worst_flat_index = flat_index
            worst_reason = reason

    worst_index = _unravel_index(worst_flat_index, got_shape)
    got_value = got_values[worst_flat_index]
    reference_value = reference_values[worst_flat_index]
    passed = mismatch_count == 0
    reason = None
    if not passed:
        reason = (
            f"{worst_reason} at index {worst_index}: got {got_value!r}, "
            f"reference {reference_value!r}, error {worst_error:.6g} tolerance units"
        )
    return Comparison(
        passed,
        got_shape,
        reference_shape,
        worst_error,
        worst_index,
        got_value,
        reference_value,
        mismatch_count,
        reason,
    )


def run_case(
    case: AccuracyCase,
    modules: Any,
    *,
    source: str = "hardcoded",
    importer: Callable[[str], Any] | None = None,
) -> CaseResult:
    """Run a case against family modules or one native-style module.

    ``modules`` may be a mapping from ``descriptive``/``distributions`` to the
    interpreted family modules, or one module exposing every public name (the
    native extension seam). Kernel/reference execution failures become results
    so reports can continue; an unavailable explicitly requested scipy setup is
    raised as :class:`ReferenceUnavailable`.
    """

    try:
        expected = reference_for(case, source=source, importer=importer)
    except ReferenceUnavailable:
        raise
    except Exception as exc:  # Reference computation is a reportable row failure.
        return CaseResult(case, source, error=f"reference {type(exc).__name__}: {exc}")

    try:
        module = modules[case.family] if isinstance(modules, Mapping) else modules
        got = getattr(module, case.name)(*case.inputs)
    except Exception as exc:  # Kernel failures must not abort the remaining rows.
        return CaseResult(case, source, reference=expected,
                          error=f"{type(exc).__name__}: {exc}")

    comparison = compare(
        got,
        expected,
        rtol=case.rtol,
        atol=case.atol,
        check_signed_zero=case.check_signed_zero,
    )
    return CaseResult(case, source, got, expected, comparison)


@dataclass(frozen=True)
class ExpectedOutcome:
    """A non-finite, exact-value, or exception expectation for an edge case."""

    kind: str
    value: float | None = None
    exception_type: type[BaseException] | None = None

    def describe(self) -> str:
        if self.kind == "raises":
            assert self.exception_type is not None
            return f"raises {self.exception_type.__name__}"
        if self.kind == "value":
            return repr(self.value)
        return self.kind


@dataclass(frozen=True)
class DistributionEdgeCase:
    """A pinned distribution-domain outcome in both ppstats execution modes.

    ``blocker`` is the mandatory classification for any outcome that differs
    from the recorded SciPy value beyond the kernel's documented tolerance.
    It is ``None`` only when both modes are within that tolerance.
    """

    case_id: str
    name: str
    inputs: tuple[float, float, float]
    reference_call: str
    scipy: ExpectedOutcome
    interpreted: ExpectedOutcome
    native: ExpectedOutcome
    blocker: str | None = None


def _value(value: float) -> ExpectedOutcome:
    return ExpectedOutcome("value", value=value)


NAN_OUTCOME = ExpectedOutcome("nan")
POS_INF_OUTCOME = ExpectedOutcome("+inf")
NEG_INF_OUTCOME = ExpectedOutcome("-inf")
ZERO_DIVISION_OUTCOME = ExpectedOutcome("raises", exception_type=ZeroDivisionError)


def _outcome_matches(got: Any, expected: ExpectedOutcome) -> bool:
    if expected.kind == "value":
        if got != expected.value:
            return False
        if got == 0.0:
            assert expected.value is not None
            return math.copysign(1.0, float(got)) == math.copysign(1.0, expected.value)
        return True
    if expected.kind == "nan":
        return _is_nan(got)
    if expected.kind == "+inf":
        return got == math.inf
    if expected.kind == "-inf":
        return got == -math.inf
    raise AssertionError(f"unsupported outcome kind {expected.kind!r}")


def expected_outcomes_match(got: ExpectedOutcome, expected: ExpectedOutcome) -> bool:
    """Compare two outcomes, retaining the sign of a zero-valued result."""

    if got.kind != expected.kind:
        return False
    if got.kind == "raises":
        return got.exception_type is expected.exception_type
    if got.kind != "value":
        return True
    assert got.value is not None
    return _outcome_matches(got.value, expected)


def distribution_outcome_matches_scipy(
    case: DistributionEdgeCase, outcome: ExpectedOutcome
) -> bool:
    """Apply the checked-in SciPy tolerance policy without importing SciPy.

    Normal CDF/PPF inherit ppspecial's documented absolute-error bounds.  All
    other distribution values use the default relative/absolute comparator;
    exact non-finite categories and exception types remain exact.
    """

    reference = case.scipy
    if outcome.kind != reference.kind:
        return False
    if outcome.kind == "raises":
        return outcome.exception_type is reference.exception_type
    if outcome.kind != "value":
        return True

    assert outcome.value is not None and reference.value is not None
    # Signed zero is compared by sign, matching the probe-side policy.  The
    # generic comparator treats -0.0 and +0.0 as numerically equal, which would
    # let a zero-sign regression pass as a match and so escape classification.
    if outcome.value == 0.0 and reference.value == 0.0:
        return math.copysign(1.0, outcome.value) == math.copysign(
            1.0, reference.value
        )
    rtol = GENERAL_RTOL
    atol = NORM_CDF_ATOL if case.name == "norm_cdf" else GENERAL_ATOL
    scale = case.inputs[2]
    if case.name == "norm_ppf" and math.isfinite(scale):
        atol = NORM_PPF_ATOL_PER_SCALE * abs(scale)
    if case.name in {"norm_cdf", "norm_ppf"}:
        rtol = 0.0
    return compare(outcome.value, reference.value, rtol=rtol, atol=atol).passed


def distribution_scipy_mismatching_modes(case: DistributionEdgeCase) -> tuple[str, ...]:
    """Return modes whose pinned outcomes need a compatibility classification."""

    return tuple(
        mode for mode in ("interpreted", "native")
        if not distribution_outcome_matches_scipy(case, getattr(case, mode))
    )


def run_distribution_edge_case(
    case: DistributionEdgeCase, module: Any, *, mode: str
) -> str | None:
    """Return actionable diagnostics, or ``None`` when a pinned edge case passes."""

    expected = getattr(case, mode)
    try:
        got = getattr(module, case.name)(*case.inputs)
    except Exception as exc:
        if expected.kind == "raises" and isinstance(exc, expected.exception_type):
            return None
        blocker = f" ({case.blocker})" if case.blocker else ""
        return (
            f"{case.case_id} [{mode}] {case.name}{case.inputs}: expected "
            f"{expected.describe()}, got raises {type(exc).__name__}: {exc}{blocker}"
        )
    if expected.kind == "raises" or not _outcome_matches(got, expected):
        blocker = f" ({case.blocker})" if case.blocker else ""
        return (
            f"{case.case_id} [{mode}] {case.name}{case.inputs}: expected "
            f"{expected.describe()}, got {got!r}{blocker}"
        )
    return None


def scipy_distribution_edge_outcome(case: DistributionEdgeCase) -> ExpectedOutcome:
    """Evaluate the optional live SciPy reference without changing default imports."""

    _np = importlib.import_module("numpy")
    stats = importlib.import_module("scipy.stats")
    family, method = case.name.rsplit("_", 1)
    try:
        got = getattr(getattr(stats, family), method)(
            case.inputs[0], loc=case.inputs[1], scale=case.inputs[2]
        )
    except Exception as exc:
        return ExpectedOutcome("raises", exception_type=type(exc))
    if _is_nan(got):
        return NAN_OUTCOME
    if got == math.inf:
        return POS_INF_OUTCOME
    if got == -math.inf:
        return NEG_INF_OUTCOME
    return _value(float(got))


_FAMILIES = ("norm", "logistic", "expon", "uniform", "laplace", "cauchy")
_PDF_CDF = tuple(f"{family}_{method}" for family in _FAMILIES for method in ("pdf", "cdf"))
_PPFS = tuple(f"{family}_ppf" for family in _FAMILIES)
_SCALE_BLOCKER = "postpython#36: finite invalid scale cannot compile to NaN"
_Q_BLOCKER = "postpython#36: finite out-of-range q cannot compile to NaN"
_ENDPOINT_BLOCKER = "postpython#36: true infinity endpoint unavailable"


def _scipy_call(name: str, inputs: tuple[float, float, float]) -> str:
    def argument(value: float) -> str:
        if _is_nan(value):
            return "float('nan')"
        if value == math.inf:
            return "float('inf')"
        if value == -math.inf:
            return "-float('inf')"
        if value == 0.0 and math.copysign(1.0, value) < 0.0:
            return "-0.0"
        return repr(value)

    family, method = name.rsplit("_", 1)
    value, loc, scale = inputs
    return (
        f"scipy.stats.{family}.{method}({argument(value)}, "
        f"loc={argument(loc)}, scale={argument(scale)})"
    )


def _edge(
    case_id: str,
    name: str,
    inputs: tuple[float, float, float],
    scipy: ExpectedOutcome,
    interpreted: ExpectedOutcome,
    native: ExpectedOutcome,
    blocker: str | None = None,
) -> DistributionEdgeCase:
    return DistributionEdgeCase(
        case_id, name, inputs, _scipy_call(name, inputs), scipy, interpreted, native, blocker
    )


def _build_distribution_edge_cases() -> tuple[DistributionEdgeCase, ...]:
    """Decode the checked-in, role-derived probe artifact without SciPy."""

    def outcome(encoded: tuple[str, str | None]) -> ExpectedOutcome:
        kind, payload = encoded
        if kind == "nan":
            return NAN_OUTCOME
        if kind == "+inf":
            return POS_INF_OUTCOME
        if kind == "-inf":
            return NEG_INF_OUTCOME
        if kind == "raises":
            exceptions = {"ZeroDivisionError": ZeroDivisionError}
            return ExpectedOutcome("raises", exception_type=exceptions[payload])
        assert kind == "value" and payload is not None
        return _value(float_from_token(payload))

    cases = []
    for name, tokens, scipy, interpreted, native, blocker in EDGE_ROWS:
        inputs = tuple(float_from_token(token) for token in tokens)
        probe_input = ProbeInput(name, inputs)
        cases.append(_edge(
            probe_input.case_id, name, inputs, outcome(scipy), outcome(interpreted),
            outcome(native), blocker,
        ))
    return tuple(cases)


DISTRIBUTION_EDGE_CASES = _build_distribution_edge_cases()
