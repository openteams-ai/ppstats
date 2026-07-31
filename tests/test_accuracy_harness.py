"""Focused contract tests for the shared accuracy harness."""

import builtins
import importlib
import importlib.util
import inspect
import math
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

from _accuracy import (
    ACCURACY_CASES,
    DISTRIBUTION_EDGE_CASES,
    AccuracyCase,
    DistributionEdgeCase,
    ExpectedOutcome,
    ReferenceUnavailable,
    compare,
    distribution_outcome_matches_scipy,
    expected_outcomes_match,
    reference_for,
    run_case,
    run_distribution_edge_case,
    scipy_distribution_edge_outcome,
)
from scripts.distribution_edge_probe import (
    LOCS,
    PPF_QS,
    ProbeInput,
    SCALES,
    _FINITE_EXTREMES,
    _NDTRI_DEBT_QS,
    _blocker,
    exhaustive_inputs,
    float_token,
    x_values,
)


def test_compare_uses_tolerance_units_at_and_beyond_threshold():
    at_threshold = compare(2.0, 1.0, rtol=0.5, atol=0.5)
    beyond_threshold = compare(2.1, 1.0, rtol=0.5, atol=0.5)

    assert at_threshold.passed
    assert at_threshold.worst_error == 1.0
    assert not beyond_threshold.passed
    assert beyond_threshold.worst_error > 1.0


def test_compare_arrays_reports_the_worst_element():
    result = compare([1.0, 2.25, 3.05], [1.0, 2.0, 3.0], rtol=0.0, atol=0.1)

    assert not result.passed
    assert result.got_shape == result.reference_shape == (3,)
    assert result.worst_index == (1,)
    assert result.got_value == 2.25
    assert result.reference_value == 2.0
    assert result.worst_error == pytest.approx(2.5)
    assert result.mismatch_count == 1
    assert "tolerance exceeded" in result.reason


def test_compare_rejects_shape_mismatch_even_when_values_match():
    result = compare([1.0, 2.0], [[1.0, 2.0]], rtol=1.0, atol=1.0)

    assert not result.passed
    assert result.got_shape == (2,)
    assert result.reference_shape == (1, 2)
    assert result.worst_error == math.inf
    assert "shape mismatch" in result.reason


@pytest.mark.parametrize(
    "got,reference,diagnostic",
    [
        ([[1.0], [2.0, 3.0]], [[1.0], [2.0]], "invalid got value"),
        ([[1.0], [2.0]], [[1.0], [2.0, 3.0]], "invalid reference value"),
    ],
)
def test_compare_rejects_ragged_inputs(got, reference, diagnostic):
    result = compare(got, reference)

    assert not result.passed
    assert result.worst_error == math.inf
    assert diagnostic in result.reason
    assert "ragged arrays" in result.reason


def test_compare_zero_tolerances_require_numeric_equality():
    assert compare(1.0, 1.0, rtol=0.0, atol=0.0).passed
    mismatch = compare(1.0, 1.0000000000000002, rtol=0.0, atol=0.0)

    assert not mismatch.passed
    assert mismatch.worst_error == math.inf
    assert "zero tolerance" in mismatch.reason


@pytest.mark.parametrize(
    "got,reference,passed",
    [
        (math.nan, math.nan, True),
        (math.nan, 1.0, False),
        (1.0, math.nan, False),
        (math.inf, math.inf, True),
        (-math.inf, -math.inf, True),
        (math.inf, -math.inf, False),
        (math.inf, 1.0, False),
        (1.0, math.inf, False),
    ],
)
def test_compare_nonfinite_values(got, reference, passed):
    result = compare(got, reference)

    assert result.passed is passed
    assert result.worst_error == (0.0 if passed else math.inf)


def test_compare_matching_empty_arrays_passes():
    result = compare([], [], rtol=0.0, atol=0.0)

    assert result.passed
    assert result.got_shape == result.reference_shape == (0,)
    assert result.worst_error == 0.0
    assert result.worst_index is None
    assert result.mismatch_count == 0


def test_compare_treats_signed_zeros_as_equal_by_default():
    assert compare(-0.0, 0.0).passed
    assert compare(0.0, -0.0, rtol=0.0, atol=0.0).passed


@pytest.mark.parametrize("zero", [0.0, -0.0])
def test_compare_sign_sensitive_zero_accepts_matching_signs(zero):
    assert compare(zero, zero, check_signed_zero=True).passed


@pytest.mark.parametrize("got,reference", [(-0.0, 0.0), (0.0, -0.0)])
def test_compare_sign_sensitive_zero_reports_opposite_signs(got, reference):
    result = compare(got, reference, check_signed_zero=True)

    assert not result.passed
    assert result.worst_error == math.inf
    assert result.mismatch_count == 1
    assert result.reason == (
        f"signed-zero mismatch at index (): got {got!r}, reference {reference!r}, "
        "error inf tolerance units"
    )


def test_run_case_propagates_signed_zero_policy():
    case = AccuracyCase(
        name="signed_zero",
        family="synthetic",
        inputs=(),
        expected=-0.0,
        reference_label="synthetic",
        live_adapter=lambda _np, _stats, _inputs: -0.0,
        domain="synthetic signed-zero contract",
        check_signed_zero=True,
    )
    module = SimpleNamespace(signed_zero=lambda: 0.0)

    result = run_case(case, module)

    assert not result.passed
    assert result.comparison is not None
    assert "signed-zero mismatch" in result.comparison.reason
    assert "signed-zero mismatch" in result.diagnostic


def test_registry_is_unique_complete_and_in_public_order():
    ppstats = importlib.import_module("ppstats")
    names = [case.name for case in ACCURACY_CASES]

    assert len(ACCURACY_CASES) == 28
    assert len(names) == len(set(names))
    assert names == ppstats.__all__
    assert next(case for case in ACCURACY_CASES if case.name == "norm_ppf").inputs == (
        0.4013,
        0.5,
        2.0,
    )


def test_registry_and_comparator_have_exact_tolerance_policy():
    signature = inspect.signature(compare)
    assert signature.parameters["rtol"].default == 1e-12
    assert signature.parameters["atol"].default == 1e-14

    policy = {case.name: (case.rtol, case.atol) for case in ACCURACY_CASES}
    assert policy.pop("norm_cdf") == (0.0, 1.2e-7)
    assert policy.pop("norm_ppf") == (0.0, 5e-7)
    assert set(policy.values()) == {(1e-12, 1e-14)}


# The probabilities where ppspecial 0.1.2's ndtri is observed to leave its
# published envelope, restated independently of the probe module.  Deriving
# these from `_NDTRI_DEBT_QS` would make every guard below pass for an
# arbitrarily wide allowlist.
OBSERVED_NDTRI_DEBT_QS = frozenset(
    {
        math.nextafter(0.0, math.inf),
        1.0e-300, 1.0e-100, 1.0e-20, 1.0e-17, 1.0e-16, 1.0e-15, 1.0e-12,
    }
)


def test_ndtri_debt_allowlist_is_pinned_to_the_observed_probabilities():
    """The tag must not be derivable from "interior" or "tail" alone.

    A derived allowlist would cover probabilities that match SciPy exactly
    today, so a future regression at one of them would be absorbed as recorded
    debt instead of failing regeneration.
    """

    assert set(_NDTRI_DEBT_QS) == OBSERVED_NDTRI_DEBT_QS
    assert _NDTRI_DEBT_QS < frozenset(q for q in PPF_QS if 0.0 < q < 1.0)


@pytest.mark.parametrize(
    "q",
    # Every probed interior probability outside the observed set, plus one
    # off-grid value.  Parametrized from `PPF_QS` minus the independent literals
    # rather than minus `_NDTRI_DEBT_QS`: a widened allowlist must fail these
    # cases, not silently deselect them.
    sorted(frozenset(q for q in PPF_QS if 0.0 < q < 1.0) - OBSERVED_NDTRI_DEBT_QS)
    + [0.25],
)
def test_ndtri_blocker_cannot_hide_an_interior_norm_ppf_regression(q):
    # loc and scale are drawn from LOCS/SCALES so this is an input triple the
    # generator really emits, not just a really-emitted probability.
    case = ProbeInput("norm_ppf", (q, 0.0, 2.0))
    scipy = ("value", float_token(0.0))
    regressed = ("value", float_token(1.0))

    with pytest.raises(
        RuntimeError,
        match="unclassified beyond-tolerance SciPy difference",
    ):
        _blocker(case, scipy, regressed, regressed)


def test_norm_ppf_edge_tolerance_scales_with_distribution_scale():
    case = DistributionEdgeCase(
        case_id="synthetic-small-scale",
        name="norm_ppf",
        inputs=(0.5, 0.0, 1.0e-300),
        reference_call="synthetic",
        scipy=ExpectedOutcome("value", value=0.0),
        interpreted=ExpectedOutcome("value", value=1.0e-14),
        native=ExpectedOutcome("value", value=1.0e-14),
    )

    assert not distribution_outcome_matches_scipy(case, case.interpreted)


@pytest.mark.parametrize("name,q", [("uniform_ppf", 0.0), ("expon_ppf", 0.0)])
def test_endpoint_blocker_cannot_hide_a_bounded_ppf_regression(name, q):
    case = ProbeInput(name, (q, 0.0, 1.0))
    scipy = ("value", float_token(0.0))
    regressed = ("value", float_token(1.0))

    with pytest.raises(
        RuntimeError,
        match="unclassified beyond-tolerance SciPy difference",
    ):
        _blocker(case, scipy, regressed, regressed)


def test_every_hardcoded_case_passes_interpreted_modules():
    descriptive = importlib.import_module("ppstats._descriptive")
    distributions = importlib.import_module("ppstats._distributions")
    correlation = importlib.import_module("ppstats._correlation")
    modules = {
        "descriptive": descriptive,
        "distributions": distributions,
        "correlation": correlation,
    }

    results = [run_case(case, modules) for case in ACCURACY_CASES]

    failures = [result.diagnostic for result in results if not result.passed]
    assert failures == []


def test_default_reference_path_does_not_import_scipy(monkeypatch):
    case = ACCURACY_CASES[0]
    attempted = []
    real_import = builtins.__import__

    def guarded_import(name, *args, **kwargs):
        if name == "scipy" or name.startswith("scipy."):
            attempted.append(name)
            raise AssertionError("default hardcoded path imported scipy")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded_import)

    assert reference_for(case) == case.expected
    assert attempted == []


def test_accuracy_module_initialization_does_not_import_scipy(monkeypatch):
    module_path = Path(__file__).with_name("_accuracy.py")
    module_name = "_accuracy_scipy_free_probe"
    spec = importlib.util.spec_from_file_location(module_name, module_path)
    module = importlib.util.module_from_spec(spec)
    attempted = []
    real_import = builtins.__import__

    def guarded_import(name, *args, **kwargs):
        if name == "scipy" or name.startswith("scipy."):
            attempted.append(name)
            raise AssertionError("accuracy module initialization imported scipy")
        return real_import(name, *args, **kwargs)

    monkeypatch.setitem(sys.modules, module_name, module)
    monkeypatch.setattr(builtins, "__import__", guarded_import)
    assert spec.loader is not None
    spec.loader.exec_module(module)

    assert len(module.ACCURACY_CASES) == 28
    assert attempted == []


def test_explicit_scipy_reference_uses_lazy_import_adapter():
    case = next(case for case in ACCURACY_CASES if case.name == "norm_ppf")
    calls = []
    fake_numpy = SimpleNamespace(asarray=lambda value, dtype=None: value)
    fake_norm = SimpleNamespace(ppf=lambda q, loc, scale: (q, loc, scale))
    fake_stats = SimpleNamespace(norm=fake_norm)

    def importer(name):
        calls.append(name)
        return {"numpy": fake_numpy, "scipy.stats": fake_stats}[name]

    result = reference_for(case, source="scipy", importer=importer)

    assert result == case.inputs
    assert calls == ["numpy", "scipy.stats"]


def test_explicit_scipy_reference_has_actionable_missing_dependency_error():
    case = ACCURACY_CASES[0]

    def missing(_name):
        raise ModuleNotFoundError("not installed")

    with pytest.raises(ReferenceUnavailable, match="install.*numpy.*scipy|install.*scipy.*numpy"):
        reference_for(case, source="scipy", importer=missing)


def test_explicit_scipy_behavior_is_correct_when_available():
    pytest.importorskip("scipy")
    case = next(case for case in ACCURACY_CASES if case.name == "logistic_cdf")

    result = compare(
        reference_for(case, source="scipy"),
        case.expected,
        rtol=case.rtol,
        atol=case.atol,
    )

    assert result.passed, result.reason


def test_run_case_accepts_one_native_style_module():
    case = ACCURACY_CASES[0]
    native = SimpleNamespace(**{case.name: lambda *args: case.expected})

    result = run_case(case, native)

    assert result.passed
    assert result.error is None


def test_distribution_edge_registry_has_required_domain_coverage():
    assert _FINITE_EXTREMES == (-1.0e10, 1.0e10)
    assert tuple(float_token(value) for value in SCALES) == (
        "-inf", "-0x1.0000000000000p+1", "-0.0", "+0.0",
        "0x1.56e1fc2f8f359p-997", "0x1.0000000000000p+1", "+inf", "nan",
    )
    assert tuple(float_token(value) for value in LOCS) == (
        "-inf", "-0.0", "+0.0", "0x1.0000000000000p-1", "+inf", "nan",
    )
    assert tuple(float_token(value) for value in PPF_QS) == (
        "-inf", "-0x0.0000000000001p-1022", "-0.0", "+0.0",
        "0x0.0000000000001p-1022", "0x1.56e1fc2f8f359p-997",
        "0x1.bff2ee48e0530p-333", "0x1.79ca10c924223p-67",
        "0x1.70ef54646d497p-57", "0x1.cd2b297d889bcp-54",
        "0x1.203af9ee75616p-50", "0x1.19799812dea11p-40",
        "0x1.b7cdfd9d7bdbbp-34", "0x1.4f8b588e368f1p-17",
        "0x1.0000000000000p-1", "0x1.fffeb074a771dp-1",
        "0x1.ffffffff24190p-1", "0x1.fffffffffdcd1p-1",
        "0x1.ffffffffffff7p-1", "0x1.fffffffffffffp-1",
        "0x1.0000000000000p+0",
        "0x1.0000000000001p+0", "+inf", "nan",
    )
    for loc in LOCS:
        for scale in SCALES:
            tokens = {float_token(value) for value in x_values(loc, scale)}
            upper = loc + scale
            assert {
                "-inf", "+inf", "nan", "-0.0", "+0.0", float_token(loc),
                float_token(math.nextafter(loc, -math.inf)),
                float_token(math.nextafter(loc, math.inf)),
                float_token(math.nextafter(upper, -math.inf)), float_token(upper),
                float_token(math.nextafter(upper, math.inf)),
            } <= tokens

    generated = exhaustive_inputs()
    expected_keys = {case.key for case in generated}
    actual_keys = {
        (case.name, tuple(float_token(value) for value in case.inputs))
        for case in DISTRIBUTION_EDGE_CASES
    }

    # The artifact must be the entire role-derived probe, not a hand-picked
    # representative matrix. Equality also catches a narrowed generator until
    # the probe has deliberately regenerated the checked-in artifact.
    assert actual_keys == expected_keys
    assert len(DISTRIBUTION_EDGE_CASES) == len(generated) == len(actual_keys)

    for expected in (case.key for case in generated):
        assert expected in actual_keys

    for case in DISTRIBUTION_EDGE_CASES:
        for outcome in (case.scipy, case.interpreted, case.native):
            assert not (
                outcome.kind == "value" and outcome.value in {math.inf, -math.inf}
            ), case.case_id


def test_distribution_edge_diagnostics_distinguish_exception_from_value():
    case = next(
        case for case in DISTRIBUTION_EDGE_CASES
        if case.interpreted.kind == "raises" and case.native.kind != "raises"
    )
    module = SimpleNamespace(**{case.name: lambda *_args: 0.0})
    diagnostic = run_distribution_edge_case(case, module, mode="interpreted")
    assert diagnostic is not None
    assert case.case_id in diagnostic
    assert "expected raises ZeroDivisionError" in diagnostic
    assert case.inputs.__repr__() in diagnostic


def test_distribution_edge_hardcoded_path_does_not_import_scipy(monkeypatch):
    case = DISTRIBUTION_EDGE_CASES[0]
    attempted = []
    real_import = builtins.__import__

    def guarded_import(name, *args, **kwargs):
        if name == "scipy" or name.startswith("scipy."):
            attempted.append(name)
            raise AssertionError("hardcoded edge path imported scipy")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded_import)
    module = SimpleNamespace(**{case.name: lambda *_args: -0.19947114020071635})
    run_distribution_edge_case(case, module, mode="interpreted")
    assert attempted == []


def test_live_scipy_edge_adapter_matches_hardcoded_rows_when_available():
    pytest.importorskip("scipy")
    for case in DISTRIBUTION_EDGE_CASES:
        live = scipy_distribution_edge_outcome(case)
        assert expected_outcomes_match(live, case.scipy), f"{case.case_id}: {case.reference_call}"


def test_run_case_returns_execution_diagnostics_instead_of_raising():
    case = ACCURACY_CASES[0]

    def fail(*_args):
        raise RuntimeError("kernel exploded")

    result = run_case(case, SimpleNamespace(**{case.name: fail}))

    assert not result.passed
    assert result.error == "RuntimeError: kernel exploded"
    assert result.got is None
    assert result.reference == case.expected
    assert "kernel exploded" in result.diagnostic


def test_run_case_surfaces_comparison_diagnostics():
    case = ACCURACY_CASES[0]
    module = SimpleNamespace(**{case.name: lambda *_args: case.expected + 1.0})

    result = run_case(case, module)

    assert not result.passed
    assert result.error is None
    assert result.comparison is not None
    assert "tolerance exceeded" in result.comparison.reason
    assert result.comparison.reason in result.diagnostic


@pytest.fixture
def accuracy_report(monkeypatch):
    module_path = Path(__file__).parents[1] / "scripts" / "accuracy_report.py"
    module_name = "accuracy_report_under_test"
    spec = importlib.util.spec_from_file_location(module_name, module_path)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setattr(sys, "path", sys.path.copy())
    monkeypatch.setitem(sys.modules, module_name, module)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _fake_native_tree(tmp_path, *, extension_time, source_time):
    root = tmp_path / "repo"
    package = root / "ppstats"
    package.mkdir(parents=True)
    source = package / "kernel.py"
    extension = root / "ppstats_native.so"
    source.write_text("# source\n")
    extension.write_text("native placeholder\n")
    os.utime(source, ns=(source_time, source_time))
    os.utime(extension, ns=(extension_time, extension_time))
    return root, extension


def test_native_report_accepts_local_source_current_extension(
    accuracy_report, monkeypatch, tmp_path, capsys
):
    root, extension = _fake_native_tree(
        tmp_path, extension_time=2_000_000_000, source_time=1_000_000_000
    )
    case = ACCURACY_CASES[0]
    native = SimpleNamespace(
        __file__=str(extension),
        **{case.name: lambda *_args: case.expected},
    )
    monkeypatch.setattr(accuracy_report, "ROOT", root)
    monkeypatch.setattr(accuracy_report, "ACCURACY_CASES", (case,))
    monkeypatch.setattr(accuracy_report.importlib, "import_module", lambda _name: native)

    assert accuracy_report.main(["--mode", "native"]) == 0
    assert f"{case.name}\tnative" in capsys.readouterr().out


def _assert_native_setup_error(accuracy_report, capsys):
    assert accuracy_report.main(["--mode", "native"]) == 2
    error = capsys.readouterr().err
    assert "local/source-current" in error
    assert "fresh `pixi run -e dev build-ext`" in error


def test_native_report_rejects_external_extension_with_exit_two(
    accuracy_report, monkeypatch, tmp_path, capsys
):
    root, _extension = _fake_native_tree(
        tmp_path, extension_time=2_000_000_000, source_time=1_000_000_000
    )
    outside = tmp_path / "external" / "ppstats_native.so"
    outside.parent.mkdir()
    outside.write_text("external native placeholder\n")
    native = SimpleNamespace(__file__=str(outside))
    monkeypatch.setattr(accuracy_report, "ROOT", root)
    monkeypatch.setattr(accuracy_report.importlib, "import_module", lambda _name: native)

    _assert_native_setup_error(accuracy_report, capsys)


def test_native_report_rejects_stale_extension_with_exit_two(
    accuracy_report, monkeypatch, tmp_path, capsys
):
    root, extension = _fake_native_tree(
        tmp_path, extension_time=1_000_000_000, source_time=2_000_000_000
    )
    native = SimpleNamespace(__file__=str(extension))
    monkeypatch.setattr(accuracy_report, "ROOT", root)
    monkeypatch.setattr(accuracy_report.importlib, "import_module", lambda _name: native)

    _assert_native_setup_error(accuracy_report, capsys)


def test_native_report_rejects_unusable_extension_with_exit_two(
    accuracy_report, monkeypatch, tmp_path, capsys
):
    root, extension = _fake_native_tree(
        tmp_path, extension_time=2_000_000_000, source_time=1_000_000_000
    )
    extension.unlink()
    native = SimpleNamespace(__file__=str(extension))
    monkeypatch.setattr(accuracy_report, "ROOT", root)
    monkeypatch.setattr(accuracy_report.importlib, "import_module", lambda _name: native)

    _assert_native_setup_error(accuracy_report, capsys)


def test_native_report_rejects_missing_extension_with_exit_two(
    accuracy_report, monkeypatch, capsys
):
    def missing(_name):
        raise ModuleNotFoundError("ppstats_native is not installed")

    monkeypatch.setattr(accuracy_report.importlib, "import_module", missing)

    _assert_native_setup_error(accuracy_report, capsys)


def _report_result(*, passed, error=None, reason=None):
    comparison = None if error is not None or passed else SimpleNamespace(reason=reason)
    return SimpleNamespace(
        error=error,
        passed=passed,
        worst_error=0.0 if passed else float("inf"),
        comparison=comparison,
    )


def test_accuracy_report_rejects_missing_scipy_with_exit_two(
    accuracy_report, monkeypatch, capsys
):
    monkeypatch.setattr(accuracy_report, "_modes", lambda _mode: [("interpreted", object())])

    def missing_scipy(name):
        if name == "scipy.stats":
            raise ModuleNotFoundError("scipy is not installed")
        return object()

    monkeypatch.setattr(accuracy_report.importlib, "import_module", missing_scipy)

    assert accuracy_report.main(["--reference", "scipy"]) == 2
    error = capsys.readouterr().err
    assert "numpy/scipy are unavailable" in error
    assert "--reference hardcoded" in error


def test_accuracy_report_returns_one_and_continues_after_numerical_failure(
    accuracy_report, monkeypatch, capsys
):
    cases = ACCURACY_CASES[:2]
    calls = []

    def fake_run(case, _modules, *, source):
        calls.append((case.name, source))
        if case is cases[0]:
            return _report_result(passed=False, reason="tolerance exceeded")
        return _report_result(passed=True)

    monkeypatch.setattr(accuracy_report, "ACCURACY_CASES", cases)
    monkeypatch.setattr(accuracy_report, "_modes", lambda _mode: [("interpreted", object())])
    monkeypatch.setattr(accuracy_report, "run_case", fake_run)

    assert accuracy_report.main(["--reference", "hardcoded", "--mode", "interpreted"]) == 1
    assert calls == [(cases[0].name, "hardcoded"), (cases[1].name, "hardcoded")]
    output = capsys.readouterr().out
    assert "FAIL (tolerance exceeded)" in output
    assert f"{cases[1].name}\tinterpreted" in output
    assert "\tPASS" in output


def test_accuracy_report_returns_one_for_shape_failure(
    accuracy_report, monkeypatch, capsys
):
    case = ACCURACY_CASES[0]
    monkeypatch.setattr(accuracy_report, "ACCURACY_CASES", (case,))
    monkeypatch.setattr(accuracy_report, "_modes", lambda _mode: [("interpreted", object())])
    monkeypatch.setattr(
        accuracy_report,
        "run_case",
        lambda _case, _modules, *, source: _report_result(
            passed=False,
            reason="shape mismatch: got (2,), reference (1, 2)",
        ),
    )

    assert accuracy_report.main([]) == 1
    assert "FAIL (shape mismatch" in capsys.readouterr().out


def test_accuracy_report_returns_zero_on_success(accuracy_report, capsys):
    assert accuracy_report.main(["--reference", "hardcoded", "--mode", "interpreted"]) == 0

    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == len(ACCURACY_CASES) + 1
    assert all(line.endswith("\tPASS") for line in lines[1:])


def test_accuracy_report_both_mode_emits_two_rows_per_case(
    accuracy_report, monkeypatch, capsys
):
    cases = ACCURACY_CASES[:2]
    monkeypatch.setattr(accuracy_report, "ACCURACY_CASES", cases)
    monkeypatch.setattr(
        accuracy_report,
        "_modes",
        lambda _mode: [("interpreted", object()), ("native", object())],
    )
    monkeypatch.setattr(
        accuracy_report,
        "run_case",
        lambda _case, _modules, *, source: _report_result(passed=True),
    )

    assert accuracy_report.main(["--mode", "both"]) == 0

    rows = capsys.readouterr().out.splitlines()[1:]
    assert len(rows) == len(cases) * 2
    for case in cases:
        case_rows = [row for row in rows if row.startswith(f"{case.name}\t")]
        assert [row.split("\t")[1] for row in case_rows] == ["interpreted", "native"]


@pytest.mark.parametrize(
    "error",
    [
        "RuntimeError: kernel exploded",
        "reference RuntimeError: scipy adapter exploded",
    ],
)
def test_accuracy_report_emits_actionable_error_rows_and_continues(
    accuracy_report, monkeypatch, capsys, error
):
    cases = ACCURACY_CASES[:2]
    calls = []

    def fake_run(case, _modules, *, source):
        calls.append(case.name)
        if case is cases[0]:
            return _report_result(passed=False, error=error)
        return _report_result(passed=True)

    monkeypatch.setattr(accuracy_report, "ACCURACY_CASES", cases)
    monkeypatch.setattr(accuracy_report, "_modes", lambda _mode: [("interpreted", object())])
    monkeypatch.setattr(accuracy_report, "run_case", fake_run)

    assert accuracy_report.main([]) == 1
    assert calls == [case.name for case in cases]
    output = capsys.readouterr().out
    assert f"ERROR ({error})" in output
    assert f"{cases[1].name}\tinterpreted" in output
    assert "\tPASS" in output
