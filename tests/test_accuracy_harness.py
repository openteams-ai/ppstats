"""Focused contract tests for the shared accuracy harness."""

import builtins
import importlib
import importlib.util
import inspect
import math
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

from _accuracy import (
    ACCURACY_CASES,
    AccuracyCase,
    ReferenceUnavailable,
    compare,
    reference_for,
    run_case,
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

    assert len(ACCURACY_CASES) == 27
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


def test_every_hardcoded_case_passes_interpreted_modules():
    descriptive = importlib.import_module("ppstats._descriptive")
    distributions = importlib.import_module("ppstats._distributions")
    modules = {"descriptive": descriptive, "distributions": distributions}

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

    assert len(module.ACCURACY_CASES) == 27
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
