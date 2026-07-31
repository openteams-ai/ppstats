"""Unit checks for deterministic parts of the T2.4 performance report."""

from itertools import permutations

import numpy as np
import pytest

from scripts.summation_performance_report import (
    NativeUnavailable,
    _measure_interleaved,
    _validate_timed_outputs,
)


def test_measurement_cycle_uses_all_six_orders_and_all_positions():
    calls: list[str] = []

    def timed(name):
        def call():
            calls.append(name)
            return 1.0

        return call

    functions = {
        "selected": timed("selected"),
        "naive": timed("naive"),
        "numpy": timed("numpy"),
    }
    samples, loops = _measure_interleaved(
        functions,
        warmups=1,
        samples=6,
        target_ns=1,
    )

    measured_calls = calls[-18:]
    measured_orders = [
        tuple(measured_calls[offset:offset + 3])
        for offset in range(0, len(measured_calls), 3)
    ]
    assert measured_orders == list(permutations(functions))
    assert all(len(values) == 6 for values in samples.values())
    assert loops == {"selected": 1, "naive": 1, "numpy": 1}
    for name in functions:
        for position in range(3):
            assert sum(order[position] == name for order in measured_orders) == 2


def test_output_validation_rejects_wrong_value_before_timing():
    with pytest.raises(NativeUnavailable, match="output validation failed"):
        _validate_timed_outputs({"broken": lambda: 0.0}, reference=1.0)


def test_output_validation_rejects_non_scalar_before_timing():
    with pytest.raises(NativeUnavailable, match="expected a scalar"):
        _validate_timed_outputs({"broken": lambda: [1.0]}, reference=1.0)


def test_output_validation_rejects_zero_d_array_before_timing():
    with pytest.raises(NativeUnavailable, match="expected a scalar"):
        _validate_timed_outputs(
            {"broken": lambda: np.asarray(1.0)}, reference=1.0
        )
