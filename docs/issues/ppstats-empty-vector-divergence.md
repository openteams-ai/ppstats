# ppstats issue — empty-vector reductions diverge between interpreted and compiled modes

Discovered during Target 2.2 (reduction edge cases) while pinning the domain
behavior of the nine descriptive kernels. This is an interpreted/compiled
divergence in valid POST source; the underlying enabler is upstream
[postpython#36](https://github.com/openteams-ai/postpython/issues/36) (fix in
[PR #43](https://github.com/openteams-ai/postpython/pull/43)).

## Summary

For an **empty input vector** `[]`, the scalar descriptive reductions and
correlation statistic disagree across execution modes:

| kernel(s)                                                   | interpreted            | compiled / native | scipy / numpy |
| ----------------------------------------------------------- | ---------------------- | ----------------- | ------------- |
| `mean`, `variance`, `gmean`, `hmean`, `skew`, `kurtosis`, `moment(a, 2)`, `sem(a, 1)` | **raises `ZeroDivisionError`** | `NaN`             | `NaN`         |
| `pearsonr_statistic([], [])`                                 | **raises `ZeroDivisionError`** | `NaN`             | `ValueError`  |
| `zscore(a, 0)`                                              | *(was `ZeroDivisionError`)* → **empty array** | empty array       | empty array   |
| `moment(a, 0)`                                              | `1.0`                  | `1.0`             | `1.0`         |
| `moment(a, 1)`                                              | `0.0`                  | `0.0`             | `0.0`         |

The empty vector is the **only** cross-mode divergence found in the T2.2 edge
matrix. Every other edge class — single element, `±0.0`, `±inf`, NaN in any
position, and constant vectors — already agrees across interpreted and
compiled/native modes and matches scipy/numpy.

`moment(a, 0)` and `moment(a, 1)` return early (definitional shortcuts) before
any division, so they never divide by `len(a)` and never diverge.

## Root cause

The scalar reductions and correlation statistic divide by `len(a)` (directly,
via `_mean`, or via `_sumsq`). For an empty vector `len(a) == 0`:

- In **interpreted** mode the POST source runs as ordinary Python, where scalar
  `0.0 / 0` and `x / 0` raise `ZeroDivisionError`.
- In **compiled/native** mode the same source lowers to C, where IEEE-754
  division yields `NaN`/`inf` silently — matching scipy/numpy, which operate on
  IEEE floats.

The natural fix is an explicit early guard that writes a NaN result for the
empty case, e.g.

```python
if len(a) == 0:
    out[0] = NAN
    return
```

but there is **no compile-safe NaN constant in POST source** today:
`postpyc.math.NAN` runs interpreted yet fails to lower (it is emitted as the
bare C identifier `nan`, colliding with libm's `double nan(const char *)`).
That is [postpython#36](https://github.com/openteams-ai/postpython/issues/36),
and it is why the scalar kernels cannot yet carry an empty-vector guard without
breaking the released-compiler build. (The arithmetic NaN trick used elsewhere,
`(a[i]-a[i])/(a[i]-a[i])`, needs an element to read and so is unavailable for an
empty vector.)

## `zscore` is fixed now, independently

`zscore` produces an `(n)` output, not a scalar. For the empty input the output
is simply empty, so the fix needs **no NaN sentinel** at all — just an early
return before `_mean` divides:

```python
if len(a) == 0:
    return
```

This is safe on the released compiler and lands now. Interpreted `zscore([], 0)`
now returns an empty array, matching compiled/native and scipy.

## Resolution (two steps)

1. **Now (this slice, T2.2):** fix `zscore`'s empty case with the early return
   above; pin the scalar-reduction divergence with tests — interpreted
   `pytest.raises(ZeroDivisionError)`, compiled/native `assert np.isnan(...)` —
   plus the full edge matrix for the other (already-agreeing) edge classes.
2. **Later (gated on #36 / PR #43):** once a `postpyc` release adopts the #36
   fix, add `if len(a) == 0: out[0] = NAN; return` guards to the scalar
   reductions and flip the interpreted pins from `pytest.raises` to `math.isnan`
   assertions, restoring full cross-mode parity with scipy.

Until then the divergence is documented and deliberately pinned; it does not
weaken any published tolerance and does not touch the released-compiler build.

## References

- Divergence discovery and pins: `tests/test_descriptive.py`
  (`TestReductionEdgeCases`) and `tests/test_native_ext.py`.
- Upstream NaN-lowering blocker:
  [postpython#36](https://github.com/openteams-ai/postpython/issues/36) — see
  also `docs/issues/postpython-nan-lowering.md`.
- Upstream fix: [postpython PR #43](https://github.com/openteams-ai/postpython/pull/43)
  (not yet released).
