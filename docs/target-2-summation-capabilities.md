# T2.4 — compiler capability findings for the summation decision

Empirical results from
[`scripts/probes/summation_capabilities.py`](../scripts/probes/summation_capabilities.py),
which is self-checking: each probe records its expected outcome and the script
exits nonzero if a compiler change gains or loses a capability.

These findings constrain which summation strategies are implementable at all,
and were gathered before any strategy was selected. They settle several items
the T2.4 plan had listed as unverified assumptions.

**Provenance.** The self-checking probes pass in both required lanes on the
final source: PyPI postpyc 0.3.0 and reconciled upstream `main` at
`13bcf303dac44a6f93c60d0d77acc900cf1f6335`, both against ppspecial 0.1.2
(`435ecfe`). Local-array expectations are also filed as
[postpython#51](https://github.com/openteams-ai/postpython/issues/51).

## Available

| Capability | Probe | Consequence |
|---|---|---|
| Self-recursion | `recursion` | Recursive pairwise summation is implementable. A typed helper `_rsum(a, lo, hi)` with a leaf cutoff compiles and returns correct results. |
| Dynamic two-bound `range(lo, hi)` | `recursion` | Blocked leaf loops are implementable. Existing kernels only proved the simpler `range(n)` form. |
| `while` loops | `while_loop` | Iterative accumulation variants are implementable. No current kernel uses `while`. |
| `isfinite` / `isnan` / `isinf` | `isfinite` | Non-finite guards can be written without touching the `NAN`/`INF` constants blocked by postpython #36. All three are exported from `postpyc.math` and lower correctly. |

## Not available

Local array workspaces are **impossible**, not merely unlowered. Two
independent blockers, so there is no route around them:

```
np.zeros(64)
  PP900 attribute calls (`np.zeros(...)`) are not lowered by this compiler yet;
        import the function by name
  PP900 subscripted name `buf` is not a lowered local array

from numpy import zeros          # following the PP900 hint
  numpy/__init__.py:90:0: PP008 relative imports are not allowed;
        use absolute imports
```

The first error's hint suggests importing by name, but POST cannot ingest
`numpy` at all — it rejects numpy's own internal relative imports. Annotating
`buf: Array[Float64]` does not help.

**Consequence:** every strategy needing `O(n)` or `O(log n)` stored partials is
out of scope for this slice — bottom-up pairwise, streaming binary-carry
pairwise, and the explicit interval stack. Recursive pairwise survives because
it stores partials in scalar call frames, not an array.

## Correctness hazard: unguarded compensated summation breaks infinities

The textbook Neumaier body is **wrong on non-finite input**:

```python
sum([1.0, inf])   # -> NaN, expected inf
```

The correction term computes `(x - t) + s` = `(inf - inf) + 1.0` = NaN. The
same happens for `-inf`. This would have broken the T2.2 ±inf pins, which
currently agree across interpreted, compiled, and native modes and match
numpy.

Fix: skip the compensation when the running sum is non-finite.

```python
if not isfinite(s):
    return s
return s + c
```

With the guard, all eleven edge cases — empty, single, `+0/+0`, `-0/-0`,
`+inf`, `-inf`, `inf/-inf`, NaN first, NaN last, constant, `inf/inf` — match
`numpy.sum` under strict signed-zero comparison, with no accuracy loss.

**Any compensated candidate must carry this guard and be tested against these
eleven cases.**

## Measured accuracy

Relative error against exact `fractions.Fraction` sums of
`standard_normal(n) * 1e6`, seed 0:

| n | naive | recursive pairwise | Neumaier (guarded) |
|---|---|---|---|
| 1e3 | 1.551e-16 | 0.000e+00 | 0.000e+00 |
| 1e4 | 3.296e-15 | 1.735e-16 | 0.000e+00 |
| 1e5 | 3.042e-15 | 2.765e-16 | 0.000e+00 |
| 1e6 | 7.117e-14 | 1.186e-16 | 0.000e+00 |

Naive summation's `O(n·ε)` growth is confirmed. Both alternatives hold roughly
constant relative error.

Adversarial cancellation, `[1e16] + [1.0]*10000 + [-1e16]`, exact sum `10000`:

| strategy | result | absolute error |
|---|---|---|
| naive | `0.0` | 1e4 |
| recursive pairwise | `9994.0` | 6.0 |
| Neumaier (guarded) | `10000.0` | **0.0** |

Well-conditioned accuracy does not discriminate between pairwise and Neumaier —
both are far inside any published tolerance. The axes that *do* discriminate are
cancellation robustness (Neumaier wins decisively) and throughput.

## Indicative timings

Interpreted mode, n=1e6, best of 3 — **indicative only**, this is not the
compiled path and must not be used to select a strategy:

| | time |
|---|---|
| naive | 0.172 s |
| recursive pairwise | 0.172 s |
| Neumaier (guarded) | 0.490 s (2.85x naive) |
| `numpy.mean` | 0.00052 s |

The gap versus `numpy.mean` is ~330x for naive, which is the performance
problem T2.4 names. Note that a candidate can be within a few percent of naive
while leaving that gap entirely untouched — regression-versus-naive and
absolute-gap-versus-numpy are separate numbers and must be reported separately.
