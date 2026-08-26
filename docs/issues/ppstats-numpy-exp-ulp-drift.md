# Live SciPy drifts 1 ULP from two pinned PDF rows (numpy `exp`)

Status: open, pinned debt. Not a ppstats defect; the pinned values are correct.

## Symptom

`tests/test_accuracy_harness.py::test_live_scipy_edge_adapter_matches_hardcoded_rows_when_available`
finds 2 mismatching rows out of 7,272 in the distribution edge registry:

| case | pinned | live |
|---|---:|---:|
| `expon_pdf:x=0x1.0000000000001p-1:loc=0x1.0000000000000p-1:scale=0x1.0000000000000p+1` | `0.5` | `0.49999999999999994` |
| `laplace_pdf:x=0x1.0000000000001p-1:loc=0x1.0000000000000p-1:scale=0x1.0000000000000p+1` | `0.25` | `0.24999999999999997` |

Both are the same input point — `x = 0.5 + 1 ULP`, `loc = 0.5`, `scale = 2.0` —
and both are exactly 1 ULP low.

## Cause

Not SciPy drift: the observed SciPy is 1.18.0, the same version the registry
cites. The difference is in numpy's `exp`.

For this input `(x - loc)/scale` is **exactly** `2**-54`. The true value of
`exp(-2**-54)` is `1 - 2**-54 + 2**-109 - …`, which sits a hair *above* the
midpoint between the two nearest doubles, `1 - 2**-53` and `1.0`. Correct
rounding therefore gives `1.0`:

```
(x-loc)/scale = 0x1.0000000000000p-54
math.exp(-d)  = 0x1.0000000000000p+0   (1.0)                 # glibc 2.44, correctly rounded
np.exp(-d)    = 0x1.fffffffffffffp-1   (0.9999999999999999)  # numpy 2.5.1, 1 ULP low
```

`scipy.stats` computes both PDFs through `np.exp`, so the 1 ULP error passes
straight through: `expon.pdf` divides by `scale` (→ `0.5`), `laplace.pdf`
divides by `2*scale` (→ `0.25`). One root cause, one input point, two kernels.

ppstats' own kernels are not involved — this is purely the *reference* leg.

## Decision

The registry keeps `0.5` and `0.25`. They are the correctly-rounded values;
repinning to numpy's output would bake a numpy-version-dependent rounding
error into a published contract and make the reference less accurate.

The live-SciPy cross-check tolerates exactly these two case ids, by explicit
allowlist referencing this file. Any *other* mismatching row fails, and the
allowlist itself fails if a listed row starts matching again — so this
resolves automatically when numpy's `exp` is fixed.

## Observation environment

`platform=Linux-7.1.8-arch1-3-x86_64; glibc=2.44; python=3.14; scipy=1.18.0;
numpy=2.5.1`

Reproduce with `pixi run -e scipy test-scipy`. Note `pyproject.toml` declares
`numpy = "*"`; the exact version comes from `pixi.lock`, so a `pixi update`
can move it.

## Reopening / closing conditions

- Close when numpy returns the correctly-rounded `1.0` for `exp(-2**-54)` and
  both rows match live SciPy again; the allowlist assertion will say so.
- If more rows join, investigate before extending the allowlist — a growing
  list is evidence of something broader than one near-tie.
