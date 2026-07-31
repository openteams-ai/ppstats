# ppstats issue — `pearsonr_statistic` domain boundaries not covered by postpython#36

Discovered during code review of the Target 5 statistic-only Pearson
correlation slice (two independent fresh-context reviews — Codex `gpt-5.6-sol`
and Opus — each found this by direct experimentation, not inspection). Unlike
the empty-vector divergence in
[`ppstats-empty-vector-divergence.md`](ppstats-empty-vector-divergence.md),
neither gap below is an interpreted/compiled mode divergence, and neither is
explained by postpython#36. Both are domain differences from
`scipy.stats.pearsonr` that this direct two-pass/moment kernel does not
attempt to close, and are recorded here so a future `norm_ppf`-#11-style
catch-all misclassification doesn't happen (CLAUDE.md priority 2).

## 1. `n == 1` (singleton): scipy raises, this kernel returns NaN — in both modes

`scipy.stats.pearsonr` validates `len(x) >= 2` and raises
`` ValueError: `x` and `y` must have length at least 2. `` for a singleton.
This kernel has no such validation; a singleton's single deviation from its
own mean is `0.0`, so `pearsonr_statistic([a], [b])` always lands in the
`ssx == 0.0 or ssy == 0.0` zero-variance branch and returns NaN —
**identically in interpreted and compiled/native mode**. This is not the
postpython#36 pattern (that issue is specifically about a *cross-mode*
divergence from the missing compile-safe NaN constant); there is no cross-mode
divergence here to explain. It is simply this kernel's domain choice — return
NaN for a degenerate/out-of-domain input rather than raise, consistent with
how every other kernel in this repo behaves for its own invalid domains (e.g.
`gmean`'s negative-element case, `sem`'s `ddof == n` case) — diverging from
scipy's choice to raise `ValueError` for insufficient length specifically.

`n == 0` (the actual empty vector) is a different, correctly-classified case:
see `ppstats-empty-vector-divergence.md` — that one *is* the postpython#36
cross-mode divergence (interpreted `ZeroDivisionError` vs. compiled/native
NaN), because scipy's own empty/singleton validation happens to also raise
`ValueError` there, but the reason ppstats can't match it is the same
`len(a) == 0` NaN-constant gap as the descriptive kernels.

No compiler blocker applies to `n == 1`; it is not gated on anything and is
simply out of this slice's matched domain, pinned in
`tests/test_correlation.py::test_singleton_is_nan`.

## 2. Extreme finite magnitudes: squared-deviation overflow/underflow to NaN

`pearsonr_statistic` computes `ssx = sum((x[i] - mean(x))**2)` directly (two-pass
moments, per `docs/target-5-plan.md`'s documented "not scipy's scale-normalized
norm algorithm" limitation). Because this squares raw deviations without first
normalizing by scale, finite nonconstant inputs outside roughly
`1e-162 <= |x[i] - mean(x)| <= 1e150` diverge categorically from scipy, not
just inaccurately:

| input (finite, nonconstant) | this kernel | scipy 1.18.0 |
|---|---|---|
| `([1e-200, 2e-200], [2e-200, 1e-200])` | `NaN` (`ssx` underflows to `0.0`, hits the zero-variance branch) | `-1.0` |
| `([1e200, 2e200], [1e200, 2e200])` | `NaN` (`d*d` overflows to `inf`, `ssx` becomes non-finite) | `1.0` |

The underflow boundary (~1e-162) is much tighter than `docs/target-5-plan.md`'s
original "~1e200" framing suggested, and unlike the disclosed accuracy
shortfall (ordinary large-but-safe magnitudes losing digits to two-pass
cancellation — confirmed separately to still agree with scipy to ~9 significant
digits), this is a hard NaN-vs-value divergence, not a tolerance breach. scipy's
own `n == 2` shortcut never computes a sum of squares at all
(`sign(x1-x0)*sign(y1-y0)`), so scipy is unaffected by this boundary even
though this kernel is (its `n == 2` branch still computes `ssx`/`ssy` first,
to run the zero-variance check before the shortcut — see `_correlation.py`).

Closing this gap requires scaling inputs by something like `max(|x[i] - mean(x)|)`
before squaring — scipy's actual algorithm — which is exactly the
"scale-normalized-norm algorithm" work `docs/target-5-plan.md` explicitly
deferred as out of scope for the statistic-only slice. Not gated on any
upstream compiler issue; a future slice that wants full-domain parity would
need to implement that normalization.

The registered accuracy-registry domain for `pearsonr_statistic` in
`tests/_accuracy.py` is narrowed to name this boundary explicitly rather than
claiming unqualified "finite paired nonconstant vectors" (CLAUDE.md priority 2:
a new scipy mismatch must not hide behind an over-broad domain claim).
