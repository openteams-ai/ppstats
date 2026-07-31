# Target 5 plan: `pearsonr_statistic`

Scope for this slice: the bare Pearson correlation coefficient only,
`pearsonr_statistic(x, y)` as a `(n),(n)->()` gufunc. Explicitly out of
scope: the `(statistic, pvalue)` result object (needs struct support — a
separately tracked blocked capability, see ROADMAP.md "Blocked on named
compiler capabilities"), weighted variants, `nan_policy`. Do not touch
`_descriptive.py`, `_distributions.py`, or Target 2.4 summation work.

This plan was drafted by Codex `gpt-5.6-sol` (high reasoning effort),
adversarially verified against the actual repo source and a live scipy
1.18.0 install (not taken on faith), and corrected once as a result (see
"Verification and corrections" below).

**Frozen as a historical planning record** (matching `docs/target-2-plan.md`'s
convention) — it reflects what was known at planning time. Two edge-case
claims below are superseded by findings from the post-implementation code
review: the "Edge behavior" table's `n == 2 exact ±1.0` row and the "Domain
behavior" bullet in `ppstats/_correlation.py`'s module docstring both turned
out to hold only within a bounded magnitude range, and `n == 1` turned out
not to be a postpython#36 divergence at all. See
[`docs/issues/ppstats-correlation-domain-boundary.md`](issues/ppstats-correlation-domain-boundary.md)
and `ROADMAP.md`'s Target 5 section for the corrected, current statements.

## Algorithm

**`_correlation.py` must be self-contained.** postpyc's compiler rejects
cross-module calls to underscore-private names (PP503, verified
empirically by compiling a throwaway module that imports `_mean`/`_sumsq`
from `_descriptive.py` — it fails to build). `_distributions.py` is not a
counter-example: it imports `ppspecial.ndtr`/`ndtri`, which are *public*
names in that package. So `_correlation.py` carries **local** copies of
`_neumaier_sum`, `_mean`, `_sumsq_pairwise`, `_sumsq` whose bodies and
`_SUMSQ_PAIRWISE_CUTOFF = 128` cutoff exactly mirror `_descriptive.py`'s
(not reimplemented independently — copied), plus a new local
`_cross_product_sum` for the signed cross-product terms (guarded Neumaier,
same `isfinite(primary_sum)` guard, since `_sumsq`'s nonnegative-term
assumption doesn't apply to signed terms). A dedicated test pins the two
copies against drift (see the `tests/test_correlation.py` entry below) —
ROADMAP.md:176-179 already records a past incident where a *partial*
duplication of this same mean/sumsq pair diverged by 1.11e-11, worse than
the published 1e-12 contract, so an explicit bit-exact pin is required,
not optional.

Branch order matters and must be exactly this (verified against live
scipy 1.18.0 over 3000 random trials plus edge cases, 0 mismatches):

```python
n = len(x)
mx = _mean(x); my = _mean(y)
ssx = _sumsq(x, mx); ssy = _sumsq(y, my)

# 1. Constants first: ssx == 0 or ssy == 0 -> NaN via 0/0 (arithmetic,
#    not postpyc.math.NAN, per the postpython#36 workaround convention).
if ssx == 0.0 or ssy == 0.0:
    out[0] = (ssx - ssx) / (ssx - ssx)
    return

# 2. Non-finite moments next, so NaN/inf inputs can't fall through to the
#    n==2 shortcut and produce a spurious +-1.
if not (isfinite(mx) and isfinite(my) and isfinite(ssx) and isfinite(ssy)):
    out[0] = (ssx - ssx) / (ssx - ssx)
    return

# 3. n==2 exact sign shortcut (scipy's own explicit special case -- the
#    general formula does NOT reduce to exact +-1.0 here: ULP residue
#    from two sqrt calls hits ~3.2% of random n=2 pairs).
if n == 2:
    sx = 1.0 if x[1] - x[0] >= 0.0 else -1.0
    sy = 1.0 if y[1] - y[0] >= 0.0 else -1.0
    out[0] = sx * sy
    return

# 4. General formula, clamped into [-1, 1] when finite.
sp = _cross_product_sum(x, y, mx, my)
nf = 1.0 * n
r = (sp / nf) / (sqrt(ssx / nf) * sqrt(ssy / nf))
if isfinite(r):
    if r > 1.0:
        r = 1.0
    elif r < -1.0:
        r = -1.0
out[0] = r
```

Population/sample normalization cancels in step 4 — this is the ordinary
Pearson coefficient. No weighted paths, p-values, result structs, warning
infrastructure, or `nan_policy`.

Documented limitation: this is a direct two-pass/moment-based
implementation, not scipy's scale-normalized-norm algorithm. Ordinary
finite vectors target the general `1e-12` relative-error contract;
extreme-magnitude inputs (~1e200) are not claimed to hit it.

## Edge behavior (verified against a live scipy 1.18.0 install)

| Input | scipy 1.18.0 (verified) | This kernel |
|---|---|---|
| constant `x` and/or `y` | NaN, `ConstantInputWarning` (not an exception) | NaN (0/0), checked before the `n==2` shortcut |
| `n == 2`, both finite nonconstant | exact `±1.0` via `sign(x1-x0)*sign(y1-y0)` | exact `±1.0`, same explicit sign shortcut |
| `n < 2` (incl. `n == 0`) | raises `` ValueError: `x` and `y` must have length at least 2. `` | `n == 1` → NaN (ssx/ssy == 0 hits the constant branch); `n == 0` → interpreted `ZeroDivisionError` / compiled+native NaN (postpython#36 divergence, narrower than the descriptive kernels' since scipy doesn't define this domain at all) |
| mismatched lengths | raises `` ValueError: `x` and `y` must be broadcastable. `` | interpreted: `ValueError: ufunc core dimension 'n' has inconsistent sizes` (verified at `postpython/postpyc/ufunc.py:191`); compiled/native: NumPy's own gufunc-dispatch `ValueError` (message not pinned) |
| NaN anywhere | NaN | NaN |
| `±inf` anywhere | NaN, `RuntimeWarning` | NaN; no warning infrastructure |

## File plan

New files:
- `ppstats/_correlation.py` — module docstring; **self-contained** local
  copies of `_neumaier_sum`/`_mean`/`_sumsq_pairwise`/`_sumsq` (mirroring
  `_descriptive.py` exactly — do NOT import them, PP503 forbids it); a
  new local guarded-Neumaier `_cross_product_sum`; `pearsonr_statistic`
  with the four-branch order in the Algorithm section above. Exports
  only `pearsonr_statistic`.
- `tests/test_correlation.py` — mirrors `test_descriptive.py`: hardcoded
  scipy-1.18.0-cited references, formula/identity cases (perfect ±1,
  orthogonal→0, translation/scale/sign invariance), an edge-case class
  (constant x, constant y, both constant, singleton→NaN, empty→pending
  postpython#36 `ZeroDivisionError`, NaN in first/middle/last of either
  arg, ±inf in either arg, mismatched lengths→`ValueError`, `n=2` exact
  ±1), a broadcasting class (`(2,n)` vs `(n,)`, outer-dim expansion), and
  a **drift-pin test** (using `test_descriptive.py`'s `A1`/`A2`/`A3`
  vectors) asserting `_correlation._mean`/`_sumsq` agree bit-exactly
  (`float(x).hex()` equality) with `_descriptive.mean`/`.variance` — this
  deliberately reaches into private helpers because their duplication is
  forced by the PP503 compiler boundary, and silent drift between the
  two copies would defeat the shared numerical policy.

Modified files — **append, do not insert between families** (see
"Verification and corrections"):
- `ppstats/__init__.py` — docstring update; import `pearsonr_statistic`;
  **append** `"pearsonr_statistic"` to the end of `__all__` (after all
  distribution exports). Native-swap loop handles it automatically
  (name-driven, confirmed).
- `tests/_accuracy.py` — lazy live-scipy adapter for
  `scipy.stats.pearsonr(x, y, axis=-1).statistic`; **append** one
  `AccuracyCase` (family `"correlation"`) as the final registry entry so
  registry order continues to equal `ppstats.__all__`.
- `tests/test_accuracy_harness.py` — bump both hardcoded `27`s (lines 180,
  322) to `28`; add `"correlation": importlib.import_module("ppstats._correlation")`
  to the family-keyed `modules` dict at line ~278 (confirmed keyed by
  family string, not module name).
- `scripts/accuracy_report.py` — add the same `"correlation"` key to
  `_interpreted_modules()` (same string-keyed pattern, confirmed at
  lines 26-31).
- `scripts/build_native.py` — add `"_correlation"` to `EXPECTED_NATIVE`.
- `scripts/package_acceptance.py` — **append** `pearsonr_statistic` to
  `PUBLIC_EXPORTS`; add `ppstats/_correlation.py` to `PACKAGE_FILES`; bump
  the smoke count `27`→`28`. Replace the `for name in expected[9:]:` loop
  (which would otherwise call the newly-appended 2-array-arg
  `pearsonr_statistic` with the wrong `(value, loc, scale)` arity) with a
  name-suffix-derived subset rather than a fixed slice, so it doesn't
  silently rot if a 29th export is ever appended:
  ```python
  distribution_names = tuple(
      name for name in expected if name.endswith(("_pdf", "_cdf", "_ppf"))
  )
  assert len(distribution_names) == 18
  for name in distribution_names:
      first_argument = 0.5 if name.endswith("_ppf") else 0.0
      assert getattr(ppstats, name)(first_argument, 0.0, 1.0) is not None, name
  ```
  Add one standalone smoke assertion calling `pearsonr_statistic` on a
  small hardcoded pair.
- `tests/test_package_acceptance.py` — add
  `"ppstats/_correlation.py": b""` to the `PACKAGE_FILES` fixture.
- `tests/test_native_ext.py`, `test_native_abi.py`, `test_native_default.py`
  — compiled-mode coverage mirroring existing per-kernel patterns: batch/
  broadcast, constant→NaN, mismatched-length rejection, `n=2` exact,
  native empty→NaN, ABI export, native-default swap test. Both
  `test_native_abi.py`'s manifest lookup and `build_ext.py`'s
  `sorted(dir(module))` listing are name-driven, not position-driven —
  confirmed at the source, append-at-end has no effect on either.
- `docs/issues/ppstats-empty-vector-divergence.md` — extend with the
  correlation empty case.
- `README.md` — add family table row; note statistic-only/no-pvalue
  scope.
- `ROADMAP.md` — status text (below); extend the struct-blocker list with
  the `pearsonr` result object.

- `CONTEXT.md` — qualify, don't rewrite, the two present-tense `27`
  claims as historical checkpoint facts (they describe verification runs
  at specific past dates, not the current state): "At the [date]
  benchmark checkpoint, all 27 kernels then public matched scipy…" and
  "At the [date] T2.3 verification checkpoint, `build_ext.py` registered
  the then-current 27 ufuncs…". Current post-Target-5 totals (28) are
  documented in ROADMAP.md instead.
- `ROADMAP.md` — beyond the Target 5 status update below, reword T2.1's
  registry description to avoid presenting 27 as the current total:
  "The canonical public-export baseline registry, initially 27 entries
  at T2.1 completion and extended to 28 by the Target 5 statistic
  slice, is implemented." `docs/target-2-verification.md` and
  `docs/target-2-plan.md` are frozen historical verification records and
  don't need touching.

Not touched: `_descriptive.py`, `_distributions.py`, `build_ext.py`,
`build_prefix.py`, `mutation_check.py` (T2.4-specific harness scoped to
one file; CLAUDE.md does not require extending it), `CLAUDE.md`,
`pyproject.toml`.

## ROADMAP Target 5 status update

Keep Target 5 `Active` (not `Done`) — the `pvalue`/result-object API is
explicitly deferred, so a full-`Done` claim would overstate delivery.
Add a sub-slice note: `pearsonr_statistic` implemented and verified;
result object/p-value/weighted variants/`nan_policy` remain deferred,
gated on struct support alongside `describe`/`rv_continuous`.

## Acceptance criteria

- `pearsonr_statistic` is the sole new public API surface.
- Callable from `_correlation`, the package root, the native extension,
  and the plain C ABI.
- Canonical registry and package smoke surface report 28 public kernels.
- `_correlation.py` is separately native-build-verified and included in
  wheel/sdist payload validation.
- Ordinary finite-domain results meet the existing `1e-12` general
  accuracy contract.
- Constants, non-finites, broadcasting, mismatched lengths, singleton,
  and empty behavior are explicitly pinned (both modes).
- ROADMAP Target 5 stays `Active`; only the statistic sub-slice is
  marked done.
- No p-value/result-object, weighted, distribution, or Target-2.4 code
  appears in the diff.
- Full CLAUDE.md verification list passes; both compiler lanes
  (PyPI `postpyc 0.3.0`, upstream `postpython main` with recorded SHA)
  pass on the final source.

## Verification and corrections

Everything above was checked against the actual repo files (not taken
from the planner's summary) and, where behavioral, against a live scipy
1.18.0 install in `../ppstats-bench`'s pixi environment. One real bug was
found and fixed during this process: the planner's first draft proposed
inserting `pearsonr_statistic` **between** the descriptive and
distribution exports (as the 10th of 28). That silently breaks
`scripts/package_acceptance.py`'s `for name in expected[9:]:` loop, which
assumes indices 9-26 are exactly the 18 distribution kernels callable as
`(value, loc, scale)` — a 2-array-arg function inserted there would be
called with the wrong arity. The fix is to append the new export at the
end (index 27), and — per a second round of review below — derive the
distribution-kernel subset by name suffix rather than a fixed slice.
Both `test_native_abi.py`'s manifest lookup and `build_ext.py`'s
`dir(module)` listing were confirmed name-driven, so export position has
no effect on either.

**Second round: independent Opus review (fresh context, no visibility
into this thread) found two further blockers by actually compiling and
running code, not just reading:**

1. **Cross-module reuse doesn't compile.** The design of reusing
   `_descriptive._mean`/`_sumsq` violates postpyc's PP503 rule
   (private names can't be called across POST modules) — verified by
   writing a throwaway module and running the build, which failed with
   exactly that error; a self-contained version built fine. Fixed above
   by making `_correlation.py` self-contained with local copies, pinned
   against drift by a dedicated bit-exactness test.
2. **`n==2` exact `±1.0` doesn't fall out of the general formula.**
   Verified by running 20,000 random nonconstant n=2 pairs through the
   stated formula: ~3.2% landed off exact `±1.0` by ULP residue. scipy's
   exactness comes from an explicit `sign*sign` special case, which must
   run *after* the constant-input check (confirmed live:
   `pearsonr([1,1],[5,5])` is NaN, not the `0.0` a naively-ordered sign
   shortcut would produce). Fixed above with the four-branch ordering.

Both fixes were independently re-verified here (3000 random-trial
Monte Carlo run against live scipy 1.18.0, 0 mismatches, plus the
specific edge cases) before being folded into this document. The
reviewer also flagged the `expected[9:-1]` slice as fragile against a
future 29th export — folded in as the name-suffix-derived subset in the
`package_acceptance.py` file-plan entry — and stale-documentation drift
in `CONTEXT.md`/`ROADMAP.md`'s hardcoded `27` claims, folded in above.

Also independently confirmed at the toolchain level (not assumed):
`(n),(n)->()` is an established, already-working gufunc signature (used
in `postpython/postpyc/ufunc.py`, `ppspatial/ppspatial/_distance.py`, and
multiple postpython test files) — this slice is not new compiler ground.
