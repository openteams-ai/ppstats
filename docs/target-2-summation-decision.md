# T2.4 — summation strategy decision

Companion to
[`target-2-summation-capabilities.md`](target-2-summation-capabilities.md),
which holds the empirical capability and accuracy evidence this decision rests
on. Read that first.

## Decision

Mixed, per helper. The `_mean` / `_sumsq` seam is unchanged, and sharing a seam
does not require sharing an algorithm — their numerical domains genuinely
differ.

| Helper | Strategy | Reason |
|---|---|---|
| `_mean` | Guarded Neumaier | Sums arbitrary signed input, so cancellation is live. On the adversarial case Neumaier is exact where pairwise loses `6.0`. |
| `_sumsq` | Recursive blocked pairwise | Its `d*d` terms are nonnegative, so cancellation robustness is not a differentiator and Neumaier's per-element serial correction is not worth its cost. |

Fallback: if self-recursion fails either required compiler lane, `_sumsq` also
takes guarded Neumaier. Workspace-based strategies are permanently excluded —
see the capability findings.

## Tiebreak rule

1. Published compatibility tolerances and edge behavior are **hard gates**.
2. For reductions whose terms may have mixed signs, prefer the smaller
   exact-arithmetic cancellation error.
3. Throughput breaks ties only once cancellation robustness is materially
   equivalent.
4. For reductions whose terms are necessarily nonnegative, cancellation
   robustness is not a differentiator — prefer throughput once accuracy passes.

The well-conditioned random-vector results do **not** discriminate: pairwise and
Neumaier are both far inside the published contract. The cancellation
construction does discriminate, so for `_mean` it is a **selection gate**, not
merely a diagnostic. This is a deliberate accuracy-over-throughput choice.

## Candidate set

**Retained:** naive (baseline only), recursive blocked pairwise (cutoffs 8, 32,
64, 128, 256), guarded elementwise Neumaier, and guarded blocked-Neumaier as an
optional Pareto data point.

**Removed as infeasible:** bottom-up pairwise, streaming binary-carry pairwise,
explicit interval-stack pairwise, and any fixed-size workspace or
NumPy-allocated buffer formulation. POST has no local array workspaces and
cannot ingest NumPy.

## Mandatory non-finite rule for compensated sums

1. Scan **all** elements — do not return early on the first infinity, because a
   later opposite infinity must still turn the primary sum into NaN.
2. Maintain the ordinary primary sum `s` and the correction `c`.
3. At finalization, if `s` is not finite, return `s` directly.
4. Return `s + c` only when `s` is finite.

`isfinite` is compile-safe and sufficient; no `NAN`/`INF` constant is needed, so
postpython #36 is not touched. Recursive pairwise needs no compensation guard
but must pass the same edge matrix.

## Strict edge matrix

Every candidate must match `numpy.sum` under **strict signed-zero** comparison
on: empty, singleton, `+0/+0`, `-0/-0`, `+inf`, `-inf`, `inf/-inf`, NaN first,
NaN last, constant finite, `inf/inf`.

The production kernel suite must then confirm the existing T2.2 pins unchanged:
`mean([inf, 1])` → `+inf`; `mean([-inf, 1])` → `-inf`; mixed infinities → NaN;
NaN propagates; signed zero unchanged; empty interpreted scalar reductions still
raise `ZeroDivisionError`; empty native still returns NaN; empty `zscore` still
empty.

## Exact references

Hardcoded, derived by exact rational/dyadic arithmetic — not by float summation
at test time, and not by a runtime SciPy call. Labelled `exact` to distinguish
them from `compatibility` cases carrying hardcoded NumPy/SciPy 1.18 values.

| Case | Construction | Exact reference |
|---|---|---|
| Well-conditioned mean growth | one `1.0`, then `n-1` copies of `2^-53`; `n=10^6` | `1.0000000001110223e-06` = `0x1.0c6f7a0bded8dp-20` |
| `_sumsq` growth | `[1, -1]` then symmetric `±2^-26` pairs; `n=10^6`; population variance | `2.000000000222044e-06` = `0x1.0c6f7a0bded8cp-19` |
| `_mean` cancellation gate | `[1e16] + [1.0]*10000 + [-1e16]`, len 10002, exact sum `10000` | mean `10000/10002` = `0.9998000399920016` = `0x1.ffe5ca749c3b3p-1` |

New long-vector cases target ~`5e-14` relative — tightening, never weakening,
the published `1e-12` ceiling.

## Performance methodology — two separate metrics

Never substitute one for the other.

**Metric 1 — regression vs current naive.** `selected_time / naive_time`, native.
Guards: `_mean` guarded Neumaier reopens the decision above `3.0x` at `n=10^5`
or `10^6` (a catastrophe guard, acknowledging the measured `2.85x` interpreted
cost); `_sumsq` pairwise retunes its cutoff above `1.15x`.

**Metric 2 — absolute gap vs NumPy.** `numpy_time / ppstats_native_time`, where
`1.0` is parity. This is the actual T2.4 goal. A candidate can pass Metric 1
while leaving Metric 2 untouched.

### T2.4b cutoff record

After removing the unprincipled leaf-order reversal, the native n=10^6
pairwise measurements were 1.264x naive for cutoff 64, 1.239x for cutoff 128,
and 1.254x for cutoff 256. Cutoff **128** is therefore selected. All measured
cutoffs breach the 1.15x regression guard: this is a recorded performance
failure, not a passing result. The T2.4b accuracy work remains valid, but the
throughput objective is unresolved and requires the generated-C follow-up
described below.

If the absolute gap does not improve, T2.4b may still land the accuracy work,
but the roadmap must say the mean-throughput objective is **unresolved** and a
follow-up must be opened with the generated C and a benchmark reproducer. Do not
report the performance portion as complete because the regression guard passed.

Placement: in-repo study covers candidate-vs-naive timing, exact accuracy, and
lane feasibility, with no SciPy dependency. `../ppstats-bench` covers native vs
`numpy.mean`, gains a required-native mode that exits nonzero instead of
skipping, and keeps its `rtol=1e-9` as exploratory only — acceptance accuracy
uses the in-repo `1e-12`-or-tighter contracts.

## Dependent kernels

`_mean` feeds `mean`, `variance`, `moment` (orders other than 0/1), `skew`,
`kurtosis`, `sem`, `zscore`. `_sumsq` feeds `variance`, `moment(a, 2)`, the
second moments in `skew`/`kurtosis`, `sem`, and `zscore`; positive higher
moments use the matching blocked-pairwise power helper. Neither feeds `gmean`
/ `hmean`, whose naive transformed sums stay outside T2.4 — they still get
regression coverage because the module changed.

T2.4b routes `moment(a, 2)` through `_sumsq` so its equality with `variance(a)`
is bit-exact even on the ill-conditioned long-vector contract. This fixes the
post-helper divergence that a separate naive moment accumulator introduced.

## Split

- **T2.4a** — decision evidence, pruned candidate study, exact accuracy tables,
  compiled performance comparison, local-workspace upstream issue, final cutoff.
- **T2.4b** — mixed helper implementation, long-vector and dependent-kernel
  verification, all four build surfaces (test, native, prefix, extension).
- **T2.4c** — long-mean throughput, only if T2.4b fails to improve the absolute
  NumPy ratio. Must not weaken T2.4b's accuracy.

## Provenance owed

**Lane 1 — satisfied.** The pixi `dev` environment resolves PyPI
`postpyc 0.3.0` (per `pixi.lock`, and a `dist-info` carrying no
`direct_url.json`) against ppspecial 0.1.2
(`435ecfe05761c8e192e977b562ea8fdc5f90c1fc`). All T2.4a/T2.4b results were
recorded in this lane.

**Lane 2 — owed.** Live upstream postpython `main` is currently
`13bcf303dac44a6f93c60d0d77acc900cf1f6335`. That is the same SHA T2.3 recorded,
so the "do not reuse the T2.3 SHA as current" caution resolves benignly here — it
*is* current — but it must be rechecked rather than assumed at T2.6. The local
`postpython` submodule sits at `661e5f2`, not `main`, so lane 2 requires a
freshly built reconciled worktree and cannot be claimed from this checkout.

Acceptance in each lane also requires fresh `build_native.py`,
`build_prefix.py` (library + installed header + manifest), and `build_ext.py`
(27 ufuncs). T2.6 owns the both-lane gate; Target 2 must not flip to `Done`
before it closes.
