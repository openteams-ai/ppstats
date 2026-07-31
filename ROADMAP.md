# ppstats / postpyc Roadmap

This roadmap is the coordination document for building `ppstats` as a
POST Python implementation of `scipy.stats`, following the
[PostSciPy roadmap](https://github.com/openteams-ai/postpython/blob/main/postscipy-roadmap.md)
and the [ppspecial](https://github.com/openteams-ai/ppspecial) exemplar
layout.

Primary compiler pressure this package generates: reduction gufuncs
(`(n)->()`), and — starting with Target 3 — cross-**package** POST
dependencies (ppstats → ppspecial).

## Working Rules

- Keep `ppstats` source free of compiler-specific escape hatches; every
  kernel runs interpreted and compiles with the reference compiler.
- scipy is the reference, never a runtime dependency. Tests hardcode
  deterministic reference values with a comment citing the producing
  scipy call.
- Compiler gaps go upstream as postpython issues with minimal
  reproducers; reference them from this file.
- Compiler-dependent acceptance requires two lanes: the released minimum
  `postpyc` from PyPI (currently 0.3.0) and current upstream postpython `main`.
  Record the exact upstream SHA. A detached submodule checkout is acceptable
  only when `HEAD`, local `main`, `origin/main`, and live GitHub `main` all
  resolve to that SHA. Fresh recorded builds in both lanes are authoritative;
  neither lane replaces the other.
- Each target lands as a reviewable PR with tests in both execution
  modes and a status update here.

## Status Legend

- `Done` / `Active` / `Ready` / `Blocked` / `Later` (as in ppspecial).

## Target 0: Baseline Package Health

Status: `Active`

Acceptance criteria:

- `pixi run -e dev test` passes (interpreted + compiled-extension tests).
- `pixi run -e dev build-native` reports `_descriptive`, `_distributions`,
  `_correlation`, and the full package building natively with
  header/manifest sidecars.
- `pixi run -e dev build-ext` registers every public function as a
  `numpy.ufunc`.

## Target 1: Descriptive Reductions

Status: `Done` (verified against postpyc 0.3.0 from PyPI)

Functions: `mean`, `variance`, `gmean`, `hmean`, `moment(a, order)`,
`skew`, `kurtosis`, `sem(a, ddof)` — all `(n)->()` or `(n),()->()` —
and `zscore(a, ddof)` as `(n),()->(n)`.

Conventions (decided in CONTEXT.md):

- Numeric scipy parameters are positional gufunc inputs (ppspecial's
  `polygamma(n, x)` precedent). Boolean scipy modes are fixed to their
  scipy defaults: `skew` biased, `kurtosis` Fisher + biased.
- `mean`/`variance` mirror numpy (scipy has no top-level equivalents)
  and are exposed as documented conveniences.
- `gmean`/`hmean` are unweighted (scipy's `weights=` dropped for now).

Accuracy:

- Definitional formulas, two-pass central moments, naive summation:
  worst-case error grows O(n·ε) with vector length, versus numpy's
  pairwise summation. On the test vectors (n ≤ 6) everything matches
  scipy 1.18.0 references to ≤ 1e-12 relative; compiled and interpreted
  modes agree to ≤ 1e-13 relative on batch grids.
- Domain behavior documented in `_descriptive.py`: gmean/hmean yield
  0.0 for a zero element and NaN for a negative element; skew/kurtosis/
  zscore of a constant vector yield NaN — all matching scipy.

Deferred variants: unbiased `skew`/`kurtosis` (`bias=False`), Pearson
kurtosis, weighted g/h-means, `nan_policy`.

## Target 2: Accuracy and Compatibility Harness

Status: `Active`

Follow ppspecial Target 3 (still `Ready`): publish accuracy contracts, optional
scipy cross-checks, compiled/interpreted consistency, long-vector summation
work, and edge-case coverage. The harness, domain matrices, packaging
acceptance, and bounded source-level summation experiment are implemented.
Target 2 remains `Active` because named upstream compatibility/accuracy debt
and the unresolved long-mean throughput goal are not complete. Full scope and
the dependency graph are in
[`docs/target-2-plan.md`](docs/target-2-plan.md); exact final-source command
results and provenance are in
[`docs/target-2-verification.md`](docs/target-2-verification.md).

Required compiler lanes are postpyc 0.3.0 from PyPI and current upstream
postpython `main`, with ppspecial 0.1.2 (`435ecfe`) as the current dependency
baseline. Verification records fresh builds and exact SHAs in both lanes. Native
path/mtime checks establish only that an extension is local and not older than
local ppstats source; they do not establish compiler or dependency provenance.

Accuracy policy: published tolerances cannot be weakened. General and
direct-formula cases target 1e-12 relative error with case-specific absolute
tolerances; normal CDF and central PPF cases use their documented absolute
envelopes. Sampled valid-tail `norm_ppf` violations are explicit
ppspecial#11 debt, not permission to widen that envelope. Generic comparisons
treat ±0 numerically equal unless a case requests sign-sensitive zero.
Requested missing modes fail without fallback, and numerical report failures
return nonzero.

Packaging acceptance uses the PyPA `build` frontend, inspects wheel/sdist
contents, and smoke-tests both artifacts in fresh environments. Hatchling
remains the source-only PEP 517 backend; no native Hatch, install-time, or
import-time compilation hooks are allowed.

Sub-slices (T2.1 first; T2.2/T2.3/T2.4 then parallelize; T2.6 closes):

- **T2.1 — Harness foundation** · `Done`. The canonical public-export baseline
  registry, initially 27 entries at T2.1 completion and extended to 28 by the
  Target 5 statistic slice, is implemented. The comparator and
  interpreted/native report are implemented.
  Default references are hardcoded and scipy-free; live scipy is lazy opt-in.
- **T2.2 — Reduction edge cases** · implementation complete; parity `Blocked`
  on #36. The empirical edge matrix covers
  the nine descriptive kernels (single-element, ±0, ±inf, NaN in any position,
  constant): all agree across interpreted and compiled/native modes and match
  scipy/numpy. The **only** cross-mode divergence is the empty input vector —
  interpreted scalar reductions raise `ZeroDivisionError` while compiled/native
  and scipy return NaN. `zscore`'s empty case is fixed now (early return, no NaN
  needed); the scalar-empty NaN parity is gated on postpython #36 (fix in
  [PR #43](https://github.com/openteams-ai/postpython/pull/43)) and is
  documented and pinned in
  [`docs/issues/ppstats-empty-vector-divergence.md`](docs/issues/ppstats-empty-vector-divergence.md).
  No signed-zero divergence was found (numpy `mean([-0.0,-0.0])` is `+0.0`).
- **T2.3 — Distribution edge cases / invalid params** · matrix complete; parity
  `Blocked` on #36 and tail accuracy tracked in ppspecial#11. The matrix covers
  all 18 kernels:
  invalid scale, signed zero, PPF bounds, NaN arguments, and infinite `x`.
  NaN PPF arguments now propagate before sentinel branches in both modes.
  Finite-invalid scale and out-of-range `q` remain pinned debt; zero-scale
  PDF/CDF paths explicitly diverge (interpreted `ZeroDivisionError`, native
  IEEE result). Unbounded valid endpoints remain exact `±1e308` sentinels.
  See [`docs/issues/ppstats-distribution-invalid-domain.md`](docs/issues/ppstats-distribution-invalid-domain.md).
  Both required lanes verified against ppspecial 0.1.2 (`435ecfe`): lane 1 with
  postpyc 0.3.0 from PyPI, lane 2 with upstream postpython `main` at
  `13bcf303dac44a6f93c60d0d77acc900cf1f6335` (local `main`, `origin/main`, and
  live GitHub `main` all reconcile to that SHA; a source archive at it was
  built fresh). The committed exhaustive probe spans 12,168 pins (12 × 438
  PDF/CDF plus 6 × 1,152 PPF), including all location/scale infinities, finite
  ±1e10 x extremes, both uniform boundaries, `inf x` with invalid scale,
  signed-zero equality, and explicit normal-PPF tail probabilities.
  Both lanes pass the full matrix, compile `build-native` and `build-ext` (27
  ufuncs), and pass the baseline accuracy reports. Live SciPy 1.18.0 validates
  all 12,168 hardcoded reference outcomes (0 artifact mismatches).
  Beyond-tolerance differences are 4,636 interpreted and 4,194 native, all
  explicitly classified as #36 or ppspecial#11 debt; 858 outcomes differ
  between execution modes.
- **T2.4 — Long-vector summation decision** · `Active` (split into a/b/c).
  Decision recorded in
  [`docs/target-2-summation-decision.md`](docs/target-2-summation-decision.md),
  resting on the capability and accuracy evidence in
  [`docs/target-2-summation-capabilities.md`](docs/target-2-summation-capabilities.md):
  **guarded Neumaier for `_mean`, recursive blocked pairwise for `_sumsq`**. The
  helpers share a slice but not an algorithm — `_mean` sums signed input and is
  exposed to cancellation, while `_sumsq`'s squared-deviation terms are
  nonnegative and gain nothing from per-element compensation. Measured against
  exact `Fraction` sums, naive summation's `O(n·ε)` growth is confirmed
  (1.55e-16 at n=1e3 → 7.12e-14 at n=1e6); both alternatives hold constant. On
  the adversarial case `[1e16] + [1.0]*10000 + [-1e16]` Neumaier is exact where
  pairwise loses 6.0, which is why it is a *selection gate* for `_mean` rather
  than a diagnostic. Compensated summation must skip its correction when the
  running sum is non-finite — unguarded Neumaier returns NaN for
  `sum([1.0, inf])` and would have broken the T2.2 infinity pins; `isfinite`
  lowers correctly, so #36's `NAN`/`INF` constants are not needed. Self-recursion,
  dynamic two-bound `range`, and `while` all lower; **local array workspaces do
  not and cannot** (numpy is not ingestible by POST), which rules out bottom-up,
  streaming-carry, and interval-stack pairwise — filed as
  [`docs/issues/postpython-local-array-workspaces.md`](docs/issues/postpython-local-array-workspaces.md).
  `moment(a, 2)` routes through `_sumsq` and the positive higher moments in
  `moment`/`skew`/`kurtosis` through a matching blocked-pairwise power helper:
  compensating `_sumsq` alone made `variance(a)` and `moment(a, 2)` diverge by
  `1.11e-11`, worse than the published `1e-12` contract, so their equality is now
  pinned bit-exactly. `gmean`/`hmean` and negative-order moments stay naive as a
  recorded scope boundary.

  **T2.4a/T2.4b accuracy work is landed; the throughput objective remains
  unresolved.** Regression-vs-naive and absolute-gap-vs-numpy are tracked
  as two separate numbers, and the second is the actual goal. Native n=10^6
  pairwise measures **1.264x / 1.239x / 1.254x** naive for cutoffs 64 / 128 / 256
  — cutoff 128 is selected as cheapest, but **every cutoff breaches the plan's
  1.15x regression guard**, and the absolute gap versus `numpy.mean` is not
  improved. This is recorded as a performance failure, not a passing result;
  guarded Neumaier `_mean` also costs ~4.4x naive interpreted.

  The bounded **T2.4c source experiment is complete**, but T2.4c's throughput
  objective is not. A committed probe compiles serial-unroll, two-lane, and
  four-lane guarded-Neumaier candidates, applies 36 correctness gates, and
  measures all six timing orders with raw dispersion. Results vary enough
  between runs and compiler lanes that no source candidate is a reproducible
  material winner. The recorded final runs place selected/native naive at
  1.338x–1.388x, but repeated runs on a loaded machine span roughly 1.18x–1.60x,
  so only the 3.0x hard guard — not a tight band — is supported evidence.
  NumPy/selected stays roughly 0.22x–0.40x. Production stays serial guarded
  Neumaier. The optimized-C
  investigation is an unfiled draft and must not be reported as upstream.

  Provenance: both required lanes pass on the final source. Lane 1 is PyPI
  `postpyc 0.3.0` with no `direct_url.json`; lane 2 resolves `postpyc` and
  `postyp` from upstream `main` source at
  `13bcf303dac44a6f93c60d0d77acc900cf1f6335`. Both use ppspecial 0.1.2
  (`435ecfe`) and pass routine/long tests, native/prefix/extension builds,
  capability probes, accuracy/summation/performance reports, and both mutation
  surfaces. The workspace sibling's `HEAD` remains unrelated `661e5f2`.
- **T2.5 — `norm_ppf`/`ndtri` accuracy** · `Blocked`, coordinated with
  ppspecial and optional in T2. ppstats re-verifies after an upstream `ndtri`
  improvement; do not weaken the current absolute envelope meanwhile.
- **T2.6 — Docs consolidation / completion gate** · `Active`. Documentation,
  issue reconciliation, adversarial package acceptance, and the final both-lane
  evidence are present. Target 2 does not flip to `Done`: #36/PR #43 and
  ppspecial#11 remain upstream blockers, the NumPy-throughput goal is unresolved,
  and the scalar-reduction investigation remains an unfiled draft.

## Target 3: Distributions via ppspecial (cross-package POST)

Status: `Done` (verified against postpyc 0.3.0 + ppspecial 0.1.2)

The first cross-**package** POST dependency in the
ecosystem; exercises postpython
[#14](https://github.com/openteams-ai/postpython/issues/14) (dependency
resolution) and [#13](https://github.com/openteams-ai/postpython/issues/13)
(cross-module inlining).

Implemented as 18 scalar ufuncs in `_distributions`: `norm` pdf/cdf/ppf
via ppspecial's `ndtr`/`ndtri`, `logistic` via `expit`/`logit`, plus
`expon`, `uniform`, `laplace`, and `cauchy`. Every kernel takes explicit
`loc` and `scale` positional inputs. ppspecial 0.1.2 is pinned as a Git
dependency and all build targets pass its installed source root as a POST
`search_path` until #14 lands.

Accuracy: normal CDF inherits ppspecial's erfc error bound (<1.2e-7
absolute), and central normal PPF test cases use an absolute ~2.5e-7 × scale
envelope. Relative error is unbounded at `norm_ppf`'s zero crossing, while
ppspecial 0.1.2 separately violates the central envelope in the valid tails
([ppspecial#11](https://github.com/openteams-ai/ppspecial/issues/11)).
Target 2 pins both facts without widening the central tolerance.
Direct-formula PDFs and all other CDF/PPFs match within 1e-12 relative.
Compiled and interpreted modes agree within 1e-13 relative across the baseline
valid-domain grid. That is not a domain-wide claim: the exhaustive edge registry
records 858 outcome differences between the two modes, each pinned and
classified.

Compatibility boundary: `scale > 0` and `q in [0, 1]` are current
preconditions. Unbounded PPF endpoints use ±1e308 sentinels until
postpython#36 permits IEEE infinities. Invalid-parameter/NaN behavior is
part of Target 2.

## Target 4: Rank and Order Statistics

Status: `Later`

`iqr`, `median_abs_deviation`, `percentileofscore`, trimmed statistics
(`tmean`, `tvar`, …). Needs sorting/selection inside kernels — expect
to generate compiler pressure on local array workspaces (spec §7).

## Target 5: Correlation

Status: `Active`

The statistic-only `pearsonr_statistic(x, y)` `(n),(n)->()` sub-slice is
implemented, verified against the released `postpyc 0.3.0` lane (full
suite, both native builds, the extension build, hardcoded accuracy report
in both modes, package acceptance, and both mutation-check surfaces all
pass), and cross-checked against a live scipy 1.18.0 install to ~9
significant digits on 3,000+ randomized trials. The upstream
`postpython main` lane has not yet been recorded for this slice.
Two domain boundaries — not scipy compatibility bugs, but real divergences
outside this kernel's matched domain — are pinned and documented in
[`docs/issues/ppstats-correlation-domain-boundary.md`](docs/issues/ppstats-correlation-domain-boundary.md):
a singleton input (`n == 1`) returns NaN in both modes where scipy raises
`ValueError`, and finite inputs whose per-element deviation from the mean
falls outside roughly `[1e-162, 1e150]` overflow/underflow to NaN where
scipy still returns an exact value. Closing the second requires the
scale-normalized-norm algorithm scipy itself uses, which is out of scope
for this statistic-only slice. The `pearsonr` result object (`statistic`,
`pvalue`), weighted variants, and `nan_policy` remain deferred; result
objects and p-values are gated on struct support alongside `describe` and
`rv_continuous`.

## Blocked on named compiler capabilities

File the postpython issue with a minimal reproducer when starting each:

- `rvs` sampling — needs a POST RNG model (design discussion first).
- `fit` — needs callable parameters (ppoptimize is the lead driver).
- `describe` / `rv_continuous`-style framework / `pearsonr` result object — needs structs
  (`@dataclass` → C struct).

## postpython Request Backlog

Needs discovered from ppstats. Items become issues in
`openteams-ai/postpython` when actively worked.

### Found during Target 1

- **`postpyc.math.NAN` / `INF` constants fail to lower**: the C backend
  emits them via `repr()` as the bare identifiers `nan` / `inf`;
  `nan` collides with libm's `double nan(const char *)` and fails to
  compile (`error: incompatible types when initializing type 'double'`).
  Interpreted mode works, so this is an interpreted/compiled divergence
  for valid POST source. Minimal reproducer: a `(n)->()` gufunc whose
  body does `out[0] = NAN; return`. Workaround in `_descriptive.py`:
  NaN produced arithmetically as `(a[i]-a[i])/(a[i]-a[i])`; revert when
  fixed. **Filed:**
  [postpython#36](https://github.com/openteams-ai/postpython/issues/36).

### Expected from Target 3

- Cross-package dependency resolution and wheel story
  ([#14](https://github.com/openteams-ai/postpython/issues/14)).
- Cross-module/-package inlining for hot inner calls into ppspecial
  ([#13](https://github.com/openteams-ai/postpython/issues/13)).

## Publication Checklist for Each Milestone

Before marking a target `Done`, publish: source changes, tests,
interpreted test output, native build output, any postpython
issue/request generated by the work, and a status update here. For
compiler-dependent claims, include the postpyc version or commit used
for verification.
