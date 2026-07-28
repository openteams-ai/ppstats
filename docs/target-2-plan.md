# Target 2 — Accuracy & Compatibility Harness: work breakdown

Target 2 and T2.1 are **`Active`**. This stacked PR is policy-only: existing
hardcoded tests, the `norm_ppf` zero-crossing regression, and
`../ppstats-bench` are groundwork, but the planned shared registry, comparator,
and report are not complete until implementation PRs land. The scope follows
ppspecial Target 3 (still `Ready`) and the accuracy requirements in the
PostSciPy roadmap.

## Required verification lanes

Every compiler-dependent acceptance claim requires fresh, recorded builds in
both lanes:

1. the released minimum, **postpyc 0.3.0 from PyPI**, and
2. current upstream **postpython `main`**.

For the upstream lane, record the exact commit. A detached submodule checkout
is acceptable only when `HEAD`, local `main`, `origin/main`, and live GitHub
`main` all resolve to that same SHA. Neither lane replaces the other; requiring
unreleased behavior requires an explicit minimum-version decision.

The dependency baseline remains ppspecial 0.1.2 (git `435ecfe`) until a later
slice deliberately changes it. Native module path/mtime checks may establish
only that an extension is local and is not older than the local ppstats source.
They are not compiler or dependency provenance; authoritative provenance comes
from the fresh recorded build in each required lane.

## Relationship to `../ppstats-bench`

`ppstats-bench` remains the external, scipy-linked performance and cross-check
harness. Target 2's in-repo path is scipy-free by default: deterministic
hardcoded scipy 1.18 references, with a lazy opt-in live-scipy mode. T2.1 plans
the canonical baseline-case registry/report foundation; it is not the complete
domain-wide accuracy table, which later slices populate.

## Accuracy contract

- Published tolerances are compatibility contracts and must not be weakened.
- General and direct-formula cases target `1e-12` relative error, with
  case-specific absolute tolerances where values are zero or near zero.
- Normal CDF and PPF cases use their documented inherited absolute envelopes
  (CDF below `1.2e-7`; PPF approximately `2.5e-7 * scale`), not an unsuitable
  relative-only test near the PPF zero crossing.
- The generic comparator uses `|got-ref| <= atol + rtol*|ref|` and treats
  `+0.0` and `-0.0` as numerically equal by default. `AccuracyCase` and the
  comparator will expose explicit case-level signed-zero checking for T2.2.

## Definition of done

Each implementation slice must:

- test interpreted and freshly compiled execution;
- use deterministic hardcoded references by default, with the producing scipy
  call cited and no default runtime scipy import;
- fail clearly when a requested native or scipy mode is unavailable, without
  silently falling back;
- make numerical report failures return nonzero;
- preserve or tighten published tolerances;
- update the roadmap and file compiler gaps upstream with minimal reproducers;
- keep ppstats source free of compiler-specific escape hatches; and
- record compiler/dependency provenance from fresh builds in both required
  lanes.

Before Target 2 can become `Done`, packaging acceptance also requires:

- artifacts built through the PyPA `build` frontend;
- wheel and sdist contents inspected for the intended source-only payload;
- wheel and sdist installed and smoke-tested in fresh environments;
- Hatchling retained as the source-only PEP 517 backend; and
- no native Hatch, build-time install, or import-time compilation hooks.

## Slice ordering and dependencies

```
T2.1 (harness) ──┬── T2.2 (reduction edge cases)
                 ├── T2.3 (distribution edge cases / invalid params)   [partly BLOCKED #36]
                 └── T2.4 (long-vector summation decision)             [meatiest; may split]
T2.5 (norm_ppf / ndtri accuracy) ── coordinated with ppspecial         [optional in T2]
T2.6 (docs consolidation + flip to Done)                               [closer]
```

T2.1 lands first; T2.2, T2.3, and T2.4 can then proceed independently. T2.5
remains coordinated with ppspecial. T2.6 closes the target.

---

## T2.1 — Accuracy-harness foundation

**Status:** `Active`

**Goal:** define and implement the canonical baseline-case registry, comparator,
and report that later slices extend. T2.1 does not claim complete domain-wide
coverage or a final per-function accuracy table.

- **In scope:**
  - `AccuracyCase` and a comparator using `atol + rtol*|ref|`, with default
    numerical equality for signed zero and an explicit case-level signed-zero
    option reserved for T2.2 cases.
  - A registry covering every public export with baseline references, reference
    provenance, and tolerances that preserve the published contracts above.
  - Lazy opt-in scipy comparison; the default path remains scipy-free.
  - A report for interpreted and freshly compiled native modes. Requested
    missing modes fail, and numerical, shape, execution, or setup failures
    return nonzero.
  - Local path/mtime diagnostics for native artifacts, clearly separated from
    the authoritative fresh-build provenance recorded for both compiler lanes.
- **Out of scope:** kernel changes, complete edge/domain coverage, long-vector
  accuracy decisions, and any claim that executable implementation has already
  landed.
- **Planned implementation files:** `tests/_accuracy.py`,
  `scripts/accuracy_report.py`, related accuracy tests, and roadmap updates.
- **DoD:** the registry matches the public export inventory; baseline tables run
  in interpreted and fresh-native modes in both compiler lanes; the
  `norm_ppf` zero-crossing case uses its absolute envelope; default execution
  proves scipy was not imported; requested-mode and numerical failures are
  actionable and nonzero.

## T2.2 — Reduction edge cases (empty, single-element, ±0, ∞, NaN)

**Status:** `Active`

**Goal:** pin domain behavior for the nine descriptive kernels beyond the
baseline vectors.

**Findings.** The empirical edge matrix is complete. For `n = 1`, `±0.0`,
`±inf`, NaN in the first/middle/last position, and constant vectors, all nine
kernels agree across interpreted and compiled/native modes and match
scipy/numpy. No signed-zero divergence exists (numpy `mean([-0.0, -0.0])` is
`+0.0`), so no case here requires T2.1's explicit signed-zero check.

The **only** cross-mode divergence is the **empty input vector**: interpreted
scalar reductions (`mean`, `variance`, `gmean`, `hmean`, `skew`, `kurtosis`,
`moment(a, 2)`, `sem(a, 1)`) raise `ZeroDivisionError` — Python raises on scalar
`0.0 / 0` — while compiled/native and scipy return NaN under IEEE division.
`moment(a, 0)` → `1.0` and `moment(a, 1)` → `0.0` return early before dividing
and never diverge.

**Two-step resolution.**

1. **Now (this slice):** fix `zscore`'s empty case — its `(n)` output is simply
   empty, so an early `return` before `_mean` needs no NaN constant and is safe
   on the released compiler; interpreted `zscore([], 0)` now returns an empty
   array like compiled/native and scipy. Land the full edge matrix as tests and
   pin the scalar-empty divergence: interpreted `pytest.raises(ZeroDivisionError)`,
   compiled/native `assert np.isnan(...)`.
2. **Later (gated on #36 / PR #43):** once a `postpyc` release adopts the #36 fix
   for compile-safe NaN, add `if len(a) == 0: out[0] = NAN; return` guards to the
   scalar reductions and flip the interpreted pins to `math.isnan`, restoring
   full cross-mode parity with scipy.

The divergence is documented and deliberately pinned in
[`docs/issues/ppstats-empty-vector-divergence.md`](issues/ppstats-empty-vector-divergence.md);
it weakens no published tolerance and does not touch the released-compiler
build.

## T2.3 — Distribution edge cases and invalid parameters

**Status:** `Active`; parity partly `Blocked` on #36

**Goal:** define and pin the compatibility boundary for the 18 distribution
kernels.

**Findings.** The committed role-derived probe
[`scripts/distribution_edge_probe.py`](../scripts/distribution_edge_probe.py)
crosses every kernel with all 6 locations and 8 scales. For every `(loc,
scale)` it uses signed zero, infinities, NaN, `loc`, `nextafter` neighbors of
`loc`, and (for every PDF/CDF) `nextafter` neighbors of `loc + scale`; PPFs
also use both signed zeros, both endpoints, their inside/outside neighbors,
infinities, and NaN. The resulting 7,272 pins are 12 × 342 PDF/CDF inputs plus
6 × 528 PPF inputs. All NaN arguments propagate, including `loc`/`scale` at
PPF endpoint and out-of-range branches. There are 590 per-mode differences,
all zero-scale PDF/CDF arithmetic paths: ordinary Python raises
`ZeroDivisionError`; compiled C returns the observed IEEE result. This includes
two exponential `-inf` rows (`expon_pdf` and `expon_cdf` with `scale=-0.0` and
`x > loc`). The shared compatibility registry pins each mode independently; it
never compares native with interpreted blindly.

**Two-step resolution.**

1. **Now (T2.3):** retain the existing finite invalid-scale and out-of-range
   behavior as explicit compatibility pins, add compile-safe `isnan` guards
   before every PPF endpoint branch, and document the exact `±1e308` sentinel
   policy. This restores NaN propagation without manufacturing a NaN.
2. **Later (after a released minimum compiler contains #36):** return NaN for
   every finite `scale <= 0` and finite `q` outside `[0, 1]`, then replace
   unbounded endpoint sentinels with true infinities. Do not take that step
   based solely on an unreleased upstream compiler lane.

Both required lanes are verified against ppspecial 0.1.2 (`435ecfe`): lane 1
with postpyc 0.3.0 from PyPI, and lane 2 with upstream postpython `main` at
`13bcf303dac44a6f93c60d0d77acc900cf1f6335`, where local `main`, `origin/main`,
and live GitHub `main` all reconcile and a detached worktree at that SHA was
built fresh. Each lane passes the full edge suite, compiles via
`build_native.py` and `build_ext.py` (27 ufuncs), and passes the baseline
accuracy report in both interpreted and native modes. The registry-derived
count is 7,272 hardcoded SciPy outcomes; live SciPy 1.18.0 re-evaluates them
with strict signed-zero comparison at 0 artifact mismatches and 0 evaluation
errors. Against SciPy, the pinned ppstats behavior differs on 3,214
interpreted rows and 2,874 native rows: 3,035 and 2,695 respectively carry a
`blocker` and are invalid-domain #36 debt. The remaining 179 (the same set in
both modes) violate no published tolerance, but the "valid-domain" label
applies to only 87 of them — 92 have non-finite `loc`/`scale` and are untagged
debt of the same #36 family, and 12 of the 87 are pure signed-zero differences
rather than endpoint sentinels or approximation error.

## T2.4 — Long-vector summation decision

**Status:** `Active`; split into T2.4a (decision evidence) / T2.4b
(implementation) / T2.4c (throughput, conditional)

**Goal:** address naive summation's `O(n*epsilon)` error growth and the observed
long-vector `mean` performance gap.

**Decision and full evidence:**
[`target-2-summation-decision.md`](target-2-summation-decision.md) and
[`target-2-summation-capabilities.md`](target-2-summation-capabilities.md).
Summary: guarded Neumaier for `_mean`, recursive blocked pairwise for `_sumsq`.

**Capability findings** (dev env; both lanes still owed). Self-recursion,
dynamic two-bound `range(lo, hi)`, `while`, and `isfinite`/`isnan`/`isinf` all
lower correctly. Local array workspaces do not, and cannot — `np.zeros` is not
lowered (`PP900`) and numpy cannot be ingested by POST at all (`PP008`), so the
diagnostic's "import by name" hint has no route. That removes bottom-up
pairwise, streaming binary-carry pairwise, and the explicit interval stack from
consideration; recursive pairwise survives because it holds partials in scalar
call frames. Filed as
[`issues/postpython-local-array-workspaces.md`](issues/postpython-local-array-workspaces.md).

**Correctness hazard, now a hard requirement.** Unguarded Neumaier returns NaN
for `sum([1.0, inf])`, because the correction computes `(inf - inf) + 1.0`. That
would have broken the T2.2 infinity pins. Every compensated candidate must scan
all elements (never returning early on the first infinity, so a later opposite
infinity still yields NaN) and skip the correction when the running sum is
non-finite. `isfinite` is compile-safe, so postpython #36 is untouched.

**Two performance metrics, reported separately.** Regression against current
naive summation is a guard; the absolute gap against `numpy.mean` is the goal. A
candidate can pass the guard while leaving the goal untouched, so neither may
substitute for the other. If the absolute gap does not improve, T2.4b may still
land the accuracy work, but the roadmap must record the throughput objective as
unresolved and T2.4c must be opened — not marked complete because the guard
passed.

**Scope boundary as landed.** `moment(a, 2)` does **not** remain naive: T2.4b
routes it through `_sumsq`, and the positive higher moments in `moment`, `skew`,
and `kurtosis` through a matching blocked-pairwise power helper. That was
required, not optional — leaving those accumulators naive while `_sumsq` was
compensated made `variance(a)` and `moment(a, 2)` disagree by `1.11e-11` on an
ill-conditioned long vector, worse than the published `1e-12` contract, where
previously both were naive and agreed bit-for-bit. Their equality is now
asserted bit-exactly.

Still naive after this slice, as a recorded scope boundary rather than an
oversight: `gmean` and `hmean` (sums of logarithms and of reciprocals), and
`moment`'s negative-order reciprocal-power path.

## T2.5 — `norm_ppf` / `ndtri` accuracy

**Status:** `Blocked`; coordinated with ppspecial and optional in T2

ppstats re-tightens and re-verifies `norm_ppf` only after a coordinated
ppspecial `ndtri` improvement lands. Keep this cross-repository dependency and
do not replace the current documented absolute envelope prematurely. T2.5 may
remain outside Target 2's critical path.

## T2.6 — Documentation consolidation and flip to `Done`

**Status:** `Later`

Fold the completed domain/accuracy results into README and docstrings, reconcile
upstream issues, complete the packaging acceptance checks, and mark Target 2
`Done` only after recording successful verification in both required compiler
lanes, including exact upstream-main and dependency SHAs.

---

## Suggested sequence

T2.1 → (T2.2 ∥ T2.3 ∥ T2.4) → T2.6, with T2.5 tracked independently and
coordinated with ppspecial. Timebox T2.4 and split it if compiler work would
otherwise delay the viable accuracy improvement.

## Upstream items

- **postpython #36:** NaN/∞ constants fail to lower; relevant to T2.2/T2.3.
- **postpython #14:** cross-package dependency resolution and wheel story.
- **postpyc no-numpy gufunc fallback:** file the existing reproducer in T2.6.
- **ppspecial `ndtri`:** coordinated accuracy work for T2.5.
