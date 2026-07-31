# Target 2 — Accuracy & Compatibility Harness: work breakdown

Target 2 is **`Active`**; T2.1 is implemented. The shared registry, comparator,
reports, domain matrices, packaging gate, and bounded source-level summation
experiment have landed. Named upstream compatibility/accuracy debt and the
long-mean NumPy-throughput goal remain unresolved, so this document must not be
read as a Target 2 completion claim. Exact final-source results are recorded in
[`target-2-verification.md`](target-2-verification.md).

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

`ppstats-bench` remains an exploratory external SciPy comparison. It can
silently skip native execution and therefore is not an acceptance gate.
Target 2's authoritative in-repo path is SciPy-free by default: deterministic
hardcoded SciPy 1.18 references, with a lazy opt-in live-SciPy mode. The
in-repo performance report requires a fresh local native extension and returns
nonzero on setup or hard-guard failure.

## Accuracy contract

- Published tolerances are compatibility contracts and must not be weakened.
- General and direct-formula cases target `1e-12` relative error, with
  case-specific absolute tolerances where values are zero or near zero.
- Normal CDF and central PPF cases use their documented absolute envelopes
  (CDF below `1.2e-7`; central PPF approximately `2.5e-7 * scale`), not an
  unsuitable relative-only test near the PPF zero crossing. Deliberately
  sampled valid-tail violations are classified as ppspecial#11 debt; they do
  not widen the central tolerance or license arbitrary interior regressions.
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

**Status:** `Done`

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
- **Out of scope:** kernel changes, complete edge/domain coverage, and
  long-vector accuracy decisions.
- **Implementation files:** `tests/_accuracy.py`,
  `scripts/accuracy_report.py`, related accuracy tests, and roadmap updates.
- **DoD:** the registry matches the public export inventory; baseline tables run
  in interpreted and fresh-native modes in both compiler lanes; the
  `norm_ppf` zero-crossing case uses its absolute envelope; default execution
  proves scipy was not imported; requested-mode and numerical failures are
  actionable and nonzero.

## T2.2 — Reduction edge cases (empty, single-element, ±0, ∞, NaN)

**Status:** implementation complete; scalar-empty parity `Blocked` on #36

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

**Status:** matrix complete; parity `Blocked` on #36 and tail accuracy tracked
in ppspecial#11

**Goal:** define and pin the compatibility boundary for the 18 distribution
kernels.

**Findings.** The committed role-derived probe
[`scripts/distribution_edge_probe.py`](../scripts/distribution_edge_probe.py)
crosses every kernel with all 6 locations and 8 scales. For every `(loc,
scale)` it uses signed zero, infinities, NaN, `loc`, `nextafter` neighbors of
`loc`, and (for every PDF/CDF) `nextafter` neighbors of `loc + scale`; PPFs
also use both signed zeros, both endpoints, their inside/outside neighbors,
infinities, NaN, and explicit normal-tail probabilities. The resulting 12,168
pins are 12 × 438 PDF/CDF inputs plus 6 × 1,152 PPF inputs. All NaN arguments
propagate, including `loc`/`scale` at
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
count is 12,168 hardcoded SciPy outcomes; live SciPy 1.18.0 re-evaluates them
at 0 artifact mismatches. Beyond-tolerance differences are 4,636 interpreted
and 4,194 native, all classified as #36 or ppspecial#11 debt. The strict
interpreted/native matrix contains 858 cross-mode outcomes.

## T2.4 — Long-vector summation decision

**Status:** T2.4a/T2.4b and the bounded T2.4c source experiment are complete;
the NumPy-throughput objective remains `Active`

**Goal:** address naive summation's `O(n*epsilon)` error growth and the observed
long-vector `mean` performance gap.

**Decision and full evidence:**
[`target-2-summation-decision.md`](target-2-summation-decision.md) and
[`target-2-summation-capabilities.md`](target-2-summation-capabilities.md).
Summary: guarded Neumaier for `_mean`, recursive blocked pairwise for `_sumsq`.

**Capability findings** (verified in both required lanes). Self-recursion,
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

**T2.4c result.** A committed disposable probe compiles serial-unroll,
two-lane, and four-lane guarded-Neumaier candidates, applies 36 exact and
non-finite correctness gates, and balances all six timing orders with raw
dispersion. Candidate ratios vary materially between runs and compiler lanes;
none is a reproducible selection-grade win. Production remains serial guarded
Neumaier. Selected/native-naive passes the 3.0x hard guard in both final lanes,
but NumPy/selected remains roughly 0.22x–0.40x across repeated runs on a
loaded machine. The optimized-assembly
investigation is a local draft, not a filed upstream report.

## T2.5 — `norm_ppf` / `ndtri` accuracy

**Status:** `Blocked`; coordinated with ppspecial and optional in T2

ppstats re-tightens and re-verifies `norm_ppf` only after a coordinated
ppspecial `ndtri` improvement lands. Keep this cross-repository dependency and
do not replace the current documented absolute envelope prematurely. T2.5 may
remain outside Target 2's critical path.

## T2.6 — Documentation consolidation and flip to `Done`

**Status:** `Active`

The domain/accuracy results, issue statuses, adversarial package acceptance,
and final both-lane evidence are recorded. Target 2 remains `Active` because
#36/PR #43, ppspecial#11, and the NumPy-throughput goal remain unresolved; the
scalar-reduction investigation is still an unfiled draft.

---

## Suggested sequence

T2.1 → (T2.2 ∥ T2.3 ∥ T2.4) → T2.6, with T2.5 tracked independently and
coordinated with ppspecial. Timebox T2.4 and split it if compiler work would
otherwise delay the viable accuracy improvement.

## Upstream items

- **postpython #36:** NaN/∞ constants fail to lower; relevant to T2.2/T2.3.
- **postpython #14:** cross-package dependency resolution and wheel story.
- **postpyc no-numpy gufunc fallback:** filed as
  [postpython#40](https://github.com/openteams-ai/postpython/issues/40).
- **postpython local array workspaces:** filed as
  [postpython#51](https://github.com/openteams-ai/postpython/issues/51).
- **ppspecial `ndtri`:** tracked as
  [ppspecial#11](https://github.com/openteams-ai/ppspecial/issues/11).
