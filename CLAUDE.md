# Claude review guide

Review this repository as a numerical-compatibility and compiler-pressure
package, not as an ordinary pure-Python library. Treat `ROADMAP.md`,
`docs/target-2-plan.md`, and the issue records as claims that must agree with
the executable evidence.

## Review priorities

1. Look for false completion claims. Target 2 remains `Active` while the
   `norm_ppf` tail is blocked on
   [ppspecial#11](https://github.com/openteams-ai/ppspecial/issues/11), the
   long-mean NumPy-throughput goal is unresolved, or a required upstream report
   is still only a draft.
2. Challenge every compatibility classification. A new SciPy mismatch must
   fail registry generation unless its exact input role belongs to a named,
   documented upstream blocker. In particular, do not let `ppspecial#11`
   become a catch-all for arbitrary interior `norm_ppf` regressions.
3. Check interpreted and compiled outcomes independently. Agreement between
   them is not enough: native tests and reports must compare against absolute
   hardcoded references, including non-finite and signed-zero behavior.
4. Treat benchmark numbers as diagnostics unless a threshold is explicitly
   machine-enforced. Require output correctness before timing, balanced timer
   positions, raw/dispersion evidence for small differences, and a
   same-toolchain baseline.
5. Inspect optimized assembly before attributing runtime cost to verbose
   generated C. The current scalar-reduction draft explicitly does not claim
   that pre-optimization bookkeeping survives GCC.
6. Audit packaging adversarially: unsafe or duplicate archive members,
   structural metadata parsing, exact source payload, fresh isolated installs,
   and any build/install/import-time native artifact.
7. Reconcile issue truth with GitHub before accepting status prose:
   postpython #36 / PR #43, postpython #40, postpython #51, and ppspecial #11.
   Do not infer that a draft was filed.

## Required verification

Run from the repository root with the compiler cache redirected to `/tmp`.
The routine suite excludes the opt-in million-element contract, so both pytest
commands are required.

```bash
CCACHE_DIR=/tmp/ppstats-review-ccache \
  .pixi/envs/dev/bin/python -m pytest tests/
CCACHE_DIR=/tmp/ppstats-review-ccache \
  .pixi/envs/dev/bin/python -m pytest tests/ -m long_vector

CCACHE_DIR=/tmp/ppstats-review-ccache \
  .pixi/envs/dev/bin/python scripts/build_native.py
CCACHE_DIR=/tmp/ppstats-review-ccache \
  .pixi/envs/dev/bin/python scripts/build_prefix.py
CCACHE_DIR=/tmp/ppstats-review-ccache \
  .pixi/envs/dev/bin/python scripts/build_ext.py

.pixi/envs/dev/bin/python scripts/accuracy_report.py \
  --reference hardcoded --mode both
.pixi/envs/dev/bin/python scripts/summation_report.py --mode both
.pixi/envs/dev/bin/python scripts/summation_performance_report.py
.pixi/envs/dev/bin/python scripts/probes/summation_mean_candidates.py
.pixi/envs/dev/bin/python scripts/package_acceptance.py
```

Run the mutation checks on both declared surfaces:

```bash
.pixi/envs/dev/bin/python scripts/mutation_check.py --surface default
.pixi/envs/dev/bin/python scripts/mutation_check.py --surface native_pytest
```

Compiler-dependent acceptance requires the same final source to pass twice:

- released lane: PyPI `postpyc 0.3.0`, with no `direct_url.json`;
- upstream lane: a reconciled archive/worktree of current
  `postpython/main`, recording the exact SHA;
- both lanes: ppspecial 0.1.2 at
  `435ecfe05761c8e192e977b562ea8fdc5f90c1fc`.

Use an explicit `PYTHONPATH` for the upstream lane and print resolved module
paths before trusting its results. Rebuild the released-lane extension after
the upstream run so the repository is left in its default state.

## Documentation audit

Before approving, search all maintained docs for stale row counts, old timing
figures, “policy-only” wording, “lane owed” wording, and claims that
`../ppstats-bench` has behavior it does not implement:

```bash
rg -n \
  '7,272|7272|8,424|8424|policy-only|lane 2.*owed|required-native|2\.5e-7|T2\.4c' \
  README.md ROADMAP.md CONTEXT.md docs
```

The authoritative distribution counts come from the checked-in registry and
`tests/_accuracy.py`, not copied prose. The `norm_ppf` central-case absolute
envelope must be qualified by the separately classified valid-tail debt.

## Review output

Lead with ranked, reproducible findings and exact file/line references. Separate
production defects, test-harness holes, documentation drift, and upstream
blockers. State which commands actually ran and which compiler lane produced
each artifact. Never file an issue, push, or publish a local draft without
explicit user authorization.
