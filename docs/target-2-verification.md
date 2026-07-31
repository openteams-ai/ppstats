# Target 2 final-source verification record

Recorded 2026-07-29. This closes the unblocked local acceptance work; it does
not mark Target 2 `Done`.

## Provenance

| lane | postpyc/postyp source | ppspecial |
| --- | --- | --- |
| released minimum | PyPI postpyc 0.3.0; `direct_url.json` absent | 0.1.2 at `435ecfe05761c8e192e977b562ea8fdc5f90c1fc` |
| upstream main | reconciled source archive at `13bcf303dac44a6f93c60d0d77acc900cf1f6335`; resolved paths printed under `/tmp/ppstats-postpython-main` | 0.1.2 at the same `435ecfe…` commit |

Live GitHub `postpython/main`, local `main`, and `origin/main` were reconciled
to `13bcf303…`. The workspace sibling's checked-out `661e5f2` branch was not
used as main-lane provenance.

## Both compiler lanes

Each lane passed:

- 24,727 routine tests, with two optional-dependency skips and the opt-in
  long-vector test deselected;
- the separate `n=1e6` long-vector test;
- native module, prefix package, and 27-ufunc extension builds;
- all six self-checking compiler-capability probes;
- all 27 hardcoded baseline cases in interpreted and native modes;
- all exact/compatibility summation report cases in interpreted and native
  modes;
- the native mean performance hard guard at `n=1e5` and `n=1e6`;
- all 36 disposable-candidate correctness rows; and
- all eight mutations on both the default and native-pytest surfaces.

The released-lane performance report measured selected/native-naive at 1.378x
and 1.340x, with NumPy/selected at 0.238x and 0.304x. The upstream lane
measured 1.388x and 1.338x, with NumPy/selected at 0.239x and 0.308x. The 3.0x
hard guard passes; NumPy parity remains unresolved.

Candidate timing is diagnostic. Serial-unroll, two-lane, and four-lane
guarded-Neumaier ratios moved materially between balanced runs and lanes; no
candidate is a reproducible selection-grade win. Production remains the serial
guarded-Neumaier implementation.

## Distribution reference

The SciPy 1.18.0 adapter re-evaluated all 12,168 checked-in rows with zero
artifact mismatches:

- 5,256 PDF/CDF rows and 6,912 PPF rows;
- 858 interpreted/native outcome differences;
- 4,636 interpreted and 4,194 native beyond-tolerance SciPy differences, all
  explicitly classified as postpython#36 or ppspecial#11 debt; and
- 45 allowlisted valid-tail normal-PPF rows associated with ppspecial#11.

The central `norm_ppf` absolute envelope is not described as domain-wide.
Probabilities across the known tail region are sampled explicitly, and the
ppspecial#11 tag is allowlisted to the eight probabilities where the defect is
actually observed. Every other probed probability — including the remaining
tail values that match SciPy today, and `0.5` — remains unclassifiable, so a
regression there fails regeneration rather than inheriting the tag.

Corrected on 2026-07-30: the allowlist was previously derived as "any interior
probability except 0.5", which covered 15 of the 16 probed interior values and
would have absorbed a new regression at any of the seven that match SciPy
today. Narrowing it to the eight observed probabilities left all 12,168
checked-in rows unchanged.

Residual, deliberately accepted: the tag is keyed on the probability, not the
full `(q, loc, scale)` role, so three rows that share an observed probability
while matching SciPy today would still be absorbed by `_blocker` rather than
raising. Those rows are `norm_ppf` at `q` of `1e-16`, `1e-15`, and `1e-12` with
`loc=0.5`, `scale=1e-300`. The generator is not tightened to input triples,
which would churn on any legitimate ppspecial refresh; the gap is caught at
registry level instead. `tests/test_distributions.py` pins the tagged row count
at 45 — detecting a row appearing — and additionally asserts those three named
rows stay untagged, which detects a one-for-one migration that would leave both
the count and the probability set unchanged.

## Packaging

`scripts/package_acceptance.py` passed from the final source with network
access. It:

- built through the PyPA `build` frontend;
- structurally validated a universal `py3-none-any` wheel and source-only
  sdist;
- rejected unsafe/duplicate archive members, build hooks, non-Hatchling
  backend configuration, native/generated payloads, and source inventory
  drift;
- installed wheel and sdist independently into fresh environments with the
  NumPy extra;
- exercised all 27 exports; and
- found no install-time or import-time ppstats native artifact.

## Upstream reconciliation and remaining blockers

- postpython #36 exists; PR #43 remains open/unmerged, so released-minimum
  finite-NaN/infinity parity cannot change yet.
- postpython #40 records the no-NumPy gufunc fallback defect.
- postpython #51 records the local-array-workspace capability gap.
- ppspecial #11 records `ndtri` valid-tail accuracy and sentinel failures.
- `docs/issues/postpyc-scalar-reduction-codegen.md` is an evidence package for
  discussion, not a filed issue. Publishing it requires explicit user
  authorization.

Target 2 remains `Active` because upstream numerical/compatibility debt and the
NumPy-throughput objective remain unresolved. The completed local work does not
convert those dependencies into passing results.
