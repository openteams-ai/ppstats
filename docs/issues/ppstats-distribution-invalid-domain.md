# ppstats issue — distribution invalid-domain compatibility matrix

Target 2.3 pins the edge behavior of the 18 continuous-distribution kernels:
`norm`, `logistic`, `expon`, `uniform`, `laplace`, and `cauchy`, each with
`pdf`, `cdf`, and `ppf`. This is a compatibility record, not a claim that every
invalid parameter already matches SciPy.

## Registry-derived coverage

`scripts/distribution_edge_probe.py` deterministically generates the checked-in
`tests/_distribution_edge_registry.py` artifact. It crosses all 8 scale values
(`-inf`, `-2`, both signed zeros, `1e-300`, `2`, `+inf`, NaN) with all 6
locations (`-inf`, both signed zeros, `.5`, `+inf`, NaN), for every kernel. For
PDF/CDF, x is rebuilt for each `(loc, scale)`: infinities, NaN, both signed
zeros, `loc`, and `math.nextafter` values immediately below and above `loc` and
`loc + scale`. For PPF, q includes infinities, NaN, both signed zeros, `.5`,
both endpoints, their immediately inside/outside neighbors, and an explicit
set of lower/upper-tail values spanning `1e-5` through the minimum subnormal.

The PDF/CDF grid also includes finite adversarial extremes (`-1e10`, `1e10`),
which exercise branches that `±inf` can mask.  That produces **12,168** pins:
**5,256** PDF/CDF rows (12 kernels × 438 unique role-derived inputs) and
**6,912** PPF rows (6 kernels × 1,152 inputs). Exact
`(kernel, inputs)` repeats are removed only after signed-zero-preserving float
tokenization. The structural harness test regenerates the full input set and
requires exact equality with the artifact; it does not validate hand-picked IDs.

Every observed result passes through one probe classifier, yielding only a
NaN, positive-infinity, negative-infinity, sign-preserving finite value, or
exception outcome. Thus no finite value outcome can encode infinity. The strict
signed-zero comparator finds **858** interpreted/native differences, including
the PDF/CDF `scale=-0.0` or `+0.0` rows (interpreted `ZeroDivisionError` versus
observed C IEEE results).  The artifact's `blocker` field is also a required
SciPy-difference classification: each mode that lies outside the recorded
reference tolerance must have a tag, while a matching row must not have one.
The normal CDF and central-case PPF retain their published absolute envelopes;
the **45** deliberately sampled valid-tail normal-PPF violations are
specifically tagged as `ppspecial#11` debt. The tag is allowlisted to the eight
probabilities where that defect is actually observed, not to the tail region as
a whole, so a future mismatch at any other probed probability — including a tail
value that matches SciPy today — fails regeneration rather than hiding under
that issue.

Regenerate deliberately, after building the extension, with SciPy 1.18.0:

```bash
pixi exec -s python=3.13 -s numpy -s "scipy=1.18.0" python -m venv --system-site-packages /tmp/ppstats-t23-scipy
/tmp/ppstats-t23-scipy/bin/python -m pip install -e .
/tmp/ppstats-t23-scipy/bin/python scripts/build_ext.py
/tmp/ppstats-t23-scipy/bin/python scripts/distribution_edge_probe.py --write
```

The default tests only read the artifact, so SciPy is never a runtime dependency.

## Provenance and live reference

PyPI lane: Python 3.14, Linux, postpyc 0.3.0 from PyPI (`direct_url.json =
None`), ppspecial 0.1.2 (`435ecfe05761c8e192e977b562ea8fdc5f90c1fc`).

Upstream lane: `postpython/main` is verified at
`13bcf303dac44a6f93c60d0d77acc900cf1f6335`. The workspace submodule's detached
`HEAD` (`661e5f2`) is not that main checkout and is not provenance.

Live SciPy 1.18.0 re-evaluates all **12,168** hardcoded reference outcomes with
the same tolerance policy used by the default suite. SciPy emits expected
warnings for deliberately invalid values. The pinned ppstats behavior differs
from SciPy beyond the applicable tolerance on **4,636** interpreted rows and
**4,194** native rows; every one has an explicit classification. Interpreted
counts are **3,184** finite-invalid-scale #36, **911** non-finite-parameter
#36, **418** finite-invalid-q #36, **78** true-infinity-endpoint #36, and
**45** `ppspecial#11` valid-tail normal-PPF rows. Native differs only in the
finite-invalid-scale bucket (**2,742**). There are **858** interpreted/native
outcome differences, and no infinite-q PPF row carries the finite-q tag.

## Condensed matrix

| input class | SciPy 1.18 reference | interpreted PyPI 0.3.0 | native PyPI 0.3.0 | disposition |
| --- | --- | --- | --- | --- |
| Any NaN `x`, `loc`, or `scale` in PDF/CDF; NaN `q`, `loc`, or `scale` in PPF | NaN | NaN | NaN | parity after T2.3 guards |
| `loc=±inf` combined with every scale, including `scale=+inf` | mostly NaN | formula/support result | C IEEE result | exhaustive compatibility pins |
| `scale=-inf`, finite negative scale, and both signed-zero scales | NaN | observed formula/support or exception | observed IEEE result | explicitly pinned #36 debt |
| `x` immediately below/at/above `loc` | family support boundary | observed | observed | all pairs covered |
| uniform `x` immediately below/at/above `loc + scale` | second support boundary | observed | observed | all pairs covered |
| `x=±inf` with valid and invalid scales | valid-scale PDF/CDF limits; otherwise NaN | observed | observed | includes `inf x × invalid scale` |
| PPF q at/inside/outside `[0,1]`, signed zero, infinities, and NaN | endpoint/NaN rule | endpoint or sentinel/formula | endpoint or sentinel/formula | finite invalid q and sentinels are #36 debt; infinite q is NaN |
| signed-zero equality (`x=-0.0`, `loc=+0.0` and converse) | sign-sensitive where applicable | observed | observed | distinct input rows retained |

## Precedence and temporary policy

1. An already-NaN input wins and is returned directly, before every PDF/CDF
   support guard and every PPF endpoint branch.
2. Valid-domain PPF endpoint policy then applies: uniform endpoints are finite;
   exponential lower is finite; other unbounded endpoints use exact `±1e308`
   sentinels.
3. Finite out-of-range q currently folds into that endpoint policy.
4. Scale validation cannot yet produce the desired NaN from a finite input, so
   invalid-scale arithmetic and support-path behavior stays observable and
   tested rather than hidden.

The NaN guards use no manufactured NaN: they return the NaN argument that was
already supplied. This is compile-safe under postpython#36.

## Remaining valid-domain accuracy limitation

`norm_ppf` inherits ppspecial's broader valid-tail `ndtri` accuracy defect; at
`q <= 2.776e-17` the lossy transform reaches the sentinel, while larger tail
probabilities can still exceed the central absolute envelope. The registry
samples both regimes and identifies them as
[`ppspecial#11`](https://github.com/openteams-ai/ppspecial/issues/11) debt.
The Cauchy CDF/PPF now use reciprocal identities in both tails, so their
previous left-tail cancellation is no longer a known limitation.

## Resolution

1. **Now:** retain the matrix, source-level NaN propagation, exact endpoint
   sentinels, and signed-zero mode-divergence pins.
2. **After a released minimum postpyc includes [postpython#36](https://github.com/openteams-ai/postpython/issues/36):** add direct NaN results for finite
   invalid scale and finite invalid q, replace unbounded endpoint sentinels with
   true infinity, and flip the temporary pins to SciPy parity in both compiler
   lanes.

No invalid arithmetic, bit-casting, compiler branch, or C injection is an
acceptable interim substitute. See also
[`postpython-nan-lowering.md`](postpython-nan-lowering.md).
