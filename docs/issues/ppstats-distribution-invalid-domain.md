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
both endpoints, and their immediately inside/outside neighbors.

That produces **7,272** pins: **4,104** PDF/CDF rows (12 kernels × 342 unique
role-derived inputs) and **3,168** PPF rows (6 kernels × 528 inputs). Exact
`(kernel, inputs)` repeats are removed only after signed-zero-preserving float
tokenization. The structural harness test regenerates the full input set and
requires exact equality with the artifact; it does not validate hand-picked IDs.

Every observed result passes through one probe classifier, yielding only a
NaN, positive-infinity, negative-infinity, sign-preserving finite value, or
exception outcome. Thus no finite value outcome can encode infinity. The strict
signed-zero comparator finds **590** interpreted/native differences, all
PDF/CDF rows with `scale=-0.0` or `+0.0` (interpreted `ZeroDivisionError`
versus observed C IEEE results).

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

Live SciPy 1.18.0 re-evaluates all **7,272** hardcoded reference outcomes with
strict signed-zero comparison: **0** artifact mismatches and **0** evaluation
errors. SciPy emits expected warnings for deliberately invalid values. The
pinned ppstats behavior differs from SciPy on **3,214** interpreted rows and
**2,874** native rows. Of those, **3,035** interpreted and **2,695** native
rows carry a `blocker` and are invalid-domain #36 debt. The remaining **179**
rows (the same set in both modes) violate no published tolerance and break down
as:

- **92** with non-finite `loc` or `scale` (67 have infinite `loc`, 60 have
  `scale = +inf`; the sets overlap) — an endpoint or support guard
  short-circuits before SciPy's NaN, e.g. `cauchy_ppf(0.0, loc=+inf,
  scale=2.0)` → ppstats `-1.05e308`, SciPy NaN. These are *not* valid-domain
  rows; they are unpinned-parameter debt of the same #36 family, distinguished
  only by lacking a `blocker` tag.
- **87** with finite `loc` and finite `scale > 0` — genuinely valid-domain.
  Of these, **12** are pure signed-zero differences (e.g.
  `expon_cdf(-0.0, loc=+0.0, scale=2.0)` → SciPy `+0.0`, ppstats `-0.0`),
  which is neither an endpoint sentinel nor approximation error; the rest are
  endpoint sentinels or documented approximation error.

## Condensed matrix

| input class | SciPy 1.18 reference | interpreted PyPI 0.3.0 | native PyPI 0.3.0 | disposition |
| --- | --- | --- | --- | --- |
| Any NaN `x`, `loc`, or `scale` in PDF/CDF; NaN `q`, `loc`, or `scale` in PPF | NaN | NaN | NaN | parity after T2.3 guards |
| `loc=±inf` combined with every scale, including `scale=+inf` | mostly NaN | formula/support result | C IEEE result | exhaustive compatibility pins |
| `scale=-inf`, finite negative scale, and both signed-zero scales | NaN | observed formula/support or exception | observed IEEE result | explicitly pinned #36 debt |
| `x` immediately below/at/above `loc` | family support boundary | observed | observed | all pairs covered |
| uniform `x` immediately below/at/above `loc + scale` | second support boundary | observed | observed | all pairs covered |
| `x=±inf` with valid and invalid scales | valid-scale PDF/CDF limits; otherwise NaN | observed | observed | includes `inf x × invalid scale` |
| PPF q at/inside/outside `[0,1]`, signed zero, infinities, and NaN | endpoint/NaN rule | endpoint or sentinel/formula | endpoint or sentinel/formula | explicitly pinned #36 debt |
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

## Known pre-existing accuracy limitation

`cauchy_cdf(-2.0, 0.5, 1e-300)` returns `0.0`; SciPy 1.18.0 returns
approximately `1.27e-301`. This is unchanged from base `ffc2c8a` and comes
from catastrophic cancellation in `0.5 + atan(z) / PI` in the far-left tail.
It violates no published tolerance and is not changed in this slice.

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
