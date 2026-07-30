# Draft postpyc investigation — remaining native long-mean throughput gap

**Proposed title:** `Direction requested: compensated scalar reduction remains
slower than numpy.mean despite a tight optimized loop`

**Status:** evidence package for upstream discussion; not filed.

## Summary

ppstats's guarded Neumaier mean passes its exact cancellation and non-finite
contracts, and stays within its hard native regression guard. It nevertheless
reaches only about 36% of `numpy.mean` throughput at `n=10^6` on the machine
below.

The emitted C before optimization is verbose, but that is **not an established
cause**. GCC 16.1 inlines the helper, removes the apparent dimension/itemsize
bookkeeping, hoists the base/end pointers, and emits a conventional pointer
loop. This draft therefore requests investigation and direction; it does not
claim a postpyc code-generation defect.

## Minimal POST reproducer

```python
from postyp import Array, Float64
from postpyc import guvectorize
from postpyc.math import fabs, isfinite


def neumaier_sum(a: Array[Float64]) -> Float64:
    s: Float64 = 0.0
    c: Float64 = 0.0
    for i in range(len(a)):
        x: Float64 = a[i]
        t: Float64 = s + x
        if fabs(s) >= fabs(x):
            c += (s - t) + x
        else:
            c += (x - t) + s
        s = t
    if not isfinite(s):
        return s
    return s + c


@guvectorize([], "(n)->()")
def mean(a: Array[Float64], out: Array[Float64]) -> None:
    out[0] = neumaier_sum(a) / len(a)
```

The `isfinite` guard and full scan are required. A later opposite infinity
must still turn the primary sum into NaN, while a one-signed infinity must not
be changed to NaN by the undefined compensation term.

## Emitted C versus optimized assembly

The pre-optimization translation unit contains temporary dimension, itemsize,
stride, and label variables. Judging runtime behavior from that form was
misleading. In the GCC `-O2` object:

- `neumaier_sum` is inlined into the local mean helper;
- length is loaded once;
- base plus offset and the end pointer are computed before the loop;
- each iteration loads through the pointer, advances it by 8, and compares it
  with the end pointer;
- `fabs` becomes a mask operation, followed by the required compensation
  branch and serial accumulator dependency.

Representative optimized assembly:

```asm
mov    0x10(%rdi),%rax
mov    (%rax),%rcx
mov    0x20(%rdi),%rax
add    (%rdi),%rax
lea    (%rax,%rcx,8),%rdx
...
movsd  (%rax),%xmm1
addsd  %xmm1,%xmm0
comisd %xmm4,%xmm5
jae    correction_branch
...
add    $0x8,%rax
cmp    %rax,%rdx
jne    loop
```

The surviving work is consistent with guarded compensated arithmetic: two
dependent accumulators, absolute-value comparison, a data-dependent branch,
and correction operations. NumPy is not required to preserve this exact
operation sequence and may use different reduction trees or vectorization.

## Exact C and assembly commands

```bash
mkdir -p /tmp/ppstats-t24-codegen
TMPDIR=/tmp/ppstats-t24-codegen CCACHE_DIR=/tmp/ppstats-t24-ccache \
  .pixi/envs/dev/bin/python -c '
from pathlib import Path
import ppspecial
from postpyc.build import build_file

root = Path(".").resolve()
out = Path("/tmp/ppstats-t24-codegen/ppstats_t24_codegen.so")
build_file(root / "ppstats/__init__.py", ext_module=True,
           module_name="ppstats_t24_codegen", output=out, keep_c=True,
           search_paths=[Path(ppspecial.__file__).resolve().parent.parent])
'
find /tmp/ppstats-t24-codegen -path '*pp-ext-*' \
  -name '00-_descriptive.c' -print
find /tmp/ppstats-t24-codegen -path '*pp-ext-*' \
  -name '00-_descriptive.o' -exec \
  objdump -drwC --no-show-raw-insn '{}' \;
```

Search the disassembly for the local `_mean` symbol. The static
`_neumaier_sum` symbol is absent because it was inlined.

## Reproducible source-candidate probe

The committed probe compiles three disposable POST implementations without
editing or importing them into production:

- four-way serial source unroll;
- two independent guarded-Neumaier lanes with a compensated merge;
- four independent guarded-Neumaier lanes with a compensated merge.

It first enforces the exact `10000 / 10002` cancellation result and all eleven
empty/non-finite/signed-zero mean outcomes. For timing, each candidate is
compared with the selected native kernel and NumPy through all six permutations
of those three timers. Every timer occupies every timing position twice per
cycle. The report includes every raw sample plus median, MAD, range, and
10th/90th percentiles.

```bash
CCACHE_DIR=/tmp/ppstats-t24-ccache \
  .pixi/envs/dev/bin/python scripts/build_ext.py
.pixi/envs/dev/bin/python \
  scripts/probes/summation_mean_candidates.py
```

On one recorded two-cycle run, all 36 correctness rows passed. Indicative
`n=10^6` results were:

| candidate | candidate / selected | candidate median | MAD | raw range |
| --- | ---: | ---: | ---: | ---: |
| serial unroll | 0.948x | 1.270 ms | 0.061 ms | 1.121–1.591 ms |
| two lanes | 0.956x | 1.186 ms | 0.090 ms | 1.049–1.365 ms |
| four lanes | 0.953x | 1.198 ms | 0.072 ms | 1.006–1.362 ms |

These small median differences are not a reproducible material win: dispersion
is comparable to or larger than the apparent improvement, and selected-kernel
medians varied across the three independently calibrated comparisons. The
probe is committed so the result can be repeated across machines and compiler
versions; no candidate is selected from this single run.

## Production performance report

The production report validates each timed scalar result against a
`math.fsum` reference, then rotates selected/native-naive/NumPy through all six
timing orders. Its hard gate remains selected / native-naive <= 3.0x; NumPy
parity is diagnostic because no stable acceptance threshold has been defined.

```bash
.pixi/envs/dev/bin/python scripts/summation_performance_report.py
```

Recorded 12-sample result:

| n | selected / native-naive | status | NumPy / selected |
| ---: | ---: | --- | ---: |
| 100,000 | 1.389x | PASS | 0.238x |
| 1,000,000 | 1.391x | PASS | 0.361x |

Thus the catastrophe guard passes, but the absolute NumPy-parity goal remains
unresolved.

## Questions for upstream

1. Is the optimized scalar loop above the expected lowering for this POST
   source and exact floating-point contract?
2. Are there backend optimizations that can improve it without reassociation,
   early infinity return, or weakening the exact cancellation case?
3. Can postpyc express or safely infer independent compensated lanes in a form
   that optimizes consistently across supported C compilers?
4. If exact serial Neumaier semantics inherently preclude NumPy-like
   throughput, should POST expose a reduction primitive with an explicit
   numerical contract (for example, accuracy-bounded pairwise or reproducible
   compensated reduction) rather than relying on scalar source transformations?

An upstream response that the assembly is already expected would still be
useful: ppstats can then record NumPy parity as incompatible with its present
exact cancellation gate unless a different numerical contract is adopted.
