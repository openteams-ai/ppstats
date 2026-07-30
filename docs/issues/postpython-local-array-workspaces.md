# postpython issue — no route to a local array workspace inside a kernel

Discovered during Target 2.4 (long-vector summation decision) while probing
which summation strategies are implementable. This is a **compiler capability
gap**, not an interpreted/compiled divergence: the affected source does not
compile at all.

Reproducers are committed and self-checking in
[`scripts/probes/summation_capabilities.py`](https://github.com/openteams-ai/ppstats/blob/main/scripts/probes/summation_capabilities.py)
(probes `local_array_attribute` and `local_array_named_import`).

## Summary

A kernel cannot allocate a local array to hold intermediate values. Two
independent blockers close both available routes, so there is no workaround in
POST source.

| route | outcome |
| ----- | ------- |
| `np.zeros(64)` inside a kernel | `PP900` — attribute calls not lowered, and the name is not a lowered local array |
| `from numpy import zeros` (what the `PP900` hint advises) | `PP008` — raised inside numpy's own `__init__.py`; POST cannot ingest numpy at all |

Annotating the target as `buf: Array[Float64]` does not change either outcome.

## Reproducer 1 — attribute call

```python
from postyp import Array, Float64
from postpyc import guvectorize
import numpy as np


@guvectorize([], "(n)->()")
def s(a: Array[Float64], out: Array[Float64]) -> None:
    buf = np.zeros(64)
    acc: Float64 = 0.0
    for i in range(len(a)):
        buf[i % 64] += a[i]
    for j in range(64):
        acc += buf[j]
    out[0] = acc
```

```
8:10: PP900 attribute calls (`np.zeros(...)`) are not lowered by this compiler
      yet; import the function by name
10:12: PP900 subscripted name `buf` is not a lowered local array
12:19: PP900 subscripted name `buf` is not a lowered local array
```

## Reproducer 2 — following the hint

The first diagnostic advises importing the function by name. Doing so fails
earlier and for an unrelated reason:

```python
from numpy import zeros
```

```
numpy/__init__.py:90:0: PP008 relative imports are not allowed;
      use absolute imports
```

POST rejects numpy's own internal relative imports while ingesting the module,
so no name can be imported from it. The `PP900` hint is therefore unactionable
for numpy specifically.

## Why it matters

Local partial storage is what separates the implementable summation strategies
from the unimplementable ones. Without it, these are all out of reach:

- bottom-up (iterative) pairwise summation, which needs `O(n)` scratch;
- streaming binary-carry pairwise, which needs only ~64 partials but still needs
  an array;
- an explicit interval stack, the standard way to write divide-and-conquer
  without language recursion.

T2.4 was able to proceed only because **self-recursion does lower correctly**, so
recursive pairwise can keep its partials in scalar call frames. Had recursion
also been unavailable, no pairwise formulation would have been possible at any
`n`, and the slice would have been blocked outright rather than merely narrowed.

## Two distinct requests

These are worth separating, because they are not the same gap:

1. **Local array allocation at all** — the language/compiler capability. The
   POST spec describes owned arrays and RAII; the implementation status page
   lists local array allocation as spec'd but not yet lowered. This is the gap
   that blocks the strategies above.
2. **Stack placement of a fixed-size local array** — an optimization. The
   inspected compiler emits `malloc` rather than a C stack array. For a
   fixed-shape buffer inside a hot reduction, heap allocation per call would
   likely negate the benefit. Note that stack placement is not currently a
   promised POST interface, so this is a performance request rather than a
   correctness one.

A smaller, separable third item: the `PP900` diagnostic's suggested fix should
not point at a route that `PP008` forecloses for the module in question.

## Status

Filed as
[openteams-ai/postpython#51](https://github.com/openteams-ai/postpython/issues/51)
on 2026-07-29. The self-checking probes were verified in both required lanes:
released PyPI `postpyc 0.3.0` and reconciled current upstream `main` at
`13bcf303dac44a6f93c60d0d77acc900cf1f6335`.
