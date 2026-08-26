#!/usr/bin/env python
"""Pin the numpy-free execution boundary of the default environment.

docs/issues/postpyc-nonumpy-gufunc-fallback.md describes this in prose:
without numpy, postpyc's fallback calls a gufunc kernel without its output
buffer, so the descriptive reductions raise while the scalar distribution
kernels keep working. Prose does not fail when the boundary moves.

This runs in the *default* pixi environment, which deliberately has no
numpy, and asserts both halves of that boundary. When the upstream fallback
is fixed, this task fails and the docs get updated on purpose.
"""

from __future__ import annotations

import math
import sys


def main() -> int:
    try:
        import numpy  # noqa: F401
    except ImportError:
        pass
    else:
        print(
            "test-no-numpy must run in the numpy-free default environment; "
            "run it as `pixi run test-no-numpy`",
            file=sys.stderr,
        )
        return 1

    from ppstats._descriptive import mean
    from ppstats._distributions import norm_pdf

    # Scalar kernels need no array protocol and must work unchanged.
    # scipy.stats.norm.pdf(0.0, loc=0.0, scale=1.0)
    got = norm_pdf(0.0, 0.0, 1.0)
    assert math.isclose(got, 0.3989422804014327, rel_tol=1e-12), got

    # Reduction gufuncs lose their `out` parameter in the fallback path.
    try:
        mean([1.0, 2.0])
    except TypeError as exc:
        assert "out" in str(exc), f"expected the missing-out TypeError, got: {exc}"
    else:
        print(
            "test-no-numpy: the gufunc ran without numpy — postpyc's fallback "
            "appears fixed; update docs/issues/postpyc-nonumpy-gufunc-fallback.md",
            file=sys.stderr,
        )
        return 1

    print("no-numpy boundary: scalar distribution kernels work; reduction gufuncs raise TypeError")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
