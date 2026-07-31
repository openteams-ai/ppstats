"""Continuous probability distributions — ppstats._distributions.

Public API
----------
Each family exposes ``<name>_pdf(x, loc, scale)``,
``<name>_cdf(x, loc, scale)``, and ``<name>_ppf(q, loc, scale)`` for normal,
logistic, exponential, uniform, Laplace, and Cauchy distributions.  They are
scalar ``@vectorize`` kernels, so values, locations, and scales broadcast.

Algorithms and accuracy
-----------------------
Normal CDF/PPF delegate to ``ppspecial.ndtr`` / ``ppspecial.ndtri`` and
logistic CDF/PPF to ``ppspecial.expit`` / ``ppspecial.logit``.  This is
ppstats' first cross-package POST dependency.  The normal CDF inherits
ppspecial's erfc approximation (<1.2e-7 absolute error); normal CDF/PPF are
tested against absolute envelopes on the reference cases.  Central
``norm_ppf`` cases use roughly 2.5e-7 times ``scale`` — including its zero
crossing, where relative error is unbounded — but ppspecial 0.1.2 has a
separate valid-tail accuracy defect tracked as ppspecial#11 and returns a
sentinel for sufficiently tiny probabilities.  The exhaustive registry tags
those sampled violations instead of treating the central envelope as a
domain-wide guarantee.  All PDFs and the remaining CDF/PPF formulas use direct
libm identities and match scipy 1.18.0 references to 1e-12 relative on the
test grid.

Domain conventions
------------------
``scale`` must be positive and PPF probabilities must lie in ``[0, 1]``.
NaN inputs propagate, including through PPF endpoint branches. Invalid finite
scales and finite out-of-range probabilities remain pinned compatibility debt:
postpython#36 prevents compiling a source-level NaN result for those finite
inputs. Infinite PPF probabilities are distinguishable without a NaN literal
and return ``q - q`` before the finite endpoint policy. Until #36 is resolved,
unbounded valid PPF endpoints use finite sentinels of magnitude ``1e308``,
matching ppspecial's current convention. Uniform endpoints remain finite by
definition.
"""

from postyp import f64
from postpyc import vectorize
from postpyc.math import PI, atan, exp, expm1, fabs, isinf, isnan, log, log1p, tan

# Import from ppspecial._stats rather than the package root: ppspecial's
# __init__ swaps in native ufuncs when ppspecial_native is installed, while
# both interpreted execution and the POST compiler need the kernel source.
from ppspecial._stats import expit, logit, ndtr, ndtri


__all__ = [
    "norm_pdf", "norm_cdf", "norm_ppf",
    "logistic_pdf", "logistic_cdf", "logistic_ppf",
    "expon_pdf", "expon_cdf", "expon_ppf",
    "uniform_pdf", "uniform_cdf", "uniform_ppf",
    "laplace_pdf", "laplace_cdf", "laplace_ppf",
    "cauchy_pdf", "cauchy_cdf", "cauchy_ppf",
]


def _unbounded_endpoint(q: f64) -> f64:
    """Sentinel PPF value at q <= 0 / q >= 1 for unbounded-support families.

    ±1e308 stands in for -inf/+inf until postpython#36 lets kernels lower
    IEEE infinity constants; when it lands, this is the one place to fix.
    """
    if q <= 0.0:
        return -1.0e308
    return 1.0e308


@vectorize
def norm_pdf(x: f64, loc: f64, scale: f64) -> f64:
    """Normal probability density with explicit location and scale."""
    if isnan(x):
        return x
    if isnan(loc):
        return loc
    if isnan(scale):
        return scale
    z: f64 = (x - loc) / scale
    inv_sqrt_2pi: f64 = 0.3989422804014327
    return inv_sqrt_2pi * exp(-0.5 * z * z) / scale


@vectorize
def norm_cdf(x: f64, loc: f64, scale: f64) -> f64:
    """Normal cumulative distribution via ppspecial.ndtr."""
    if isnan(x):
        return x
    if isnan(loc):
        return loc
    if isnan(scale):
        return scale
    return ndtr((x - loc) / scale)


@vectorize
def norm_ppf(q: f64, loc: f64, scale: f64) -> f64:
    """Normal percent-point function via ppspecial.ndtri."""
    if isnan(q):
        return q
    if isnan(loc):
        return loc
    if isnan(scale):
        return scale
    # Unlike finite invalid probabilities, infinity can manufacture NaN
    # without a NaN literal.  Keep that fixable special case separate from
    # the #36-pinned finite q endpoint policy below.
    if isinf(q):
        return q - q
    if q <= 0.0 or q >= 1.0:
        return _unbounded_endpoint(q)
    return loc + scale * ndtri(q)


@vectorize
def logistic_pdf(x: f64, loc: f64, scale: f64) -> f64:
    """Logistic probability density with explicit location and scale."""
    if isnan(x):
        return x
    if isnan(loc):
        return loc
    if isnan(scale):
        return scale
    z: f64 = (x - loc) / scale
    return expit(z) * expit(-z) / scale


@vectorize
def logistic_cdf(x: f64, loc: f64, scale: f64) -> f64:
    """Logistic cumulative distribution via ppspecial.expit."""
    if isnan(x):
        return x
    if isnan(loc):
        return loc
    if isnan(scale):
        return scale
    return expit((x - loc) / scale)


@vectorize
def logistic_ppf(q: f64, loc: f64, scale: f64) -> f64:
    """Logistic percent-point function via ppspecial.logit."""
    if isnan(q):
        return q
    if isnan(loc):
        return loc
    if isnan(scale):
        return scale
    if isinf(q):
        return q - q
    if q <= 0.0 or q >= 1.0:
        return _unbounded_endpoint(q)
    return loc + scale * logit(q)


@vectorize
def expon_pdf(x: f64, loc: f64, scale: f64) -> f64:
    """Exponential probability density on ``x >= loc``."""
    if isnan(x):
        return x
    if isnan(loc):
        return loc
    if isnan(scale):
        return scale
    # Support belongs to the standardized coordinate.  For example,
    # (-1e-300 - 0) / 1e300 rounds to -0.0, which scipy treats as in support.
    z: f64 = (x - loc) / scale
    if isnan(z):
        return z
    if z < 0.0:
        return 0.0
    return exp(-z) / scale


@vectorize
def expon_cdf(x: f64, loc: f64, scale: f64) -> f64:
    """Exponential cumulative distribution on ``x >= loc``."""
    if isnan(x):
        return x
    if isnan(loc):
        return loc
    if isnan(scale):
        return scale
    z: f64 = (x - loc) / scale
    if isnan(z):
        return z
    if z <= 0.0:
        return 0.0
    return -expm1(-z)


@vectorize
def expon_ppf(q: f64, loc: f64, scale: f64) -> f64:
    """Exponential percent-point function."""
    if isnan(q):
        return q
    if isnan(loc):
        return loc
    if isnan(scale):
        return scale
    if isinf(q):
        return q - q
    if q <= 0.0:
        # `loc + scale * 0.0`, not a bare `loc`: the support's lower endpoint
        # must carry scale, so a negative-zero loc yields +0.0 as SciPy does.
        return loc + scale * 0.0
    if q >= 1.0:
        return _unbounded_endpoint(q)
    return loc - scale * log1p(-q)


@vectorize
def uniform_pdf(x: f64, loc: f64, scale: f64) -> f64:
    """Uniform probability density on ``loc <= x <= loc + scale``."""
    if isnan(x):
        return x
    if isnan(loc):
        return loc
    if isnan(scale):
        return scale
    # Standardize first (as scipy does): a support test written directly on
    # x compares False for NaN in any argument and would fall through to the
    # in-support density instead of propagating NaN.
    z: f64 = (x - loc) / scale
    if isnan(z):
        return z
    if z < 0.0 or z > 1.0:
        return 0.0
    return 1.0 / scale


@vectorize
def uniform_cdf(x: f64, loc: f64, scale: f64) -> f64:
    """Uniform cumulative distribution."""
    if isnan(x):
        return x
    if isnan(loc):
        return loc
    if isnan(scale):
        return scale
    if x <= loc:
        return 0.0
    if x >= loc + scale:
        return 1.0
    return (x - loc) / scale


@vectorize
def uniform_ppf(q: f64, loc: f64, scale: f64) -> f64:
    """Uniform percent-point function."""
    if isnan(q):
        return q
    if isnan(loc):
        return loc
    if isnan(scale):
        return scale
    if isinf(q):
        return q - q
    if q <= 0.0:
        return loc + scale * 0.0
    if q >= 1.0:
        return loc + scale
    return loc + scale * q


@vectorize
def laplace_pdf(x: f64, loc: f64, scale: f64) -> f64:
    """Laplace probability density with explicit location and scale."""
    if isnan(x):
        return x
    if isnan(loc):
        return loc
    if isnan(scale):
        return scale
    return 0.5 * exp(-fabs((x - loc) / scale)) / scale


@vectorize
def laplace_cdf(x: f64, loc: f64, scale: f64) -> f64:
    """Laplace cumulative distribution."""
    if isnan(x):
        return x
    if isnan(loc):
        return loc
    if isnan(scale):
        return scale
    z: f64 = (x - loc) / scale
    if z < 0.0:
        return 0.5 * exp(z)
    return 1.0 - 0.5 * exp(-z)


@vectorize
def laplace_ppf(q: f64, loc: f64, scale: f64) -> f64:
    """Laplace percent-point function."""
    if isnan(q):
        return q
    if isnan(loc):
        return loc
    if isnan(scale):
        return scale
    if isinf(q):
        return q - q
    if q <= 0.0 or q >= 1.0:
        return _unbounded_endpoint(q)
    # `q <= 0.5`, matching SciPy's branch boundary: routing the median through
    # the subtracting branch computes loc - scale * 0.0, which keeps a negative
    # zero loc negative where SciPy returns +0.0.
    if q <= 0.5:
        return loc + scale * log(2.0 * q)
    return loc - scale * log(2.0 * (1.0 - q))


@vectorize
def cauchy_pdf(x: f64, loc: f64, scale: f64) -> f64:
    """Cauchy probability density with explicit location and scale."""
    if isnan(x):
        return x
    if isnan(loc):
        return loc
    if isnan(scale):
        return scale
    z: f64 = (x - loc) / scale
    return 1.0 / (PI * scale * (1.0 + z * z))


@vectorize
def cauchy_cdf(x: f64, loc: f64, scale: f64) -> f64:
    """Cauchy cumulative distribution."""
    if isnan(x):
        return x
    if isnan(loc):
        return loc
    if isnan(scale):
        return scale
    z: f64 = (x - loc) / scale
    if z < -1.0:
        # 0.5 + atan(z) / pi cancels in the left tail.  The reciprocal
        # identity has the same mathematical value without that subtraction.
        return atan(-1.0 / z) / PI
    if z > 1.0:
        # Keep the opposite branch symmetric and avoid forming atan(z) close
        # to pi/2 before the final CDF subtraction.
        return 1.0 - atan(1.0 / z) / PI
    return 0.5 + atan(z) / PI


@vectorize
def cauchy_ppf(q: f64, loc: f64, scale: f64) -> f64:
    """Cauchy percent-point function."""
    if isnan(q):
        return q
    if isnan(loc):
        return loc
    if isnan(scale):
        return scale
    if isinf(q):
        return q - q
    if q <= 0.0 or q >= 1.0:
        return _unbounded_endpoint(q)
    if q < 0.5:
        # q - 0.5 rounds tiny q away entirely; the reciprocal-tail identity
        # keeps them and lowers to ordinary POST libm.  Near q = 0.5 it instead
        # reproduces SciPy's own error in forming an argument close to pi/2, so
        # this trades true-value accuracy there for SciPy agreement, which is
        # what a compatibility package owes its callers.
        return loc + scale * (-1.0 / tan(PI * q))
    if q > 0.5:
        return loc + scale * (1.0 / tan(PI * (1.0 - q)))
    # Not a bare `loc`: the median must still carry scale through, so that a
    # negative-zero loc yields +0.0 as SciPy does, and a non-finite scale
    # propagates NaN instead of being silently dropped.
    return loc + scale * 0.0
