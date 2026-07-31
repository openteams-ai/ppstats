"""Mutation check for the T2.4 summation contracts.

Each mutation injects a plausible regression into ``ppstats/_descriptive.py``
and asserts that some named verification surface **fails**. A mutation that
survives every surface is a hole in the suite: the property it breaks is not
actually pinned, and a future change could reintroduce it silently.

This is a guard against vacuous tests, which is a different question from
whether the current implementation is correct. Passing tests prove much less
than tests that provably fail when they should.

Run: ``python scripts/mutation_check.py`` (add ``--surface`` to widen coverage).
Exit status is 0 only when every mutation is caught by the surfaces it is
declared to require.
"""

import argparse
import os
import shutil
import signal
import subprocess
import sys
import tempfile
from pathlib import Path

SOURCE = Path(__file__).resolve().parent.parent / "ppstats" / "_descriptive.py"

# Verification surfaces, cheapest first. Each is (name, argv).
SURFACES = {
    "default": [sys.executable, "-m", "pytest", "tests/", "-x", "-q"],
    "long": [sys.executable, "-m", "pytest", "tests/", "-m", "long_vector", "-x", "-q"],
    "report": [sys.executable, "scripts/summation_report.py", "--mode", "interpreted"],
    # Compiled path only: builds the extension in-fixture and asserts against
    # absolute hardcoded references, so it catches defects that regress
    # interpreted and native together (cross-mode agreement cannot).
    "native_pytest": [sys.executable, "-m", "pytest",
                      "tests/test_native_ext.py", "-x", "-q"],
    # Rebuilds the extension from the mutated source, so it catches regressions
    # in the compiled path rather than only the interpreted one. Much slower.
    "native": [sys.executable, "-c",
               "import subprocess,sys;"
               "sys.exit(subprocess.run([sys.executable,'scripts/build_ext.py'],"
               "capture_output=True).returncode or "
               "subprocess.run([sys.executable,'scripts/summation_report.py',"
               "'--mode','both'],capture_output=True).returncode)"],
}

_NAIVE_SUMSQ_BODY = """    acc: Float64 = 0.0
    for i in range(len(a)):
        d: Float64 = a[i] - m
        acc += d * d
    return acc"""

# Each entry: name, old text, new text, what property it breaks.
MUTATIONS = [
    (
        "mean_naive",
        "    return _neumaier_sum(a) / len(a)",
        """    acc: Float64 = 0.0
    for i in range(len(a)):
        acc += a[i]
    return acc / len(a)""",
        "_mean loses compensated summation (reverts to naive O(n*eps) growth)",
    ),
    (
        "sumsq_naive",
        "    return _sumsq_pairwise(a, m, 0, len(a))",
        _NAIVE_SUMSQ_BODY,
        "_sumsq loses pairwise blocking (reverts to naive)",
    ),
    (
        "drop_nonfinite_guard",
        """    if not isfinite(s):
        return s
    return s + c""",
        "    return s + c",
        "Neumaier non-finite guard removed: sum([1.0, inf]) becomes NaN, "
        "breaking the T2.2 infinity pins",
    ),
    (
        "drop_correction",
        """    if not isfinite(s):
        return s
    return s + c""",
        """    if not isfinite(s):
        return s
    return s""",
        "Neumaier correction term discarded: silently equivalent to naive",
    ),
    (
        "swap_compensation_branch",
        "        if fabs(s) >= fabs(x):",
        "        if fabs(s) < fabs(x):",
        "Neumaier magnitude test inverted: compensation computed on the "
        "wrong operand ordering",
    ),
    # NOTE: simply deleting the ``order == 2`` branch is an *equivalent
    # mutant*, not a regression — control falls through to ``order > 0``, and
    # ``_sumpow_pairwise(a, m, 2, ...)`` is bit-identical to ``_sumsq`` at every
    # length tested (verified to 1e6). The real regression Opus found is order 2
    # reverting to its own *naive* accumulator, which is what this injects.
    (
        "moment2_naive_accumulator",
        """    if order == 2:
        out[0] = _sumsq(a, m) / len(a)
        return""",
        """    if order == 2:
        acc2: Float64 = 0.0
        for i in range(len(a)):
            d2: Float64 = a[i] - m
            acc2 += d2 * d2
        out[0] = acc2 / len(a)
        return""",
        "moment(a, 2) reverts to a naive accumulator, reintroducing the "
        "1.11e-11 variance/moment divergence beyond the published 1e-12",
    ),
    (
        "sumpow_naive",
        """    if hi - lo <= _SUMSQ_PAIRWISE_CUTOFF:
        acc: Float64 = 0.0
        for i in range(lo, hi):
            d: Float64 = a[i] - m
            p: Float64 = 1.0
            for _ in range(order):
                p *= d
            acc += p
        return acc""",
        """    if True:
        acc: Float64 = 0.0
        for i in range(lo, hi):
            d: Float64 = a[i] - m
            p: Float64 = 1.0
            for _ in range(order):
                p *= d
            acc += p
        return acc""",
        "higher-moment power sums lose pairwise blocking (skew/kurtosis/"
        "moment orders 3+ revert to naive)",
    ),
    (
        "cutoff_degenerate",
        "_SUMSQ_PAIRWISE_CUTOFF = 128",
        "_SUMSQ_PAIRWISE_CUTOFF = 1_000_000_000",
        "pairwise cutoff raised past any test length: every pairwise sum "
        "silently degenerates to a single naive leaf",
    ),
]
MUTATION_NAMES = tuple(name for name, *_rest in MUTATIONS)


def run(argv: list[str]) -> bool:
    """True when the command succeeds (exit 0)."""
    proc = subprocess.run(
        argv,
        cwd=SOURCE.parent.parent,
        capture_output=True,
        text=True,
    )
    return proc.returncode == 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--surface",
        action="append",
        choices=sorted(SURFACES),
        help="Verification surfaces to try, cheapest first. "
        "Defaults to the default pytest run only.",
    )
    parser.add_argument(
        "--mutation",
        action="append",
        choices=MUTATION_NAMES,
        help="Run only named mutation(s); useful when a slow native surface "
        "must be split into independently restoring batches.",
    )
    args = parser.parse_args()
    surfaces = args.surface or ["default"]
    mutations = [
        mutation for mutation in MUTATIONS
        if args.mutation is None or mutation[0] in args.mutation
    ]

    original = SOURCE.read_text()
    original_stat = SOURCE.stat()
    backup = Path(tempfile.mkdtemp(prefix="mutcheck-")) / "_descriptive.py"
    backup.write_text(original)

    # This harness overwrites a tracked source file, so restoration cannot rely
    # on `finally` alone: default SIGTERM tears the interpreter down without
    # unwinding, which is exactly how CI cancels a job, and would leave the
    # working tree mutated.  Convert the signals we can catch into ordinary
    # exceptions so the existing restore path runs.  SIGKILL remains unhandleable.
    def _terminate(signum: int, _frame: object) -> None:
        raise KeyboardInterrupt(f"terminated by signal {signum}")

    for _signum in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(_signum, _terminate)

    survivors = []
    try:
        for name, old, new, breaks in mutations:
            if old not in original:
                print(f"  {name:26s} SKIPPED  anchor text not found — "
                      f"mutation is stale and must be updated")
                survivors.append((name, "stale anchor"))
                continue
            if original.count(old) != 1:
                print(f"  {name:26s} SKIPPED  anchor matches "
                      f"{original.count(old)} sites, need exactly 1")
                survivors.append((name, "ambiguous anchor"))
                continue

            SOURCE.write_text(original.replace(old, new, 1))
            caught_by = None
            for surface in surfaces:
                if not run(SURFACES[surface]):
                    caught_by = surface
                    break

            if caught_by:
                print(f"  {name:26s} CAUGHT   by {caught_by}")
            else:
                print(f"  {name:26s} SURVIVED *** hole in the suite ***")
                survivors.append((name, breaks))
            print(f"      breaks: {breaks}")
    finally:
        shutil.copyfile(backup, SOURCE)
        # Restore the original mtime as well as the content.  Copying alone
        # leaves the file newer than any built extension, which trips the
        # native-staleness guard in every report that follows and makes them
        # exit nonzero for a source that never actually changed.
        os.utime(SOURCE, ns=(original_stat.st_atime_ns, original_stat.st_mtime_ns))

    restored = SOURCE.read_text() == original
    if not restored:
        print("\nFATAL: source was not restored cleanly; check git status")
        return 2

    if survivors:
        print(f"\n{len(survivors)} mutation(s) not caught by {surfaces}:")
        for name, breaks in survivors:
            print(f"  {name}: {breaks}")
        return 1

    print(f"\nAll {len(mutations)} mutations caught by {surfaces}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
