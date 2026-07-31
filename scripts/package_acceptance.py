#!/usr/bin/env python3
"""Acceptance checks for the published pure-Python ``ppstats`` artifacts.

This is deliberately separate from the native compiler validation.  It builds
the project with PyPA ``build``, then verifies that a normal installation is a
source-only Python package.  The two fresh-environment smoke tests install the
wheel and sdist independently so an accidental dependency on this checkout,
or an accidental native build hook, cannot hide behind an editable install.

The archive-inspection functions use only the standard library.  Their unit
tests therefore remain useful on offline builders.  An ordinary full run needs
network access every time: pip uses ``--no-cache-dir``, the build is isolated,
and ppspecial is a direct Git dependency.
"""

from __future__ import annotations

import argparse
from collections import Counter
from email.parser import Parser
from email.policy import compat32
import json
import os
import re
import shutil
import stat
import subprocess
import sys
import tarfile
import tempfile
import tomllib
import venv
import zipfile
from dataclasses import dataclass
from pathlib import Path
from pathlib import PurePosixPath, PureWindowsPath
from typing import Iterable, Sequence


PROJECT_NAME = "ppstats"
PUBLIC_EXPORTS = (
    "mean", "variance", "gmean", "hmean", "moment", "skew", "kurtosis",
    "sem", "zscore",
    "norm_pdf", "norm_cdf", "norm_ppf",
    "logistic_pdf", "logistic_cdf", "logistic_ppf",
    "expon_pdf", "expon_cdf", "expon_ppf",
    "uniform_pdf", "uniform_cdf", "uniform_ppf",
    "laplace_pdf", "laplace_cdf", "laplace_ppf",
    "cauchy_pdf", "cauchy_cdf", "cauchy_ppf",
    "pearsonr_statistic",
)
PACKAGE_FILES = frozenset(
    {
        "ppstats/__init__.py",
        "ppstats/_descriptive.py",
        "ppstats/_distributions.py",
        "ppstats/_correlation.py",
    }
)
REQUIRED_DIST_INFO_FILES = frozenset({"METADATA", "WHEEL", "RECORD"})
NATIVE_SUFFIXES = (
    ".so", ".pyd", ".dll", ".dylib", ".a", ".lib", ".o", ".obj",
)
GENERATED_PATH_PARTS = frozenset({"__pycache__", "build", "dist"})
SDIST_ROOT_FILES = frozenset(
    {
        "PKG-INFO",
        "README.md",
        "ROADMAP.md",
        "pyproject.toml",
        ".gitignore",
    }
)
# Repository-local review guidance is deliberately not published payload.  It
# is named explicitly so its reappearance fails with that reason rather than
# as an anonymous unexpected-member diagnostic.
SDIST_EXCLUDED_ROOT_FILES = frozenset({"CLAUDE.md"})
SDIST_SOURCE_PREFIXES = ("ppstats/", "tests/", "scripts/", "docs/")


class PackagingError(RuntimeError):
    """A distribution artifact violates the source-only package contract."""


@dataclass(frozen=True)
class CommandFailure:
    """Details retained so subprocess errors name the failed acceptance stage."""

    description: str
    command: Sequence[str]
    output: str

    def message(self) -> str:
        rendered = " ".join(self.command)
        return f"{self.description} failed: {rendered}\n{self.output.strip()}"


def _fail(message: str) -> None:
    raise PackagingError(message)


def _is_native_or_generated(path: str) -> bool:
    lowered = path.lower()
    parts = tuple(part for part in lowered.split("/") if part)
    return (
        any(part in GENERATED_PATH_PARTS for part in parts)
        or any(part.endswith(".egg-info") for part in parts)
        or lowered.endswith(".pyc")
        or lowered.endswith(NATIVE_SUFFIXES)
        or any(part == "ppstats_native" or part.startswith("ppstats_native.") for part in parts)
    )


def _assert_safe_member_names(names: Iterable[str], artifact: Path) -> tuple[str, ...]:
    normalized = tuple(name.rstrip("/") for name in names if name.rstrip("/"))
    unsafe = [
        name for name in normalized
        if (
            PurePosixPath(name).is_absolute()
            or PureWindowsPath(name).is_absolute()
            or ".." in PurePosixPath(name).parts
            or "\\" in name
            or "\0" in name
        )
    ]
    if unsafe:
        _fail(f"{artifact}: archive contains unsafe member paths: {unsafe}")
    return normalized


def _assert_unique_member_names(names: Iterable[str], artifact: Path) -> None:
    duplicates = sorted(
        name for name, count in Counter(names).items() if count > 1
    )
    if duplicates:
        _fail(f"{artifact}: archive contains duplicate member names: {duplicates}")


def _dist_info_prefix(names: Iterable[str], artifact: Path) -> str:
    prefixes = {
        name.split("/", 1)[0]
        for name in names
        if ".dist-info/" in name and name.count("/") >= 1
    }
    if len(prefixes) != 1:
        _fail(
            f"{artifact}: expected exactly one .dist-info directory, found "
            f"{sorted(prefixes) or 'none'}"
        )
    prefix = prefixes.pop()
    if not prefix.startswith("ppstats-") or not prefix.endswith(".dist-info"):
        _fail(f"{artifact}: unexpected metadata directory {prefix!r}")
    return prefix


def _contains_hatch_build_hooks(value: object) -> bool:
    if not isinstance(value, dict):
        return False
    if "hooks" in value:
        return True
    return any(_contains_hatch_build_hooks(child) for child in value.values())


def _assert_hatchling_build_config(pyproject: str, artifact: Path) -> None:
    try:
        configuration = tomllib.loads(pyproject)
    except tomllib.TOMLDecodeError as exc:
        _fail(f"{artifact}: pyproject.toml is invalid TOML: {exc}")

    build_system = configuration.get("build-system")
    if (
        not isinstance(build_system, dict)
        or build_system.get("build-backend") != "hatchling.build"
    ):
        _fail(
            f"{artifact}: expected Hatchling build backend "
            "(`build-backend = \"hatchling.build\")"
        )
    # Declaring the Hatchling backend is not enough: PEP 517 `backend-path`
    # prepends in-tree directories to sys.path when importing the backend, so a
    # local `hatchling/build.py` shadows the real one and executes at build time
    # while this check still reports the backend as Hatchling.
    if build_system.get("backend-path") is not None:
        _fail(
            f"{artifact}: build-system.backend-path is forbidden; it can shadow "
            "Hatchling with an in-tree backend"
        )

    tool = configuration.get("tool", {})
    hatch = tool.get("hatch", {}) if isinstance(tool, dict) else {}
    build = hatch.get("build", {}) if isinstance(hatch, dict) else {}
    if _contains_hatch_build_hooks(build):
        _fail(
            f"{artifact}: Hatch build hooks are forbidden for the source-only distribution"
        )


def _assert_wheel_metadata(wheel_metadata: str, artifact: Path) -> None:
    metadata = Parser(policy=compat32).parsestr(wheel_metadata)
    purelib_values = metadata.get_all("Root-Is-Purelib", [])
    if purelib_values != ["true"]:
        _fail(
            f"{artifact}: WHEEL metadata must declare exactly "
            "Root-Is-Purelib: true"
        )
    tag_values = metadata.get_all("Tag", [])
    if tag_values != ["py3-none-any"]:
        _fail(
            f"{artifact}: WHEEL metadata must declare exactly Tag: py3-none-any"
        )


def _read_member(archive: zipfile.ZipFile, member: str, artifact: Path) -> str:
    try:
        return archive.read(member).decode("utf-8")
    except UnicodeDecodeError as exc:
        _fail(f"{artifact}: {member} is not valid UTF-8: {exc}")


def _assert_core_metadata(metadata_text: str, artifact: Path) -> None:
    metadata = Parser(policy=compat32).parsestr(metadata_text)
    names = metadata.get_all("Name", [])
    if names != [PROJECT_NAME]:
        _fail(
            f"{artifact}: METADATA must declare exactly Name: {PROJECT_NAME}, "
            f"found {names}"
        )
    versions = metadata.get_all("Version", [])
    if len(versions) != 1 or not versions[0].strip():
        _fail(
            f"{artifact}: METADATA must declare exactly one non-empty Version, "
            f"found {versions}"
        )


def validate_wheel(wheel: Path) -> None:
    """Assert that *wheel* is the intended universal, pure-Python wheel."""
    if not wheel.is_file():
        _fail(f"wheel not found: {wheel}")
    if not wheel.name.endswith("-py3-none-any.whl"):
        _fail(f"{wheel}: expected a universal py3-none-any wheel filename")

    with zipfile.ZipFile(wheel) as archive:
        names = _assert_safe_member_names(archive.namelist(), wheel)
        _assert_unique_member_names(names, wheel)
        # Zip stores the POSIX mode in the high half of external_attr, so a
        # member can claim to be a symlink while carrying a path this validator
        # otherwise expects.  The sdist path already rejects non-regular members;
        # without the same check here a symlinked `ppstats/*.py` satisfies the
        # exact package-payload comparison below.  Writers that never set a
        # POSIX mode (e.g. bare `ZipFile.writestr`) leave the S_IFMT bits at
        # zero, which is "unspecified", not "irregular" -- only members that
        # positively claim a non-regular file type are rejected.
        irregular = [
            info.filename for info in archive.infolist()
            if stat.S_IFMT(info.external_attr >> 16)
            and not stat.S_ISREG(info.external_attr >> 16)
            and not info.is_dir()
        ]
        if irregular:
            _fail(f"{wheel}: wheel contains non-regular members: {irregular}")
        forbidden = [name for name in names if _is_native_or_generated(name)]
        if forbidden:
            _fail(f"{wheel}: wheel contains native or generated files: {forbidden}")

        package_files = {name for name in names if name.startswith("ppstats/")}
        if package_files != PACKAGE_FILES:
            _fail(
                f"{wheel}: package payload must be exactly {sorted(PACKAGE_FILES)}, "
                f"found {sorted(package_files)}"
            )

        dist_info = _dist_info_prefix(names, wheel)
        unexpected = [
            name for name in names
            if name not in PACKAGE_FILES and not name.startswith(f"{dist_info}/")
        ]
        if unexpected:
            _fail(f"{wheel}: unexpected non-package payload: {unexpected}")

        metadata_files = {
            name.removeprefix(f"{dist_info}/")
            for name in names
            if name.startswith(f"{dist_info}/")
        }
        missing_metadata = REQUIRED_DIST_INFO_FILES - metadata_files
        if missing_metadata:
            _fail(f"{wheel}: metadata is missing {sorted(missing_metadata)}")

        # Presence is not enough.  METADATA and RECORD were previously only
        # checked to exist, so a wheel could omit its version or list a payload
        # it does not contain -- including a native module that would then be
        # installed by name without ever appearing in the archive.
        _assert_core_metadata(
            _read_member(archive, f"{dist_info}/METADATA", wheel), wheel
        )
        recorded = {
            row.split(",", 1)[0]
            for row in _read_member(
                archive, f"{dist_info}/RECORD", wheel
            ).splitlines()
            if row.strip()
        }
        phantom = sorted(recorded - set(names))
        if phantom:
            _fail(f"{wheel}: RECORD lists members absent from the archive: {phantom}")
        unrecorded = sorted(set(names) - recorded - {f"{dist_info}/RECORD"})
        if unrecorded:
            _fail(f"{wheel}: archive members absent from RECORD: {unrecorded}")

        wheel_metadata = _read_member(archive, f"{dist_info}/WHEEL", wheel)
        _assert_wheel_metadata(wheel_metadata, wheel)


def _expected_sdist_sources(project_root: Path) -> set[str]:
    """Return every file the explicit Hatch sdist include list promises.

    Deliberately not filtered by suffix.  Restricting this to ``.py``/``.md``
    turns the payload comparison into a partial one, and anything else under the
    included directories then becomes invisible to every check in this module --
    a compiled object named ``kernel.so.1`` or with no suffix at all would ship
    unchallenged, because the suffix denylist misses it and the drift comparison
    never sees it.  An exact inventory is the only form that closes that class.
    """
    expected: set[str] = set()
    for directory in ("ppstats", "tests", "scripts", "docs"):
        source_dir = project_root / directory
        if not source_dir.is_dir():
            continue
        expected.update(
            path.relative_to(project_root).as_posix()
            for path in source_dir.rglob("*")
            if path.is_file() and not _is_native_or_generated(
                path.relative_to(project_root).as_posix()
            )
        )
    return expected


def validate_sdist(sdist: Path, project_root: Path | None = None) -> None:
    """Assert that *sdist* contains source payload but no generated binaries."""
    if not sdist.is_file():
        _fail(f"sdist not found: {sdist}")
    if not sdist.name.endswith(".tar.gz"):
        _fail(f"{sdist}: expected a .tar.gz source distribution")

    with tarfile.open(sdist, "r:gz") as archive:
        members = archive.getmembers()
        all_names = _assert_safe_member_names(
            (member.name for member in members), sdist
        )
        _assert_unique_member_names(all_names, sdist)
        unsupported_members = [
            member.name for member in members if not member.isfile() and not member.isdir()
        ]
        if unsupported_members:
            _fail(f"{sdist}: source archive contains non-file members: {unsupported_members}")
        names = _assert_safe_member_names(
            (member.name for member in members if member.isfile()), sdist
        )
        roots = {name.split("/", 1)[0] for name in names}
        if len(roots) != 1:
            _fail(f"{sdist}: source archive must have one top-level directory, found {sorted(roots)}")
        root = roots.pop()
        if not root.startswith("ppstats-"):
            _fail(f"{sdist}: unexpected source archive root {root!r}")

        payload = {
            name.removeprefix(f"{root}/")
            for name in names
            if name.startswith(f"{root}/") and name != root
        }
        forbidden = [name for name in payload if _is_native_or_generated(name)]
        if forbidden:
            _fail(f"{sdist}: source archive contains native or generated files: {forbidden}")

        excluded = sorted(payload & SDIST_EXCLUDED_ROOT_FILES)
        if excluded:
            _fail(
                f"{sdist}: source archive publishes repository-local review "
                f"guidance: {excluded}"
            )
        invalid = [
            name for name in payload
            if name not in SDIST_ROOT_FILES
            and not any(name.startswith(prefix) for prefix in SDIST_SOURCE_PREFIXES)
        ]
        if invalid:
            _fail(f"{sdist}: unexpected payload outside source/test/script/docs: {invalid}")
        missing_roots = {
            "PKG-INFO", "README.md", "pyproject.toml",
        } - payload
        if missing_roots:
            _fail(f"{sdist}: missing required root files: {sorted(missing_roots)}")
        missing_package = PACKAGE_FILES - payload
        if missing_package:
            _fail(f"{sdist}: missing package source: {sorted(missing_package)}")
        for prefix in SDIST_SOURCE_PREFIXES[1:]:
            if not any(name.startswith(prefix) for name in payload):
                _fail(f"{sdist}: missing intended {prefix.rstrip('/')} payload")

        pyproject_member = archive.extractfile(f"{root}/pyproject.toml")
        if pyproject_member is None:
            _fail(f"{sdist}: cannot read pyproject.toml")
        try:
            pyproject = pyproject_member.read().decode("utf-8")
        except UnicodeDecodeError as exc:
            _fail(f"{sdist}: pyproject.toml is not valid UTF-8: {exc}")
        _assert_hatchling_build_config(pyproject, sdist)

    if project_root is not None:
        expected = _expected_sdist_sources(project_root)
        actual = {
            name
            for name in payload
            if any(name.startswith(prefix) for prefix in SDIST_SOURCE_PREFIXES)
        }
        missing = expected - actual
        unexpected = actual - expected
        if missing or unexpected:
            _fail(
                f"{sdist}: sdist source payload differs from the checkout; "
                f"missing={sorted(missing)}, unexpected={sorted(unexpected)}"
            )


def _run(command: Sequence[str], *, description: str, cwd: Path, env: dict[str, str] | None = None) -> str:
    completed = subprocess.run(
        list(command),
        cwd=cwd,
        env=env,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
    )
    if completed.returncode:
        raise PackagingError(CommandFailure(description, command, completed.stdout).message())
    return completed.stdout


def _python_in(venv_dir: Path) -> Path:
    return venv_dir / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def _native_files(root: Path) -> set[Path]:
    """Find native payloads attributable to ppstats, not dependencies such as NumPy."""
    native: set[Path] = set()
    for path in root.rglob("*"):
        if not path.is_file():
            continue
        relative = path.relative_to(root)
        lowered_parts = tuple(part.lower() for part in relative.parts)
        ppstats_owned = any(
            part == "ppstats"
            or part == "ppstats_native"
            or (
                part.startswith("ppstats-")
                and part.endswith((".data", ".dist-info", ".egg-info"))
            )
            for part in lowered_parts
        )
        named_native_module = path.name.lower().startswith("ppstats_native")
        if named_native_module or (
            ppstats_owned and path.suffix.lower() in NATIVE_SUFFIXES
        ):
            native.add(relative)
    return native


def _artifact_requirement(artifact: Path) -> str:
    """Return pip's portable PEP 508 spelling for the runtime NumPy extra."""
    return f"ppstats[numpy] @ {artifact.resolve().as_uri()}"


def _sanitized_environment() -> dict[str, str]:
    """Preserve the host process environment except Python environment leakage."""
    excluded = {"PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV"}
    return {
        key: value
        for key, value in os.environ.items()
        # PIP_* is dropped wholesale: PIP_TARGET, PIP_PREFIX, PIP_INDEX_URL,
        # PIP_FIND_LINKS and PIP_CONSTRAINT can each redirect or re-source the
        # install this function exists to isolate, so an inherited one would
        # quietly invalidate the fresh-environment guarantee.
        if key.upper() not in excluded and not key.upper().startswith("PIP_")
    }


def _assert_install_report(report_path: Path, *, label: str) -> None:
    try:
        report = json.loads(report_path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        _fail(f"fresh {label} installation did not produce pip's JSON report")
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        _fail(f"fresh {label} installation produced an unreadable pip report: {exc}")

    installations = report.get("install") if isinstance(report, dict) else None
    if not isinstance(installations, list):
        _fail(f"fresh {label} installation produced an invalid pip report")
    installed_names: set[str] = set()
    for entry in installations:
        metadata = entry.get("metadata") if isinstance(entry, dict) else None
        name = metadata.get("name") if isinstance(metadata, dict) else None
        if isinstance(name, str):
            installed_names.add(re.sub(r"[-_.]+", "-", name).lower())
    if "ppstats-native" in installed_names:
        _fail(
            f"fresh {label} installation unexpectedly installed "
            "the ppstats-native distribution"
        )
    # The requirement asks for the numpy extra, but pip exits 0 for an extra that
    # does not exist.  Assert numpy actually resolved, so renaming or dropping
    # the extra fails here instead of passing green.
    if "numpy" not in installed_names:
        _fail(
            f"fresh {label} installation did not install numpy; the "
            "`ppstats[numpy]` extra no longer resolves"
        )


SMOKE_TEST = f"""
import importlib.util
import math
from pathlib import Path
import ppstats

prefix = Path(__PPSTATS_VENV_PREFIX__).resolve()
module_path = Path(ppstats.__file__).resolve()
assert module_path.is_relative_to(prefix), module_path
assert importlib.util.find_spec('ppstats_native') is None
assert ppstats.__native_available__ is False
expected = {PUBLIC_EXPORTS!r}
assert tuple(ppstats.__all__) == expected
assert len(expected) == 28
for name in expected:
    assert callable(getattr(ppstats, name)), name

reduction_arguments = {{
    'mean': ([1.0, 2.0, 3.0],),
    'variance': ([1.0, 2.0, 3.0],),
    'gmean': ([1.0, 2.0, 4.0],),
    'hmean': ([1.0, 2.0, 4.0],),
    'moment': ([1.0, 2.0, 3.0], 2),
    'skew': ([1.0, 2.0, 3.0],),
    'kurtosis': ([1.0, 2.0, 3.0],),
    'sem': ([1.0, 2.0, 3.0], 1),
    'zscore': ([1.0, 2.0, 3.0], 0),
}}
for name, arguments in reduction_arguments.items():
    assert getattr(ppstats, name)(*arguments) is not None, name
distribution_names = tuple(
    name for name in expected if name.endswith(("_pdf", "_cdf", "_ppf"))
)
assert len(distribution_names) == 18
for name in distribution_names:
    first_argument = 0.5 if name.endswith('_ppf') else 0.0
    assert getattr(ppstats, name)(first_argument, 0.0, 1.0) is not None, name

assert math.isclose(float(ppstats.mean([1.0, 2.0, 3.0])), 2.0)
assert math.isclose(float(ppstats.variance([1.0, 2.0, 3.0])), 2.0 / 3.0)
assert math.isclose(float(ppstats.norm_pdf(0.0, 0.0, 1.0)), 0.3989422804014327)
assert math.isclose(float(ppstats.norm_cdf(0.0, 0.0, 1.0)), 0.5)
assert math.isclose(float(ppstats.norm_ppf(0.5, 0.0, 1.0)), 0.0, abs_tol=3e-7)
# scipy.stats.pearsonr([1,2,3], [2,4,6]).statistic
assert math.isclose(float(ppstats.pearsonr_statistic([1.0, 2.0, 3.0], [2.0, 4.0, 6.0])), 1.0)
"""


def smoke_install(artifact: Path, *, label: str, work_dir: Path) -> None:
    """Install one artifact in a fresh venv and run the isolated smoke test."""
    venv_dir = work_dir / f"{label}-venv"
    venv.EnvBuilder(with_pip=True, clear=True).create(venv_dir)
    python = _python_in(venv_dir)
    artifact_with_numpy = _artifact_requirement(artifact)
    install_report = work_dir / f"{label}-install-report.json"
    clean_env = _sanitized_environment()
    _run(
        [
            str(python),
            "-m",
            "pip",
            "install",
            "--no-cache-dir",
            "--report",
            str(install_report),
            artifact_with_numpy,
        ],
        description=f"fresh {label} installation",
        cwd=work_dir,
        env=clean_env,
    )
    _assert_install_report(install_report, label=label)
    native_after_install = _native_files(venv_dir)
    if native_after_install:
        _fail(
            f"fresh {label} installation created native files: "
            f"{sorted(str(path) for path in native_after_install)}"
        )
    before_import = _native_files(venv_dir)
    smoke_program = SMOKE_TEST.replace(
        "__PPSTATS_VENV_PREFIX__", repr(str(venv_dir))
    )
    _run(
        [str(python), "-I", "-c", smoke_program],
        description=f"fresh {label} import smoke test",
        cwd=work_dir,
        env=clean_env,
    )
    native_after_import = _native_files(venv_dir)
    if native_after_import != before_import:
        _fail(
            f"fresh {label} import created native files: "
            f"{sorted(str(path) for path in native_after_import - before_import)}"
        )


def _find_one(directory: Path, pattern: str, kind: str) -> Path:
    matches = sorted(directory.glob(pattern))
    if len(matches) != 1:
        _fail(f"expected one {kind} in {directory}, found {[path.name for path in matches]}")
    return matches[0]


def build_artifacts(project_root: Path, output_dir: Path) -> tuple[Path, Path]:
    """Invoke the PyPA frontend once and return its fresh wheel and sdist."""
    output_dir.mkdir(parents=True, exist_ok=True)
    _run(
        [sys.executable, "-m", "build", "--outdir", str(output_dir)],
        description="PyPA build",
        cwd=project_root,
        # Same sanitized environment as the install steps: building under an
        # inherited PYTHONPATH would undercut the isolation they enforce.
        env=_sanitized_environment(),
    )
    return (
        _find_one(output_dir, "*.whl", "wheel"),
        _find_one(output_dir, "*.tar.gz", "sdist"),
    )


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--artifacts-dir",
        type=Path,
        help="Validate one prebuilt wheel and sdist here instead of invoking `python -m build`.",
    )
    parser.add_argument(
        "--keep-work-dir",
        action="store_true",
        help="Keep the temporary artifacts and fresh environments for investigation.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    project_root = Path(__file__).resolve().parents[1]
    work_dir = Path(tempfile.mkdtemp(prefix="ppstats-package-acceptance-"))
    try:
        if args.artifacts_dir:
            artifacts_dir = args.artifacts_dir.resolve()
            wheel = _find_one(artifacts_dir, "*.whl", "wheel")
            sdist = _find_one(artifacts_dir, "*.tar.gz", "sdist")
        else:
            wheel, sdist = build_artifacts(project_root, work_dir / "dist")

        validate_wheel(wheel)
        validate_sdist(sdist, project_root)
        smoke_install(wheel, label="wheel", work_dir=work_dir)
        smoke_install(sdist, label="sdist", work_dir=work_dir)
    except PackagingError as exc:
        print(f"PACKAGING ACCEPTANCE FAILED: {exc}", file=sys.stderr)
        if args.keep_work_dir:
            print(f"inspection work directory: {work_dir}", file=sys.stderr)
        return 1
    except (OSError, subprocess.SubprocessError, venv.Error) as exc:
        print(f"PACKAGING ACCEPTANCE FAILED: unexpected setup error: {exc}", file=sys.stderr)
        if args.keep_work_dir:
            print(f"inspection work directory: {work_dir}", file=sys.stderr)
        return 1
    else:
        print("Packaging acceptance passed: pure py3-none-any wheel and source-only sdist install cleanly.")
        if args.keep_work_dir:
            print(f"inspection work directory: {work_dir}")
        return 0
    finally:
        if not args.keep_work_dir:
            shutil.rmtree(work_dir, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
