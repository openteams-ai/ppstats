"""Offline unit tests for the package acceptance archive validators."""

from __future__ import annotations

import io
import json
import tarfile
import zipfile
from pathlib import Path

import pytest

import scripts.package_acceptance as acceptance
from scripts.package_acceptance import (
    PackagingError,
    _artifact_requirement,
    _assert_install_report,
    _native_files,
    _sanitized_environment,
    build_artifacts,
    smoke_install,
    validate_sdist,
    validate_wheel,
)


PACKAGE_FILES = {
    "ppstats/__init__.py": b"",
    "ppstats/_descriptive.py": b"",
    "ppstats/_distributions.py": b"",
    "ppstats/_correlation.py": b"",
}


def _wheel(
    path: Path,
    *,
    tag: str = "py3-none-any",
    wheel_metadata: bytes | None = None,
    extra: dict[str, bytes] | None = None,
    duplicate_names: tuple[str, ...] = (),
) -> Path:
    record_name = "ppstats-0.1.0.dist-info/RECORD"
    entries = {
        **PACKAGE_FILES,
        "ppstats-0.1.0.dist-info/METADATA": (
            b"Metadata-Version: 2.1\nName: ppstats\nVersion: 0.1.0\n"
        ),
        "ppstats-0.1.0.dist-info/WHEEL": wheel_metadata or (
            f"Wheel-Version: 1.0\nRoot-Is-Purelib: true\nTag: {tag}\n".encode()
        ),
    }
    entries.update(extra or {})
    entries[record_name] = "".join(
        f"{name},,\n" for name in (*entries, record_name)
    ).encode()
    with zipfile.ZipFile(path, "w") as archive:
        for name, content in entries.items():
            archive.writestr(name, content)
        for name in duplicate_names:
            archive.writestr(name, b"duplicate")
    return path


def _sdist(
    path: Path,
    *,
    extra: dict[str, bytes] | None = None,
    directories: tuple[str, ...] = (),
    duplicate_names: tuple[str, ...] = (),
) -> Path:
    entries = {
        "PKG-INFO": b"Name: ppstats\n",
        "README.md": b"# ppstats\n",
        "pyproject.toml": (
            b"[build-system]\nrequires = ['hatchling>=1.18']\n"
            b"build-backend = 'hatchling.build'\n"
        ),
        **PACKAGE_FILES,
        "tests/test_example.py": b"",
        "scripts/check.py": b"",
        "docs/guide.md": b"",
    }
    entries.update(extra or {})
    root = "ppstats-0.1.0"
    with tarfile.open(path, "w:gz") as archive:
        for directory in directories:
            info = tarfile.TarInfo(f"{root}/{directory}")
            info.type = tarfile.DIRTYPE
            archive.addfile(info)
        for name, content in entries.items():
            info = tarfile.TarInfo(f"{root}/{name}")
            info.size = len(content)
            archive.addfile(info, io.BytesIO(content))
        for name in duplicate_names:
            info = tarfile.TarInfo(f"{root}/{name}")
            info.size = len(b"duplicate")
            archive.addfile(info, io.BytesIO(b"duplicate"))
    return path


def test_valid_pure_python_wheel_is_accepted(tmp_path: Path) -> None:
    validate_wheel(_wheel(tmp_path / "ppstats-0.1.0-py3-none-any.whl"))


def test_wheel_rejects_native_payload(tmp_path: Path) -> None:
    wheel = _wheel(
        tmp_path / "ppstats-0.1.0-py3-none-any.whl",
        extra={"ppstats/native.so": b"native"},
    )

    with pytest.raises(PackagingError, match="native or generated"):
        validate_wheel(wheel)


def test_wheel_rejects_duplicate_member_name(tmp_path: Path) -> None:
    with pytest.warns(UserWarning, match="Duplicate name"):
        wheel = _wheel(
            tmp_path / "ppstats-0.1.0-py3-none-any.whl",
            duplicate_names=("ppstats/__init__.py",),
        )

    with pytest.raises(PackagingError, match="duplicate member names"):
        validate_wheel(wheel)


def test_wheel_rejects_platform_tag(tmp_path: Path) -> None:
    wheel = _wheel(
        tmp_path / "ppstats-0.1.0-cp313-cp313-linux_x86_64.whl",
        tag="cp313-cp313-linux_x86_64",
    )

    with pytest.raises(PackagingError, match="py3-none-any"):
        validate_wheel(wheel)


@pytest.mark.parametrize(
    "metadata",
    [
        b"Wheel-Version: 1.0\nRoot-Is-Purelib: true-ish\nTag: py3-none-any\n",
        b"Wheel-Version: 1.0\nRoot-Is-Purelib: true\nTag: py3-none-anything\n",
        (
            b"Wheel-Version: 1.0\nRoot-Is-Purelib: false\n"
            b"Description: Root-Is-Purelib: true; Tag: py3-none-any\n"
        ),
    ],
)
def test_wheel_metadata_requires_exact_fields(
    tmp_path: Path, metadata: bytes
) -> None:
    wheel = _wheel(
        tmp_path / "ppstats-0.1.0-py3-none-any.whl",
        wheel_metadata=metadata,
    )

    with pytest.raises(PackagingError, match="WHEEL metadata"):
        validate_wheel(wheel)


def test_source_distribution_accepts_source_test_script_and_docs_payload(tmp_path: Path) -> None:
    validate_sdist(_sdist(tmp_path / "ppstats-0.1.0.tar.gz"))


def test_source_distribution_rejects_repository_local_review_guidance(
    tmp_path: Path,
) -> None:
    sdist = _sdist(
        tmp_path / "ppstats-0.1.0.tar.gz",
        extra={"CLAUDE.md": b"# review guide\n"},
    )

    with pytest.raises(PackagingError, match="review guidance"):
        validate_sdist(sdist)


def test_source_distribution_rejects_native_artifact(tmp_path: Path) -> None:
    sdist = _sdist(tmp_path / "ppstats-0.1.0.tar.gz", extra={"ppstats_native.so": b"native"})

    with pytest.raises(PackagingError, match="native or generated"):
        validate_sdist(sdist)


def test_source_distribution_rejects_unsafe_directory_member(tmp_path: Path) -> None:
    sdist = _sdist(
        tmp_path / "ppstats-0.1.0.tar.gz",
        directories=("../escape",),
    )

    with pytest.raises(PackagingError, match="unsafe member paths"):
        validate_sdist(sdist)


def test_source_distribution_rejects_duplicate_member_name(
    tmp_path: Path,
) -> None:
    sdist = _sdist(
        tmp_path / "ppstats-0.1.0.tar.gz",
        duplicate_names=("ppstats/__init__.py",),
    )

    with pytest.raises(PackagingError, match="duplicate member names"):
        validate_sdist(sdist)


def test_source_distribution_requires_hatchling_in_build_system(
    tmp_path: Path,
) -> None:
    sdist = _sdist(
        tmp_path / "ppstats-0.1.0.tar.gz",
        extra={
            "pyproject.toml": (
                b"[project]\nbuild-backend = 'hatchling.build'\n"
                b"[build-system]\nrequires = ['hatchling>=1.18']\n"
            )
        },
    )

    with pytest.raises(PackagingError, match="Hatchling"):
        validate_sdist(sdist)


def test_source_distribution_rejects_hatch_build_hook(tmp_path: Path) -> None:
    sdist = _sdist(
        tmp_path / "ppstats-0.1.0.tar.gz",
        extra={
            "pyproject.toml": (
                b"[build-system]\nrequires = ['hatchling>=1.18']\n"
                b"build-backend = 'hatchling.build'\n"
                b"[tool.hatch.build.targets.wheel.hooks.custom]\n"
                b"path = 'scripts/build_ext.py'\n"
            )
        },
    )

    with pytest.raises(PackagingError, match="build hooks are forbidden"):
        validate_sdist(sdist)


def test_source_distribution_matches_checkout_source_payload_exactly(
    tmp_path: Path,
) -> None:
    project_root = tmp_path / "checkout"
    for relative in (
        *PACKAGE_FILES,
        "tests/test_example.py",
        "scripts/check.py",
        "docs/guide.md",
    ):
        path = project_root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    sdist = _sdist(
        tmp_path / "ppstats-0.1.0.tar.gz",
        extra={"tests/injected.py": b""},
    )

    with pytest.raises(PackagingError, match=r"unexpected=\['tests/injected.py'\]"):
        validate_sdist(sdist, project_root)


def test_native_file_scan_ignores_native_dependencies(tmp_path: Path) -> None:
    numpy_binary = tmp_path / "site-packages/numpy/core/_multiarray_umath.so"
    package_binary = tmp_path / "site-packages/ppstats/accidental.so"
    native_extension = tmp_path / "site-packages/ppstats_native.cpython-313.so"
    data_binary = (
        tmp_path
        / "site-packages/ppstats-0.1.0.data/platlib/hidden_extension.so"
    )
    native_package_binary = (
        tmp_path / "site-packages/ppstats_native/kernels/hidden_extension.so"
    )
    metadata_binary = (
        tmp_path / "site-packages/ppstats-0.1.0.dist-info/hidden_extension.so"
    )
    for path in (
        numpy_binary,
        package_binary,
        native_extension,
        data_binary,
        native_package_binary,
        metadata_binary,
    ):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()

    assert _native_files(tmp_path) == {
        package_binary.relative_to(tmp_path),
        native_extension.relative_to(tmp_path),
        data_binary.relative_to(tmp_path),
        native_package_binary.relative_to(tmp_path),
        metadata_binary.relative_to(tmp_path),
    }


def test_pip_requirement_requests_numpy_extra_for_local_artifact(tmp_path: Path) -> None:
    artifact = tmp_path / "ppstats-0.1.0-py3-none-any.whl"

    assert _artifact_requirement(artifact) == f"ppstats[numpy] @ {artifact.resolve().as_uri()}"


def test_sanitized_environment_removes_python_leakage_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("PYTHONPATH", "/poison/path")
    monkeypatch.setenv("pythonhome", "/poison/home")
    monkeypatch.setenv("VIRTUAL_ENV", "/poison/venv")
    monkeypatch.setenv("SystemRoot", r"C:\Windows")
    monkeypatch.setenv("TEMP", "/host/temp")
    monkeypatch.setenv("LD_LIBRARY_PATH", "/host/lib")
    monkeypatch.setenv("PPSTATS_ACCEPTANCE_SENTINEL", "preserved")

    environment = _sanitized_environment()

    assert not {"PYTHONPATH", "pythonhome", "VIRTUAL_ENV"} & environment.keys()
    assert environment["SystemRoot"] == r"C:\Windows"
    assert environment["TEMP"] == "/host/temp"
    assert environment["LD_LIBRARY_PATH"] == "/host/lib"
    assert environment["PPSTATS_ACCEPTANCE_SENTINEL"] == "preserved"


def test_install_report_rejects_ppstats_native_distribution(
    tmp_path: Path,
) -> None:
    report = tmp_path / "pip-report.json"
    report.write_text(
        json.dumps(
            {
                "install": [
                    {"metadata": {"name": "ppstats"}},
                    {"metadata": {"name": "PPStats_Native"}},
                ]
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(PackagingError, match="ppstats-native distribution"):
        _assert_install_report(report, label="wheel")


def test_build_artifacts_invokes_pypa_frontend(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project_root = tmp_path / "source"
    output_dir = tmp_path / "artifacts"
    project_root.mkdir()
    calls: list[tuple[list[str], str, Path]] = []

    def fake_run(
        command: list[str],
        *,
        description: str,
        cwd: Path,
        env: dict[str, str] | None = None,
    ) -> str:
        calls.append((command, description, cwd))
        _wheel(output_dir / "ppstats-0.1.0-py3-none-any.whl")
        _sdist(output_dir / "ppstats-0.1.0.tar.gz")
        return ""

    monkeypatch.setattr(acceptance, "_run", fake_run)

    wheel, sdist = build_artifacts(project_root, output_dir)

    assert calls == [
        (
            [
                acceptance.sys.executable,
                "-m",
                "build",
                "--outdir",
                str(output_dir),
            ],
            "PyPA build",
            project_root,
        )
    ]
    assert wheel.name == "ppstats-0.1.0-py3-none-any.whl"
    assert sdist.name == "ppstats-0.1.0.tar.gz"


def test_smoke_install_uses_isolated_import_and_numpy_extra(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    artifact = tmp_path / "ppstats-0.1.0-py3-none-any.whl"
    artifact.touch()
    calls: list[tuple[list[str], dict[str, str] | None]] = []

    class FakeEnvBuilder:
        def __init__(self, **kwargs: object) -> None:
            assert kwargs == {"with_pip": True, "clear": True}

        def create(self, destination: Path) -> None:
            destination.mkdir(parents=True)

    def fake_run(
        command: list[str],
        *,
        description: str,
        cwd: Path,
        env: dict[str, str] | None = None,
    ) -> str:
        calls.append((command, env))
        if "--report" in command:
            report_path = Path(command[command.index("--report") + 1])
            report_path.write_text(
                json.dumps(
                    {
                        "install": [
                            {"metadata": {"name": "ppstats"}},
                            {"metadata": {"name": "numpy"}},
                        ]
                    }
                ),
                encoding="utf-8",
            )
        return "console text mentioning ppstats_native is not authoritative"

    monkeypatch.setenv("PYTHONPATH", "/poison/path")
    monkeypatch.setenv("PYTHONHOME", "/poison/home")
    monkeypatch.setenv("VIRTUAL_ENV", "/poison/venv")
    monkeypatch.setenv("SystemRoot", r"C:\Windows")
    monkeypatch.setenv("TEMP", "/host/temp")
    monkeypatch.setenv("LD_LIBRARY_PATH", "/host/lib")
    monkeypatch.setattr(acceptance.venv, "EnvBuilder", FakeEnvBuilder)
    monkeypatch.setattr(acceptance, "_python_in", lambda _: Path("/fresh/python"))
    monkeypatch.setattr(acceptance, "_run", fake_run)
    monkeypatch.setattr(acceptance, "_native_files", lambda _: set())

    smoke_install(artifact, label="wheel", work_dir=tmp_path)

    install_command, install_env = calls[0]
    smoke_command, smoke_env = calls[1]
    assert install_command == [
        "/fresh/python",
        "-m",
        "pip",
        "install",
        "--no-cache-dir",
        "--report",
        str(tmp_path / "wheel-install-report.json"),
        _artifact_requirement(artifact),
    ]
    assert smoke_command[:3] == ["/fresh/python", "-I", "-c"]
    assert "cauchy_ppf" in smoke_command[3]
    assert install_env == smoke_env
    assert install_env is not None
    assert not {"PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV"} & install_env.keys()
    assert install_env["SystemRoot"] == r"C:\Windows"
    assert install_env["TEMP"] == "/host/temp"
    assert install_env["LD_LIBRARY_PATH"] == "/host/lib"


def test_main_reports_failure_and_cleans_temporary_directory(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    work_dir = tmp_path / "acceptance-work"
    work_dir.mkdir()
    monkeypatch.setattr(acceptance.tempfile, "mkdtemp", lambda **_: str(work_dir))

    def fail_build(project_root: Path, output_dir: Path) -> tuple[Path, Path]:
        raise PackagingError("deliberate build failure")

    monkeypatch.setattr(acceptance, "build_artifacts", fail_build)

    assert acceptance.main([]) == 1
    assert not work_dir.exists()
    assert "PACKAGING ACCEPTANCE FAILED: deliberate build failure" in capsys.readouterr().err
