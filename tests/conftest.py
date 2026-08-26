"""Shared fixtures for tests that need a freshly compiled extension.

The ``native`` fixture lives here rather than in one test module so every
suite gets the same extension, built once, with the same provenance
guarantees. Those guarantees are the point: the repo root normally holds a
``ppstats_native.<abi>.so`` from ``pixi run -e dev build-ext``, and that file
is trivially stale after a kernel edit or a branch change. A test that
silently imports it would report on kernels nobody is looking at, so the
fixture asserts the module it hands back was loaded from this session's
temporary build directory.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sysconfig

import pytest

import ppspecial


@pytest.fixture(scope="session")
def native(tmp_path_factory):
    """Build ppstats as an extension from this checkout and import it."""
    np = pytest.importorskip("numpy")
    from postpyc.build import build_file
    import ppstats

    out_dir = tmp_path_factory.mktemp("ppstats-ext")
    # Use the interpreter's extension suffix (.pyd on Windows) so
    # spec_from_file_location resolves an extension loader everywhere.
    ext_suffix = sysconfig.get_config_var("EXT_SUFFIX")
    ext = build_file(
        Path(ppstats.__file__),
        ext_module=True,
        module_name="ppstats_native_test",
        output=out_dir / f"ppstats_native_test{ext_suffix}",
        search_paths=[Path(ppspecial.__file__).resolve().parent.parent],
    )
    spec = importlib.util.spec_from_file_location("ppstats_native_test", str(ext))
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)

    # Provenance: this must be the extension just built, never the repo-root
    # artifact, and it must carry a registered ufunc layer.
    assert Path(module.__file__).parent == out_dir, (
        f"native fixture loaded {module.__file__}, not the fresh build in {out_dir}"
    )
    assert isinstance(module.mean, np.ufunc), "fresh extension exposes no ufunc layer"
    return module
