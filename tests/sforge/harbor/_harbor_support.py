"""Paths the Harbor tests share, and one export of all 25 tasks per test session."""
import atexit
import shutil
import tempfile
from pathlib import Path

import pytest

from sforge.harbor import export as exporter

REPO = Path(__file__).resolve().parents[3]
HARBOR = REPO / "sforge/harbor"
EXTRAS = HARBOR / "ports/extras"
REVIEW = HARBOR / "runtime/review"
LMCACHE = "lmcache-paged-kv-block-transfer-h100-v1-seed"


def _export():
    try:
        source = exporter.pinned_source()
    except ValueError as exc:  # a source archive without git history
        pytest.skip(str(exc), allow_module_level=True)
    out = Path(tempfile.mkdtemp(prefix="sforge-harbor-tests-"))
    atexit.register(shutil.rmtree, out, ignore_errors=True)
    exporter.export(out, source=source)
    return source, out


# SOURCE is the pinned Infrathon tree; TASKS holds one exported directory per task.
SOURCE, TASKS = _export()
