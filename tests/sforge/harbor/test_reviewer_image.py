"""Run ``reviewer_image/`` in its own interpreter (see its ``conftest.py``)."""
import os
import subprocess
import sys
from pathlib import Path

from _harbor_support import LMCACHE, TASKS

SUITE = Path(__file__).resolve().parent / "reviewer_image"


def test_reviewer_suite_on_the_image_layout(tmp_path):
    shipped = TASKS / LMCACHE / "tests/_infrathon"
    env = dict(os.environ, SFORGE_HARBOR_REVIEWER_TREE=str(shipped), PYTHONDONTWRITEBYTECODE="1",
               PYTHONPATH=os.pathsep.join([str(shipped), str(shipped / "review")]))
    result = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", str(SUITE)],
                            cwd=tmp_path, env=env, capture_output=True, text=True, timeout=900)
    assert result.returncode == 0, result.stdout[-6000:] + result.stderr[-2000:]
    assert " passed" in result.stdout and "skipped" not in result.stdout, result.stdout[-400:]
