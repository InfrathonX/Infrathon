"""Harbor export tests.

They need Python 3.12, like Harbor itself.  The runtime under
``sforge/harbor/runtime`` is imported the way the images import it: as the
top-level package ``infrathon_runtime``.  ``reviewer_image/`` runs in its own
interpreter (see ``test_reviewer_image.py``) and brings its own import path.
"""
import os
import sys
from pathlib import Path

RUNTIME = Path(__file__).resolve().parents[3] / "sforge/harbor/runtime"

if sys.version_info < (3, 12):
    collect_ignore_glob = ["*"]
elif "SFORGE_HARBOR_REVIEWER_TREE" not in os.environ and str(RUNTIME) not in sys.path:
    sys.path.insert(0, str(RUNTIME))
