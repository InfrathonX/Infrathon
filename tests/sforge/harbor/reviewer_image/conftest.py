"""Tests of the reviewer daemon, on the import layout of the reviewer image.

In that image ``sforge`` is not the SForge host package: it is the integrity
review (``sforge/harness/llm_judge``, unchanged) plus the small stand-ins under
``sforge/harbor/runtime/review``.  The two cannot share an interpreter, so
``test_reviewer_image.py`` runs this directory in a fresh one, with the
``tests/_infrathon`` directory of an exported task on the import path.  An
ordinary ``pytest`` run does not collect these files directly.
"""
import os
from pathlib import Path

TREE = os.environ.get("SFORGE_HARBOR_REVIEWER_TREE")

if TREE is None:
    collect_ignore_glob = ["test_*.py"]
else:
    import infrathon_runtime
    import sforge

    for module in (infrathon_runtime, sforge):
        assert Path(module.__file__).resolve().is_relative_to(Path(TREE).resolve()), module.__file__
