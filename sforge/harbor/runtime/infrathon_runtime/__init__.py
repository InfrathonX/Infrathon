"""Infrathon-on-Harbor runtime.

Standard-library-only code shared by every migrated task.  It is developed
once under ``sforge/harbor/runtime`` and copied into each task (``tests/_infrathon``
for the Judge image, ``environment/_infrathon`` for the Work image) by
``sforge/harbor/shared.py`` because a Harbor task must be self-contained.

Roles
-----
``server``  Judge sidecar: admits ``sforge-submit`` rounds and evaluates them.
``drain``   Sidecar collect hook: closes admission and exports the run record.
``final``   Separate verifier: scores the final snapshot and writes the reward.
``client``  ``sforge-submit`` inside the Work container (self-contained file).
"""

__version__ = "0.1.0"
