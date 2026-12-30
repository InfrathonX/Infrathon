"""Compatibility package: the parts of ``sforge.harness`` the vendored
``llm_judge`` modules import.

``agent_runtime.py`` and everything under ``llm_judge/`` are unmodified
SForge files (listed in ``UPSTREAM.json``).  ``task_spec.py``,
``run_evaluation.py`` and ``grading.py`` are small stand-ins written for the
Harbor export: they expose only what the review uses and delegate archive
handling to ``infrathon_runtime.archive``, the Judge's own rules.
"""
