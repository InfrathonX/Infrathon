"""Stand-in for ``sforge.harness.run_evaluation`` (not upstream code).

The review must see exactly the files the Judge extracts, so the three archive
helpers it imports are the Judge's own (``infrathon_runtime.archive``, a port
of the upstream functions of the same purpose).
"""

from __future__ import annotations

from infrathon_runtime import archive as _archive


def _canonical_submission_member_name(raw_name: str) -> str:
    return _archive.canonical_member_name(raw_name)


def _validate_submission_archive(archive: bytes) -> list[str]:
    # The archive is the Judge's re-packed copy of a submission it accepted,
    # read under the limits of that form so it can never be "too large".
    return _archive.validate_canonical_archive(archive)


def _filter_archive_files(
    file_list: list[str], submit_paths: list[str], submit_exclude: list[str]
) -> list[str]:
    return _archive.filter_files(file_list, submit_paths, submit_exclude)


def _bind_portable_contract_report(task_spec, report) -> None:
    """Portable-contract binding belongs to the SForge host; nothing to do."""
