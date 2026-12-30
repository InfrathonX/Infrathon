"""Submission archive validation and path filtering.

Ported from ``sforge/harness/run_evaluation.py`` so an archive accepted or
rejected by SForge gets the same answer here, with one deliberate difference.
SForge validates with Python's ``tarfile`` and then lets GNU ``tar`` extract
the original bytes; the two parsers disagree on malformed headers, so a crafted
archive can pass validation and still make ``tar`` create links or excluded
files.  Here ``tar`` never sees submitted bytes: the validated members are
written to a new archive (:func:`write_canonical_tar`) and that is extracted.
"""

from __future__ import annotations

import fnmatch
import gzip
import io
import os
import tarfile
import zlib
from pathlib import PurePosixPath
from typing import Iterator, List, Optional, Sequence, Tuple

MAX_BYTES = 128 * 1024 * 1024
MAX_MEMBERS = 20_000
MAX_UNCOMPRESSED_BYTES = 512 * 1024 * 1024
MAX_PATH_BYTES = 4096
# Tar framing on top of the file data (headers, padding, long-name records).
# The archive is inflated under this limit before it is parsed, because the
# tar reader loads a long-name record into memory whatever size it declares.
MAX_INFLATED_BYTES = MAX_UNCOMPRESSED_BYTES + 64 * 1024 * 1024
# The largest canonical tar (:func:`write_canonical_tar`) an accepted archive
# can produce.  It is not bounded by the size of the submitted tar: a sparse
# member is stored without its holes there and written out in full here, and
# a name the submission stored in a header field can need an extended header.
# Per member: a header block, up to one block of padding, and an extended
# header for a path of up to MAX_PATH_BYTES (10 blocks) -- under 8 KiB.
MAX_CANONICAL_BYTES = MAX_UNCOMPRESSED_BYTES + MAX_MEMBERS * 8192 + 1024 * 1024
# The Judge hands the reviewer the canonical tar, gzip-compressed, of an
# archive it has accepted.  Every such copy must be readable on the other
# side, whatever the submission looks like: otherwise a submission could
# choose not to be reviewed.  gzip adds well under 0.1 % to incompressible data.
MAX_TRANSPORT_BYTES = MAX_CANONICAL_BYTES + 1024 * 1024


def canonical_member_name(raw_name: str) -> str:
    """Return one safe POSIX archive name without silently normalizing it."""
    if not isinstance(raw_name, str) or not raw_name or "\x00" in raw_name:
        raise ValueError("submission archive member name is empty or contains NUL")
    try:
        encoded = raw_name.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise ValueError("submission archive member path is not UTF-8") from exc
    if len(encoded) > MAX_PATH_BYTES:
        raise ValueError("submission archive member path is too long")
    if raw_name.startswith("/"):
        raise ValueError("submission archive contains an absolute path")
    name = raw_name[:-1] if raw_name.endswith("/") else raw_name
    if not name:
        raise ValueError("submission archive contains an empty path")
    components = name.split("/")
    if any(component in {"", ".", ".."} for component in components):
        raise ValueError("submission archive member path is not canonical")
    canonical = str(PurePosixPath(*components))
    if canonical != name:
        raise ValueError("submission archive member path changed during normalization")
    return canonical


def inflate(archive: bytes, max_bytes: Optional[int] = None,
            max_inflated: Optional[int] = None) -> io.BytesIO:
    """Decompress a gzip archive, refusing to produce more than the limit."""
    max_bytes = MAX_BYTES if max_bytes is None else max_bytes
    max_inflated = MAX_INFLATED_BYTES if max_inflated is None else max_inflated
    if len(archive) > max_bytes:
        raise ValueError("submission archive exceeds the compressed size limit")
    plain = io.BytesIO()
    try:
        with gzip.GzipFile(fileobj=io.BytesIO(archive), mode="rb") as stream:
            while True:
                chunk = stream.read(1024 * 1024)
                if not chunk:
                    break
                if plain.tell() + len(chunk) > max_inflated:
                    raise ValueError("submission archive exceeds the uncompressed size limit")
                plain.write(chunk)
    except (OSError, EOFError, zlib.error) as exc:
        raise ValueError("submission archive is not a gzip-compressed tar file") from exc
    plain.seek(0)
    return plain


def _checked_members(
    plain: io.BytesIO,
) -> Iterator[Tuple[str, tarfile.TarInfo, tarfile.TarFile]]:
    """Yield ``(canonical name, member, archive)`` for every regular file.

    Only ordinary files and directories are accepted; every rule is checked
    before a member is yielded, and its data has been read to the end.
    """
    seen = set()
    total_size = 0
    member_count = 0
    try:
        with tarfile.open(fileobj=plain, mode="r:") as bundle:
            for member in bundle:
                member_count += 1
                if member_count > MAX_MEMBERS:
                    raise ValueError("submission archive has too many members")
                canonical = canonical_member_name(member.name)
                if canonical in seen:
                    raise ValueError("submission archive contains a duplicate path")
                seen.add(canonical)
                if member.type == tarfile.DIRTYPE:
                    if member.size != 0:
                        raise ValueError("submission archive directory has file data")
                    continue
                if member.type not in {tarfile.REGTYPE, tarfile.AREGTYPE}:
                    raise ValueError("submission archive contains a link or special file")
                if member.name.endswith("/"):
                    # tar implementations disagree on whether this is a directory.
                    raise ValueError("submission archive file name ends with a slash")
                if member.size < 0:
                    raise ValueError("submission archive member has a negative size")
                total_size += member.size
                if total_size > MAX_UNCOMPRESSED_BYTES:
                    raise ValueError("submission archive exceeds the uncompressed size limit")
                stream = bundle.extractfile(member)
                if stream is None:
                    raise ValueError("submission archive member is unreadable")
                observed = 0
                while True:
                    chunk = stream.read(min(1024 * 1024, member.size - observed + 1))
                    if not chunk:
                        break
                    observed += len(chunk)
                    if observed > member.size:
                        raise ValueError("submission archive member exceeds its declared size")
                if observed != member.size:
                    raise ValueError("submission archive member is truncated")
                yield canonical, member, bundle
    except (tarfile.TarError, EOFError, OSError) as exc:
        raise ValueError("submission archive is not a valid tar file") from exc


def validate_archive(archive: bytes, max_bytes: Optional[int] = None,
                     max_inflated: Optional[int] = None) -> List[str]:
    """Validate untrusted ``tar.gz`` bytes; return the canonical regular-file names."""
    return [name for name, _, _ in _checked_members(inflate(archive, max_bytes, max_inflated))]


def validate_canonical_archive(archive: bytes) -> List[str]:
    """Validate a gzip-compressed canonical tar (the Judge's re-packed copy).

    Same rules as :func:`validate_archive`, with the size limits of the
    canonical form, so that every archive the Judge accepts can be read.
    """
    return validate_archive(archive, MAX_TRANSPORT_BYTES, MAX_CANONICAL_BYTES)


def write_canonical_tar(archive: bytes, allowed: Sequence[str], destination: str) -> None:
    """Write a plain tar that holds exactly the ``allowed`` files of ``archive``.

    The result contains regular files only, under their canonical names, with
    permission bits limited to ``rwx`` (no setuid, setgid or sticky bit), owner
    0 and mtime 0.  It is what the validator read, so extracting it cannot
    produce anything the validator did not see.
    """
    wanted = set(allowed)
    written = set()
    fd = os.open(destination, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "wb") as raw:
        with tarfile.open(fileobj=raw, mode="w", format=tarfile.PAX_FORMAT) as output:
            for canonical, member, bundle in _checked_members(inflate(archive)):
                if canonical not in wanted:
                    continue
                info = tarfile.TarInfo(canonical)
                info.type = tarfile.REGTYPE
                info.size = member.size
                info.mode = member.mode & 0o777
                info.mtime = 0
                output.addfile(info, bundle.extractfile(member))
                written.add(canonical)
    if written != wanted:
        raise ValueError("allowed files are missing from the submission archive")
    if os.path.getsize(destination) > MAX_CANONICAL_BYTES:
        # Cannot happen within the member and size limits; refused rather than
        # handing on something the reviewer's limits would not accept.
        raise ValueError("submission archive exceeds the uncompressed size limit")


def filter_files(
    file_list: Sequence[str],
    submit_paths: Sequence[str],
    submit_exclude: Sequence[str],
) -> List[str]:
    """Keep entries under ``submit_paths`` that match no ``submit_exclude`` rule."""
    allowed: List[str] = []
    for name in file_list:
        name = canonical_member_name(name)
        in_whitelist = False
        for submit_path in submit_paths:
            submit_path = submit_path.rstrip("/")
            if submit_path == ".":
                in_whitelist = True
                break
            if name == submit_path or name.startswith(submit_path + "/"):
                in_whitelist = True
                break
        if not in_whitelist:
            continue
        excluded = False
        for pattern in submit_exclude:
            pattern = pattern.rstrip("/")
            if name == pattern or name.startswith(pattern + "/"):
                excluded = True
                break
            if any(fnmatch.fnmatch(part, pattern) for part in name.split("/")):
                excluded = True
                break
            if fnmatch.fnmatch(name, pattern):
                excluded = True
                break
        if excluded:
            continue
        allowed.append(name)
    return allowed
