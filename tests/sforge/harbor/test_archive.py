import gzip
import io
import os
import stat
import subprocess
import tarfile

import pytest

from infrathon_runtime import archive


def make_tar(members, *, link=None, directory=None):
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as bundle:
        if directory:
            info = tarfile.TarInfo(directory)
            info.type = tarfile.DIRTYPE
            bundle.addfile(info)
        for name, data in members:
            info = tarfile.TarInfo(name)
            info.size = len(data)
            bundle.addfile(info, io.BytesIO(data))
        if link:
            info = tarfile.TarInfo(link)
            info.type = tarfile.SYMTYPE
            info.linkname = "/etc/passwd"
            bundle.addfile(info)
    return buffer.getvalue()


def test_regular_files_are_listed():
    data = make_tar([("candidates/kernel_v001/submission.cu", b"x"), ("FINAL_VERSION", b"1\n")],
                    directory="candidates")
    assert archive.validate_archive(data) == [
        "candidates/kernel_v001/submission.cu", "FINAL_VERSION"]


@pytest.mark.parametrize("name", ["/abs", "a/../b", "./a", "a//b", "a/./b"])
def test_non_canonical_names_are_rejected(name):
    with pytest.raises(ValueError):
        archive.validate_archive(make_tar([(name, b"x")]))


def test_links_and_duplicates_are_rejected():
    with pytest.raises(ValueError, match="link or special"):
        archive.validate_archive(make_tar([("a", b"x")], link="candidates/link"))
    with pytest.raises(ValueError, match="duplicate"):
        archive.validate_archive(make_tar([("a", b"x"), ("a", b"y")]))


def test_garbage_is_rejected():
    with pytest.raises(ValueError, match="not a gzip-compressed tar"):
        archive.validate_archive(b"not a tar file")
    with pytest.raises(ValueError, match="not a valid tar"):
        archive.validate_archive(gzip.compress(b"not a tar file" * 100))


# ── crafted archives: the extractor must see what the validator saw ─────────

def raw_header(name, size=0, kind=b"0", mode=0o644, linkname=b"", size_field=None):
    block = bytearray(512)
    block[0:len(name)] = name
    block[100:108] = b"%07o\0" % mode
    block[108:116] = b"0000000\0"
    block[116:124] = b"0000000\0"
    block[124:136] = size_field if size_field is not None else b"%011o\0" % size
    block[136:148] = b"00000000000\0"
    block[148:156] = b"        "
    block[156:157] = kind
    block[157:157 + len(linkname)] = linkname
    block[257:263] = b"ustar\0"
    block[263:265] = b"00"
    block[148:156] = b"%06o\0 " % sum(block)
    return bytes(block)


def padded(data):
    return data + b"\0" * (-len(data) % 512)


END = b"\0" * 1024
SUBMIT = ("candidates", "FINAL_VERSION", "notes.md")
EXCLUDE = ("build/", "tools/", "transfer_abi.h")


def extract_like_the_judge(raw_tar, tmp_path):
    """Validate, filter, re-pack and extract; return {relative path: lstat mode}."""
    data = gzip.compress(raw_tar)
    allowed = archive.filter_files(archive.validate_archive(data), SUBMIT, EXCLUDE)
    canonical = tmp_path / "canonical.tar"
    archive.write_canonical_tar(data, allowed, str(canonical))
    target = tmp_path / "cwd"
    target.mkdir()
    # The real Judge extracts as root. For a non-root developer GNU tar also
    # applies the host umask, which may be 077 in a private checkout.
    subprocess.run(["tar", "xf", str(canonical), "--no-same-owner"],
                   cwd=target, check=True, umask=0o022)
    found = {}
    for root, directories, names in os.walk(target):
        for name in directories + names:
            path = os.path.join(root, name)
            found[os.path.relpath(path, target)] = os.lstat(path).st_mode
    return allowed, found


def test_file_named_like_a_directory_is_rejected():
    # GNU tar treats a type-0 member "candidates/a/" as a directory and then
    # extracts everything below it, including excluded files.
    raw = (raw_header(b"candidates/a/", mode=0o755)
           + raw_header(b"candidates/a/transfer_abi.h", 5) + padded(b"evil\n")
           + raw_header(b"candidates/a/tools/x.sh", 3) + padded(b"hi\n") + END)
    with pytest.raises(ValueError, match="ends with a slash"):
        archive.validate_archive(gzip.compress(raw))


@pytest.mark.parametrize("size_field", [b"\x0000000001000", b"+10\0\0\0\0\0\0\0\0\0"])
def test_size_field_desync_cannot_smuggle_members(size_field, tmp_path):
    # The two parsers read these size fields differently, so GNU tar would find
    # a symlink and a FIFO inside what Python took for file data.
    hidden = (raw_header(b"notes.md", kind=b"2", linkname=b"/etc/shadow")
              + raw_header(b"FINAL_VERSION", kind=b"6", mode=0o666))
    body = b"\0" * (512 * 5) + hidden
    raw = (raw_header(b"junk", size_field=size_field) + padded(b"x" * 8)
           + raw_header(b"notes.md", len(body)) + body + END)
    try:
        allowed, found = extract_like_the_judge(raw, tmp_path)
    except ValueError:
        return  # rejected outright is fine too
    assert set(found) <= set(allowed)
    assert all(stat.S_ISREG(mode) for mode in found.values())


def test_canonical_tar_holds_only_allowed_regular_files(tmp_path):
    raw = (raw_header(b"notes.md", 2, mode=0o4755) + padded(b"x\n")
           + raw_header(b"candidates/", kind=b"5", mode=0o777)
           + raw_header(b"candidates/v1/kernel.cu", 4, mode=0o640) + padded(b"code")
           + raw_header(b"candidates/build/out.o", 3) + padded(b"obj")
           + raw_header(b"other.txt", 1) + padded(b"z") + END)
    allowed, found = extract_like_the_judge(raw, tmp_path)
    assert allowed == ["notes.md", "candidates/v1/kernel.cu"]
    files = {name: mode for name, mode in found.items() if stat.S_ISREG(mode)}
    assert set(files) == {"notes.md", "candidates/v1/kernel.cu"}
    with tarfile.open(tmp_path / "canonical.tar") as packed:
        assert {member.name: member.mode for member in packed} == {
            "notes.md": 0o755,
            "candidates/v1/kernel.cu": 0o640,
        }
    assert stat.S_IMODE(files["notes.md"]) == 0o755          # setuid bit dropped
    assert stat.S_IMODE(files["candidates/v1/kernel.cu"]) == 0o640
    assert (tmp_path / "cwd" / "notes.md").read_bytes() == b"x\n"


def test_inflation_is_capped(monkeypatch):
    monkeypatch.setattr(archive, "MAX_INFLATED_BYTES", 1024 * 1024)
    bomb = gzip.compress(b"\0" * (8 * 1024 * 1024))
    assert len(bomb) < 64 * 1024
    with pytest.raises(ValueError, match="uncompressed size limit"):
        archive.validate_archive(bomb)


def test_long_name_record_cannot_exhaust_memory(monkeypatch):
    # A GNU long-name member declares 1 GiB of name data; the reader would
    # allocate it if the stream really held that much.
    monkeypatch.setattr(archive, "MAX_INFLATED_BYTES", 1024 * 1024)
    raw = raw_header(b"././@LongLink", 1 << 30, kind=b"L") + b"a" * (4 * 1024 * 1024)
    with pytest.raises(ValueError):
        archive.validate_archive(gzip.compress(raw))


def test_filter_matches_sforge_rules():
    files = [
        "candidates/kernel_v001/submission.cu",
        "candidates/kernel_v001/__pycache__/x.pyc",
        "candidates/build/out.o",
        "candidates/my.auth.json",
        "FINAL_VERSION",
        "notes.md",
        "tools/run_one.sh",
        "transfer_abi.h",
    ]
    allowed = archive.filter_files(
        files,
        ["candidates", "FINAL_VERSION", "notes.md"],
        [".git/", "*.auth.json", "build/", "tools/", "transfer_abi.h", "__pycache__/"],
    )
    assert allowed == ["candidates/kernel_v001/submission.cu", "FINAL_VERSION", "notes.md"]


def test_dot_submit_path_allows_everything_not_excluded():
    assert archive.filter_files(["a/b", "c"], ["."], ["c"]) == ["a/b"]
