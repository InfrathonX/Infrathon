"""Request files and client-side packing."""
import importlib.util
import os
import tarfile
from importlib.machinery import SourceFileLoader

import pytest

from infrathon_runtime import server

CLIENT = os.path.join(os.path.dirname(server.__file__), "client.py")


def load_client():
    loader = SourceFileLoader("sforge_submit_client", CLIENT)
    spec = importlib.util.spec_from_loader(loader.name, loader)
    module = importlib.util.module_from_spec(spec)
    loader.exec_module(module)
    return module


def test_request_must_be_a_regular_file_of_the_expected_owner(tmp_path):
    request = tmp_path / "final_submission.tar.gz"
    request.write_bytes(b"data")
    assert server.read_request(str(request)) == b"data"
    assert server.read_request(str(request), owner_uid=os.getuid()) == b"data"
    with pytest.raises(ValueError, match="unexpected owner"):
        server.read_request(str(request), owner_uid=os.getuid() + 1)
    link = tmp_path / "link.tar.gz"
    link.symlink_to(request)
    with pytest.raises(ValueError):
        server.read_request(str(link))
    os.mkfifo(tmp_path / "fifo.tar.gz")
    with pytest.raises(ValueError, match="not a regular file"):
        server.read_request(str(tmp_path / "fifo.tar.gz"))


def test_client_excludes_directories_listed_with_a_trailing_slash(tmp_path):
    client = load_client()
    lab = tmp_path / "lab"
    (lab / "candidates" / "v1" / "build").mkdir(parents=True)
    (lab / "candidates" / "v1" / "kernel.cu").write_text("code")
    (lab / "candidates" / "v1" / "build" / "out.o").write_text("object")
    (lab / "FINAL_VERSION").write_text("1\n")
    config = {"cwd": str(lab), "submit_paths": ["candidates", "FINAL_VERSION", "notes.md"],
              "submit_exclude": ["build/", "__pycache__/"]}
    destination = tmp_path / "out.tar.gz"
    client.build_archive(config, str(destination))
    with tarfile.open(destination) as bundle:
        names = sorted(member.name for member in bundle if member.isfile())
    assert names == ["FINAL_VERSION", "candidates/v1/kernel.cu"]
