"""Reproduce a dataset imported on a host with umask 077, without downloading models."""
import errno
import importlib.util
import json
import os
from pathlib import Path
import stat
import sys
from types import SimpleNamespace

import pytest

from _harbor_support import EXTRAS, TASKS

TASK, = TASKS.glob("quant-video*")


@pytest.fixture
def quant(monkeypatch):
    path = TASK / "tests/prepare_extra.py"
    assert path.read_bytes() == (EXTRAS / "quant_inputs.py").read_bytes()
    monkeypatch.syspath_prepend(str(path.parent))
    monkeypatch.delitem(sys.modules, "upstream_assets", raising=False)
    spec = importlib.util.spec_from_file_location("quant_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def fixture(task, quant):
    def write(name, mode=0o600):
        file = task / "public/staging" / name
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(name)
        file.chmod(mode)
        return file

    public = write("assets/lang/weights")
    write("assets/lang/ok", 0o644)
    write("assets/lang/tool", 0o700)
    write("assets/lang/.cache/huggingface/record")
    write("assets/git/model/block/data")
    write("assets/git/model/.git/config")
    write("assets/git/model/unused/data")
    write("assets/url/emb.pt")
    write("development/build")
    write("assets/extra")
    (task / "public/staging/assets").chmod(0o700)
    inputs = [dict(path=quant.VIEWS + "/public/staging/" + key)
              for key in ("assets/lang", "assets/git/model/block", "assets/url")]
    inputs.extend([dict(path="hw/{hardware}/judge/hidden"), dict(path="hw/{hardware}/public-eval")])
    manifest = [
        dict(path="public/staging/assets/lang/", consumer="work", source=dict(kind="hf", layout="local-dir")),
        dict(path="public/staging/assets/git/model/", consumer="judge", source=dict(kind="git")),
        dict(path="public/staging/assets/url/emb.pt", consumer="work+judge", source=dict(kind="url")),
        dict(path="public/staging/development/", consumer="maintainers", source=dict(kind="git")),
        dict(path="judge/private/", consumer="judge", source=dict(kind="infrathon-dataset")),
    ]
    files = quant.selected_files(task, {"inputs": inputs}, manifest)
    assert files == {Path("public/staging/assets") / sub for sub in (
        "lang/weights", "lang/ok", "lang/tool", "git/model/block/data", "url/emb.pt")}
    return public, files


def test_real_mounts_separate_hidden_and_public_data(quant):
    port = json.loads((TASK / "tests/port.json").read_bytes())
    folders = [item for item in port["inputs"] if item["path"].startswith(quant.VIEWS + "/public/staging/")]
    assert len(folders) == 12
    assert all(item["root"] == "asset" for item in folders)
    assert {item["target"] for item in port["inputs"] if item not in folders} == {"/eval/public", "/eval/hidden"}
    assert all(item["roles"] == ["judge"] for item in folders if item["target"].startswith("/models/hidden/"))


def test_restricted_import_does_not_change_source_or_follow_shared_links(quant, tmp_path):
    task = tmp_path / "task"
    src, files = fixture(task, quant)
    other = tmp_path / "shared"
    other.hardlink_to(src)
    original = {p: (p.stat().st_mode, p.read_bytes()) for p in task.rglob("*") if p.is_file()}
    old = os.umask(0o077)
    try:
        quant.materialize(task, files)
        quant.materialize(task, files)
    finally:
        os.umask(old)
    view = task / quant.VIEWS
    assert stat.S_IMODE(view.stat().st_mode) == 0o700
    assert set(p.relative_to(view) for p in view.rglob("*") if p.is_file()) == files
    assert stat.S_IMODE(other.stat().st_mode) == 0o600
    assert not (view / src.relative_to(task)).samefile(src)
    assert (view / "public/staging/assets/lang/ok").samefile(src.with_name("ok"))
    assert stat.S_IMODE((view / "public/staging/assets/lang/tool").stat().st_mode) == 0o755
    for p, before in original.items():
        assert (p.stat().st_mode, p.read_bytes()) == before


@pytest.mark.parametrize("problem", ["link", "mode", "extra", "missing", "changed", "readable_parent"])
def test_stale_mount_fails_before_starting_containers(quant, tmp_path, problem):
    src, files = fixture(tmp_path, quant)
    quant.materialize(tmp_path, files)
    view = tmp_path / quant.VIEWS
    file = view / src.relative_to(tmp_path)
    if problem == "link":
        file.unlink()
        file.symlink_to(src)
    elif problem == "mode":
        file.parent.chmod(0o700)
    elif problem == "extra":
        file.with_name("extra").touch()
    elif problem == "missing":
        file.unlink()
    elif problem == "changed":
        file.write_text("different data")
    else:
        view.chmod(0o755)
    with pytest.raises(ValueError):
        quant.materialize(tmp_path, files)


def test_fallback_copy_checks_space_and_aborts_without_partial_view(quant, tmp_path, monkeypatch):
    src, files = fixture(tmp_path, quant)

    def unavailable(*args, **kwargs):
        raise OSError(errno.EXDEV, "No hard links")

    monkeypatch.setattr(quant.os, "link", unavailable)
    monkeypatch.setattr(quant.shutil, "disk_usage", lambda _: SimpleNamespace(free=0))
    with pytest.raises(ValueError, match="additional bytes"):
        quant.materialize(tmp_path, files)
    assert not list((tmp_path / quant.VIEWS).iterdir())
    assert stat.S_IMODE(src.stat().st_mode) == 0o600
    monkeypatch.setattr(quant.shutil, "disk_usage", lambda _: SimpleNamespace(free=2**20))
    quant.materialize(tmp_path, files)
    for path in files:
        assert not (tmp_path / path).samefile(tmp_path / quant.VIEWS / path)


def test_refuse_external_paths_and_empty_mounts(quant, tmp_path):
    src, files = fixture(tmp_path, quant)
    for path in ["public/staging", "public/staging/../private", "public/staging/unknown", "judge/hidden"]:
        with pytest.raises(ValueError):
            quant.selected_files(tmp_path, dict(inputs=[dict(path=quant.VIEWS + "/" + path)]), [])
    outside = tmp_path / "other"
    outside.write_text("not mounted")
    src.unlink()
    src.symlink_to(outside)
    with pytest.raises(ValueError):
        quant.materialize(tmp_path, files)
    assert not list((tmp_path / quant.VIEWS).iterdir())
