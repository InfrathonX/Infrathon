"""Prepare read-only Quant VideoGen mounts for the unprivileged Work and Judge users."""
import errno
import json
import os
from pathlib import Path
import shutil
import stat
import subprocess
import sys
import tempfile

import upstream_assets as assets

HERE = Path(__file__).resolve().parent
VIEWS = ".infrathon-quant"
STAGING = Path("public/staging")


def selected_files(task, port, manifest):
    """Intersect verified public assets with the actual volume roots.

    A volume can contain multiple assets or only one subdirectory of an
    asset. Git and HF download records are outside the pinned file lists.
    """
    mounts = set()
    for entry in port["inputs"]:
        path = Path(entry["path"])
        if not path.is_relative_to(VIEWS):
            continue
        mount = path.relative_to(VIEWS)
        if ".." in mount.parts or not mount.is_relative_to(STAGING) or mount == STAGING:
            raise ValueError("Invalid public Quant mount")
        mounts.add(mount)
    files, populated = set(), set()
    for asset in manifest:
        root = Path(asset["path"])
        if not root.is_relative_to(STAGING) or asset["consumer"] == "maintainers":
            continue
        if ".." in root.parts or (task / root).resolve(strict=True) != task / root:
            raise ValueError("Unsafe public asset path")
        paths = [root]
        if assets.is_tree(asset):
            paths = [root / name for name in assets.tree_files(task / root, exclude=assets._records(asset))]
        for path in paths:
            for mount in mounts:
                if path.is_relative_to(mount):
                    files.add(path)
                    populated.add(mount)
    if not mounts or populated != mounts:
        raise ValueError("Missing public files for a Quant mount")
    return files


def validate(task, view, files):
    """Reject stale data and extra files before Docker is allowed to mount it."""
    expected = set(files)
    for path in files:
        expected.update(p for p in path.parents if p != Path("."))
    if view.is_symlink() or not view.is_dir():
        raise ValueError("Expected a local Quant mount directory")
    if {p.relative_to(view) for p in view.rglob("*")} != expected:
        raise ValueError("Unexpected items in Quant mount directory")
    for path in expected:
        dst = view / path
        mode = dst.lstat().st_mode
        if path not in files:
            if not stat.S_ISDIR(mode) or mode & 0o005 != 0o005:
                raise ValueError("Unreadable Quant mount directory")
            continue
        src = task / path
        if not stat.S_ISREG(mode) or not mode & 0o004:
            raise ValueError("Unreadable Quant input")
        if not dst.samefile(src) and assets.sha256_file(src) != assets.sha256_file(dst):
            raise ValueError("Quant mount differs from verified input")


def materialize(task, files):
    """Never change permissions on the user's cache, including its hard links."""
    private = task / VIEWS
    private.mkdir(mode=0o700, exist_ok=True)
    info = private.lstat()
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
        raise ValueError("Quant mounts require a private directory owned by the current user")
    view = private / "public"
    if view.exists() or view.is_symlink():
        validate(task, private, files)
        return
    with tempfile.TemporaryDirectory(dir=private, prefix=".building-") as directory:
        temporary = Path(directory)
        pending = []
        for path in sorted(files):
            src, dst = task / path, temporary / path
            mode = src.lstat().st_mode
            if not stat.S_ISREG(mode) or src.resolve() != src or path.parts[:2] != STAGING.parts:
                raise ValueError("Expected regular public files")
            dst.parent.mkdir(parents=True, exist_ok=True)
            if mode & 0o004:
                try:
                    os.link(src, dst, follow_symlinks=False)
                    continue
                except OSError as exc:
                    if exc.errno not in (errno.EPERM, errno.EMLINK, errno.EXDEV, errno.EOPNOTSUPP):
                        raise
            pending.append((src, dst))
        needed = sum(src.stat().st_size for src, _ in pending)
        if needed > shutil.disk_usage(temporary).free:
            raise ValueError(f"Quant mounts need {needed:,} additional bytes for private copies. "
                             "Choose an assets root on a larger disk.")
        for src, dst in pending:
            shutil.copyfile(src, dst)
            dst.chmod(0o755 if src.stat().st_mode & 0o111 else 0o644)
        for path in temporary.rglob("*"):
            if path.is_dir():
                path.chmod(0o755)
        validate(task, temporary, files)
        (temporary / "public").rename(view)


def main(root):
    port = json.loads((HERE / "port.json").read_text())
    slug = port["slug"]
    task = root.resolve(strict=True) / slug
    if task.is_symlink() or not task.is_dir():
        raise ValueError("Expected a local task asset directory")
    release = task / "judge/h100_scratch_v4_release.json"
    result = subprocess.check_output([sys.executable, "-I", HERE / "judge_plan.py", release,
                                      HERE / "plan_limits.json", "6", "300"], text=True, timeout=20)
    if result.split() != ["24", "336g", "11260", "11560"]:
        raise ValueError("Release changed. Check the CPU, RAM and timeout plan before running.")
    files = selected_files(task, port, assets.load_manifest(slug)["assets"])
    materialize(task, files)


if __name__ == "__main__":
    try:
        main(Path(sys.argv[1]))
    except (OSError, ValueError, assets.AssetError, subprocess.SubprocessError) as exc:
        sys.exit(f"Quant input check failed: {exc}")
