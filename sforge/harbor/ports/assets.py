"""``scripts/infrathon/assets.py`` for one downloaded task (``tests/upstream_assets.py``).

The script fetches and verifies a task's inputs in a repository checkout.  A
downloaded task has a single manifest next to the script, and its containers run
under another account, so an input only its owner can read counts as missing.
"""
from pathlib import Path

SCRIPT = "scripts/infrathon/assets.py"

UNREADABLE = '''def _unreadable_public_blob(path: Path, asset: dict) -> Path | None:
    """Check the mounted tree with the permissions of an unrelated container UID.

    Some Judge fixtures are explicitly readable by the worker. Only check the
    mounted subtree. Its host parent and private siblings must remain private.
    """
    if not is_tree(asset) or _owner_only(asset) or _cached(asset) or _records(asset):
        return None
    if path.stat().st_mode & 0o005 != 0o005:
        return path
    for child in path.rglob("*"):
        required = 0o005 if child.is_dir() else 0o004
        if child.stat().st_mode & required != required:
            return child
    return None


'''
CHECK = "def check(task: str, root: Path, hardware: str | None = None, full: bool = False) -> list[str]:\n"
MISSING = '            problems.append(f"{task}: {asset[\'path\']} missing or wrong sha256 at {target}")\n'
CHANGES = (
    ('    path = TASKS_ROOT / task / "assets" / "manifest.json"\n',
     '    path = Path(__file__).with_name("assets_manifest.json")\n'),
    ("                if not (from_cache or (follow_symlinks and not judge_only)):\n",
     "                # The image's agent usually has a different UID. Never chmod\n"
     "                # a shared blob, even when the container needs read access.\n"
     "                if judge_only or not follow or not origin.stat().st_mode & 0o004:\n"),
    (CHECK, UNREADABLE + CHECK),
    # The user's own cache can hold more of a repository than the task needs.
    ("import argparse\n", "import argparse\nimport fnmatch\n"),
    ("stamp: Path | None = None, follow_symlinks: bool = False) -> None:\n    \"\"\"Copy the directory",
     "stamp: Path | None = None, follow_symlinks: bool = False,\n"
     "                  patterns: list[str] | None = None) -> None:\n    \"\"\"Copy the directory"),
    ("        for name in tree_files(source, follow_symlinks=follow):\n",
     "        for name in tree_files(source, follow_symlinks=follow):\n"
     "            if patterns and not any(fnmatch.fnmatch(str(name), pattern) for pattern in patterns):\n"
     "                continue\n"),
    ("judge_only=False, from_cache=True, stamp=stamp)\n",
     "judge_only=False, from_cache=True, stamp=stamp,\n"
     "                          patterns=asset[\"source\"].get(\"allow_patterns\"))\n"),
    (MISSING, MISSING +
     "        elif blocked := _unreadable_public_blob(target, asset):\n"
     '            problems.append(f"{task}: {blocked} is not readable by the container user. "\n'
     '                            "Re-stage with tests/prepare_assets.py --download or --from-dir.")\n'),
    ("        if _current(target, asset, stamp):\n            _record_main_ref(asset)\n",
     "        if _current(target, asset, stamp) and not _unreadable_public_blob(target, asset):\n"
     "            _record_main_ref(asset)\n"),
)


def helper(source: Path) -> bytes:
    text = (source / SCRIPT).read_text(encoding="utf-8")
    for old, new in CHANGES:
        if text.count(old) != 1:
            raise ValueError(f"{SCRIPT} changed. Recheck {old.strip()!r}.")
        text = text.replace(old, new)
    return text.encode()
