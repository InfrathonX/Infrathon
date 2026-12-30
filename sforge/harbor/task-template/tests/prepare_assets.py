#!/usr/bin/env python3
"""Stage and verify this Harbor task's external inputs. No credentials enter the task."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

import upstream_assets as assets

HERE = Path(__file__).resolve().parent
PORT = json.loads((HERE / "port.json").read_text())
TASK = PORT["slug"]


def asset_root(override=None):
    value = override or os.environ.get("INFRATHON_ASSETS_ROOT")
    if not value and Path(".env.local").is_file():
        from dotenv import dotenv_values
        value = dotenv_values(".env.local").get("INFRATHON_ASSETS_ROOT")
    path = Path(value or "~/.cache/infrathon/assets").expanduser().resolve()
    if path.is_relative_to(HERE.parent):
        raise ValueError("Use a private assets directory outside the task.")
    return path


def hardware(override=None):
    name = override or os.environ.get("INFRATHON_HARDWARE")
    if name:
        if name not in assets.HARDWARE_TYPES:
            raise ValueError(f"Unsupported hardware {name}")
        return name
    # Unknown hardware matters only where the inputs or limits depend on it.
    return assets.detect_hardware() or (None if PORT.get("by_hardware") else "h100-94gb-400w")


def prepare(root, hw, *, download=False, source=None, full=False):
    if download and source:
        raise ValueError("Choose one source.")
    if source:
        directory = Path(source).expanduser().resolve()
        if not (directory / TASK).is_dir():
            raise ValueError(f"Expected {directory}/{TASK}/ (a copy of the dataset layout).")
        os.environ["INFRATHON_ASSETS_SOURCE"] = str(directory)
    if download or source:
        if download:
            os.environ.pop("INFRATHON_ASSETS_SOURCE", None)
        if (HERE / "prepare_extra.py").is_file():
            import prepare_extra
            getattr(prepare_extra, "requirements", lambda _: None)(root)
        root.mkdir(mode=0o700, parents=True, exist_ok=True)
        if os.getuid() == assets.AGENT_UID and any(
                item.get("owner") == "root" for item in assets.load_manifest(TASK)["assets"]):
            # Candidate code runs under this uid, so a container of the Judge image
            # hands the private inputs to root.
            subprocess.run(["docker", "pull", PORT["judge_image"]], check=True)
        assets.fetch(TASK, root, hw, image=PORT["judge_image"])
    problems = assets.check(TASK, root, hardware=hw, full=full)
    if problems:
        raise ValueError("\n".join(problems[:8]) + "\nSee tests/prepare_assets.py --help")
    if (HERE / "prepare_extra.py").is_file():
        subprocess.run([sys.executable, str(HERE / "prepare_extra.py"), str(root), hw],
                       check=True, timeout=PORT.get("prepare_timeout", 7200))
    print(f"Verified {TASK} ({hw}).")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, help="Assets root, outside the task")
    p.add_argument("--hardware", choices=assets.HARDWARE_TYPES)
    p.add_argument("--full", action="store_true", help="Re-hash large directories")
    p.add_argument("--list", action="store_true", help="List required inputs without preparing them")
    source = p.add_mutually_exclusive_group()
    source.add_argument("--download", action="store_true", help="Fetch missing data from pinned sources")
    source.add_argument("--from-dir", type=Path,
                        help="Local Infrathon dataset root. External model repositories use the HF cache.")
    args = p.parse_args()
    if args.list:
        print(f"{TASK} · ~{PORT['input_bytes']:,} bytes for one hardware profile, before cache reuse")
        items = assets.load_manifest(TASK)["assets"]
        if args.hardware:
            items = assets.for_hardware(items, args.hardware, TASK)
        for item in items:
            origin = item["source"]
            print(item["consumer"], item["path"], item.get("size", "?"),
                  origin["kind"], origin.get("repo_id", ""))
        return
    prepare(asset_root(args.root), hardware(args.hardware), download=args.download, source=args.from_dir,
            full=args.full)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, assets.AssetError, subprocess.SubprocessError) as exc:
        sys.exit(f"Asset preparation failed: {exc}")
