"""Command line for the Harbor export: ``sforge-harbor``."""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from . import export as exporter
from .inventory import inventory


def _list(args):
    source = args.source or exporter.pinned_source()
    rows = inventory(source)
    print(f"{'launcher':27} {'hours':>5}  directory under tasks/latest")
    for row in rows:
        print(f"{row['launcher']:27} {row['budget_hours']:5}  {row['task']}")
    print(f"{len(rows)} tasks")


def _export(args):
    count, changes = exporter.export(args.out, args.task, args.source, args.check)
    print(f"{count} tasks, {len(changes)} changed files")
    unexpected = [s for s in changes if s.startswith("unexpected file: ")]
    if any(s.startswith("executable bits differ: ") for s in changes) and args.check:
        print("Check extraction permissions or umask.", file=sys.stderr)
    if (args.check and changes) or unexpected:
        sys.exit("\n".join((changes if args.check else unexpected)[:30]))


def main(argv=None):
    parser = argparse.ArgumentParser(prog="sforge-harbor", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    source = dict(type=Path, help=f"Infrathon tree at {exporter.RELEASE[:12]} "
                                  "(default: taken from this checkout's git history)")
    listing = commands.add_parser("list", help="show the tasks that can be exported")
    listing.add_argument("--source", **source)
    listing.set_defaults(run=_list)
    export = commands.add_parser("export", help="write Harbor task directories")
    export.add_argument("--out", type=Path, required=True, help="directory that receives one folder per task")
    export.add_argument("--task", action="append", default=[],
                        help="launcher name or task directory name (repeatable; default: all)")
    export.add_argument("--source", **source)
    export.add_argument("--check", action="store_true", help="compare with --out without writing")
    export.set_defaults(run=_export)
    args = parser.parse_args(argv)
    try:
        args.run(args)
    except (KeyError, TypeError, ValueError, OSError, subprocess.SubprocessError) as exc:
        sys.exit(f"sforge-harbor: {exc}")


if __name__ == "__main__":
    main()
