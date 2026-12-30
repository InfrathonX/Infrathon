#!/usr/bin/env python3
"""Launcher for the vendored runtime: ``run.py {server|drain|final|reviewer} [args]``.

The image does not put the runtime on ``PYTHONPATH`` (candidate code must not
inherit it), so this file adds its own directory explicitly.
"""

import os
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main() -> int:
    if len(sys.argv) < 2 or sys.argv[1] not in ("server", "drain", "final", "reviewer"):
        print(__doc__, file=sys.stderr)
        return 2
    sys.path.insert(0, HERE)
    command, argv = sys.argv[1], sys.argv[2:]
    if command == "server":
        from infrathon_runtime.server import main as entry
    elif command == "drain":
        from infrathon_runtime.drain import main as entry
    elif command == "reviewer":
        from infrathon_runtime.reviewer import main as entry
    else:
        from infrathon_runtime.final import main as entry
    return entry(argv)


if __name__ == "__main__":
    sys.exit(main())
