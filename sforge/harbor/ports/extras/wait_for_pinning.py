"""Do not start Work or score a submission before the host verifies placement."""
import os
from pathlib import Path
import stat
import sys
import time

target = Path("/run/infrathon-miles-ready")
deadline = time.monotonic() + 90
while not target.exists():
    if time.monotonic() > deadline:
        sys.exit("No Miles placement attestation. Use the command from tests/setup_run.py")
    time.sleep(0.25)
receipt = target.lstat()
if not stat.S_ISREG(receipt.st_mode) or receipt.st_uid or receipt.st_mode & 0o077:
    sys.exit("Invalid placement acknowledgement")
scratch = Path("/scratch/tmp")
scratch.mkdir(mode=0o1777, exist_ok=True)
if not stat.S_ISDIR(scratch.lstat().st_mode) or scratch.lstat().st_uid:
    sys.exit("Unsafe Miles temporary directory")
scratch.chmod(0o1777)
os.execvp(sys.argv[1], sys.argv[1:])
