"""GPU idle attestation.

Throughput measured while another process uses the same card is not a valid
score. Before every evaluation check device memory and compute contexts.
An idle-looking card can still have a paused CUDA client. Only aggregate
counts per visible UUID are recorded, never another user's PID or command.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import time
from typing import Any, Dict, List, Optional, Tuple

MODES = ("enforce", "warn", "off")


def check_mode() -> str:
    mode = os.environ.get("INFRATHON_GPU_IDLE_CHECK", "enforce").strip().lower()
    return mode if mode in MODES else "enforce"


def query() -> Optional[List[Dict[str, Any]]]:
    """Return per-GPU memory and compute counts, or None on incomplete data."""
    binary = shutil.which("nvidia-smi")
    if binary is None:
        return None
    try:
        result = subprocess.run(
            [binary, "--query-gpu=index,uuid,name,memory.used,memory.total",
             "--format=csv,noheader,nounits"],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=30,
        )
        if result.returncode != 0:
            return None
        clients = subprocess.run(
            [binary, "--query-compute-apps=gpu_uuid", "--format=csv,noheader,nounits"],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=10,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if clients.returncode != 0:
        return None
    active = [s.strip() for s in clients.stdout.decode("utf-8", "replace").splitlines() if s.strip()]
    if any(not s.startswith(("GPU-", "MIG-")) for s in active):
        return None
    gpus: List[Dict[str, Any]] = []
    for line in result.stdout.decode("utf-8", "replace").splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) != 5 or not parts[1].startswith(("GPU-", "MIG-")):
            return None
        try:
            gpus.append({
                "index": int(parts[0]),
                "uuid": parts[1],
                "name": parts[2],
                "memory_used_mib": int(parts[3]),
                "memory_total_mib": int(parts[4]),
                "compute_clients": active.count(parts[1]),
            })
        except ValueError:
            return None
    return gpus or None


def is_idle(gpus: Optional[List[Dict[str, Any]]], threshold_mib: int) -> bool:
    return bool(gpus) and all(
        g["memory_used_mib"] <= threshold_mib and g.get("compute_clients") == 0
        for g in gpus
    )


def wait_idle(threshold_mib: int, timeout_seconds: float) -> Tuple[bool, Optional[List[Dict[str, Any]]]]:
    deadline = time.monotonic() + max(0.0, timeout_seconds)
    while True:
        gpus = query()
        if is_idle(gpus, threshold_mib):
            return True, gpus
        if time.monotonic() >= deadline:
            return False, gpus
        time.sleep(2.0)


def describe(gpus: Optional[List[Dict[str, Any]]]) -> str:
    if gpus is None:
        return "GPU state could not be read"
    return ", ".join(
        f"GPU {g['index']}: {g['memory_used_mib']} MiB used of {g['memory_total_mib']}, "
        f"{g.get('compute_clients', 'unknown')} compute clients" for g in gpus
    )
