"""Verify direct NVLink when the host-wide topology matrix is unavailable."""
import re
import subprocess
import sys


_PCI = r"[0-9a-fA-F]{4,8}:[0-9a-fA-F]{2}:[0-9a-fA-F]{2}\.[0-7]"


def _query(*args):
    result = subprocess.check_output(["nvidia-smi", *args], text=True, timeout=12)
    return re.sub(r"\x1b\[[0-9;]*m", "", result)


def _bus(index):
    result = _query("-i", str(index), "--query-gpu=index,pci.bus_id", "--format=csv,noheader,nounits")
    match = re.fullmatch(rf"(\d+),\s*({_PCI})", result.strip())
    if not match or int(match[1]) != index:
        raise RuntimeError(f"Cannot identify PCI address for GPU {index}")
    return match[2].lower()


def _links(index, flag):
    listing = _query("nvlink", "-i", str(index), flag)
    if re.findall(r"^GPU\s+(\d+):", listing, re.M) != [str(index)]:
        raise RuntimeError(f"Ambiguous NVLink query for GPU {index}")
    links = {}
    for number, value in re.findall(r"^\s*Link\s+(\d+):[ \t]*(.+)$", listing, re.M):
        if number in links:
            raise RuntimeError(f"Duplicate NVLink entry for GPU {index}")
        links[number] = value.strip()
    return links


def _active_links(index, peer_bus):
    remote = _links(index, "-p")
    status = _links(index, "-s")
    active = 0
    for number, address in remote.items():
        speed = re.fullmatch(r"(\d+(?:\.\d+)?)\s+GB/s", status.get(number, ""))
        if address.lower() == peer_bus and speed and float(speed[1]) > 0:
            active += 1
    return active


def verify(a, b):
    """Require reciprocal, live physical links. An unreadable matrix alone proves nothing."""
    left, right = _bus(a), _bus(b)
    if left == right:
        raise RuntimeError("GPU pair resolved to the same PCI address")
    forward = _active_links(a, right)
    reverse = _active_links(b, left)
    if not forward or forward != reverse:
        raise RuntimeError(f"Could not verify active reciprocal NVLink for GPUs {a},{b}")
    print(f"Miles verified {forward} direct NVLinks between GPUs {a},{b} using PCI addresses",
          file=sys.stderr, flush=True)
    return True
