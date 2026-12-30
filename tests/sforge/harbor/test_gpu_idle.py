"""A paused CUDA context must not pass the Judge handoff."""
import subprocess

import pytest

from infrathon_runtime import gpu


def sample(monkeypatch, clients=b"", code=0):
    def run(args, **kwargs):
        assert kwargs["timeout"] <= 30
        if "--query-compute-apps=gpu_uuid" in args:
            return subprocess.CompletedProcess(args, code, stdout=clients)
        return subprocess.CompletedProcess(args, 0, stdout=(
            b"0, GPU-first, NVIDIA H100 NVL, 2, 95830\n"
            b"1, GPU-second, NVIDIA H100 NVL, 5, 95830\n"))
    monkeypatch.setattr(gpu.shutil, "which", lambda binary: binary)
    monkeypatch.setattr(gpu.subprocess, "run", run)
    return gpu.query()


@pytest.mark.parametrize("clients", [b"", b"GPU-unscheduled\n"])
def test_only_the_selected_devices_have_to_be_idle(monkeypatch, clients):
    devices = sample(monkeypatch, clients)
    assert gpu.is_idle(devices, 128)
    assert not gpu.is_idle(devices, 4)


def test_paused_compute_context_is_busy_even_with_spare_memory(monkeypatch):
    devices = sample(monkeypatch, b"GPU-second\nGPU-second\n")
    assert [d["compute_clients"] for d in devices] == [0, 2]
    assert not gpu.is_idle(devices, 1024)
    assert "2 compute clients" in gpu.describe(devices)


@pytest.mark.parametrize("clients,code", [(b"", 1), (b"[Not Supported]\n", 0)])
def test_unknown_client_count_never_counts_as_idle(monkeypatch, clients, code):
    assert sample(monkeypatch, clients, code) is None
    assert not gpu.is_idle(None, 128)
    assert not gpu.is_idle([], 128)
    assert not gpu.is_idle([{"memory_used_mib": 1}], 128)
