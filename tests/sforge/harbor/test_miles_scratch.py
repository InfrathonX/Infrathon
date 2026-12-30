"""The large Miles scratch mount belongs to the interactive Judge alone."""

from infrathon_runtime import reset
import pytest
import yaml

from _harbor_support import TASKS


MOUNT = "70 15 0:67 / /scratch rw,nosuid,nodev,relatime - tmpfs tmpfs rw,size=100663296k"


@pytest.mark.parametrize("mounts", [
    [],
    [MOUNT, MOUNT],
    [MOUNT.replace("/ /scratch", "/host /scratch")],
    [MOUNT.replace("tmpfs tmpfs", "ext4 /dev/vda")],
    [MOUNT.replace("rw,nosuid,nodev", "rw")],
    [MOUNT, MOUNT.replace("/scratch ", "/scratch/input ")],
    ["broken"],
])
def test_scratch_rejects_unknown_mounts(mounts):
    with pytest.raises(RuntimeError):
        reset._require_private_scratch(mounts)


def test_clear_scratch_does_not_expand_to_other_tasks(monkeypatch):
    monkeypatch.delenv("INFRATHON_MILES_SCRATCH", raising=False)
    monkeypatch.setattr(reset, "_clear_children", lambda *_: pytest.fail("unowned path"))
    reset._release_miles_scratch()
    monkeypatch.setenv("INFRATHON_MILES_SCRATCH", "1")
    monkeypatch.setattr(reset, "_acts_in_judge", lambda: False)
    with pytest.raises(RuntimeError, match="private Judge"):
        reset._release_miles_scratch()
    reset._require_private_scratch([MOUNT])


def test_dedicated_volatile_storage_is_opt_in():
    tasks = TASKS
    selected = []
    for f in tasks.glob("*/*/docker-compose.yaml"):
        services = yaml.safe_load(f.read_text())["services"]
        for name, service in services.items():
            if service.get("environment", {}).get("INFRATHON_MILES_SCRATCH") == "1":
                assert f.parent.name == "environment" and name == "judge"
                assert any(v.startswith("/scratch:") for v in service["tmpfs"])
                selected.append(f.parents[1].name)
    assert sorted(selected) == sorted(t.name for t in tasks.glob("miles-*"))
    assert len(selected) == 5
