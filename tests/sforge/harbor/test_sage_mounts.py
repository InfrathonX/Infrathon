"""Pin the visibility of SageAttention's real activation layers in both Judges."""
import json
from pathlib import Path

import pytest
import yaml

from sforge.harbor.ports.profiles import mounts

from _harbor_support import TASKS


TASK, = TASKS.glob("sageattention-*")
TARGET = "/opt/sageattention_quant_attention_judge/fixtures/real_layers"


@pytest.mark.parametrize("task", [TASK, next(TASK.parent.glob("attn-qat-*"))], ids=["sage", "attn-qat"])
def test_private_build_verifies_just_the_case_file(task):
    manifest = json.loads((task / "tests/assets_manifest.json").read_text())
    case, = [a for a in manifest["assets"] if a["path"] == "judge/final_cases.json"]
    dockerfile = (task / "tests/Dockerfile").read_text()
    assert "from=private,source=final_cases.json,target=/mnt/inputs/final_cases.json,readonly" in dockerfile
    assert "from=private,target=/mnt/inputs" not in dockerfile
    assert f"'{case['sha256']}  final_cases.json' | sha256sum -c -" in dockerfile
    assert dockerfile.count("COPY --from=private ") == 1
    assert "COPY --from=private final_cases.json " in dockerfile
    assert "real_layers" not in dockerfile


def test_only_manifest_layers_appear_in_each_judge():
    manifest = json.loads((TASK / "tests/assets_manifest.json").read_text())
    port = json.loads((TASK / "tests/port.json").read_text())
    layers = [a["path"].rstrip("/") for a in manifest["assets"]
              if a["path"].startswith("judge/real_layers/") and a.get("readable") is True]
    assert len(set(layers)) == len(layers) == 10
    regenerated = {"launcher": port["launcher"]}
    work, judge = mounts(regenerated, manifest)
    assert work == []
    assert regenerated["inputs"] == port["inputs"]
    assert [x["path"] for x in port["inputs"]] == layers
    for entry, path in zip(port["inputs"], layers, strict=True):
        assert entry["root"] == "asset" and entry["roles"] == ["judge"]
        assert entry["target"] == f"{TARGET}/{Path(path).name}"
    for directory, role in (("environment", "judge"), ("tests", "main")):
        spec = yaml.safe_load((TASK / directory / "docker-compose.yaml").read_text())
        for entry in port["inputs"]:
            external = spec["volumes"][entry["name"]]
            assert external["external"] is True
            assert external["name"].startswith("${" + entry["variable"] + ":-")
        for name, service in spec["services"].items():
            actual = [v for v in service.get("volumes", []) if isinstance(v, dict)
                      and v.get("source", "").startswith("input-")]
            assert actual == (judge if name == role else [])
        assert role in spec["services"]
        assert all(v["read_only"] and v["volume"] == {"nocopy": True} for v in judge)


@pytest.mark.parametrize("entries", [
    [], ["dir/", "dir/"], ["../"], ["/"], ["a/b/"], ["a"], ["x:y/"], ["$HOME/"], ["bad\n/"],
])
def test_sage_does_not_mount_an_ambiguous_directory(entries):
    assets = [{"path": "judge/real_layers/" + n, "readable": True} for n in entries]
    with pytest.raises(ValueError, match="SageAttention"):
        mounts({"launcher": "sageattention-qattn"}, {"assets": assets})


@pytest.mark.parametrize("readable", [None, False, "true", 1])
def test_unmarked_layers_cannot_be_exposed(readable):
    item = {"path": "judge/real_layers/probe/"}
    if readable is not None:
        item["readable"] = readable
    with pytest.raises(ValueError, match="SageAttention"):
        mounts({"launcher": "sageattention-qattn"}, {"assets": [item]})


def test_attention_with_a_single_checked_tree_keeps_one_mount():
    other, = TASK.parent.glob("attn-qat-*")
    manifest = json.loads((other / "tests/assets_manifest.json").read_text())
    item, = [a for a in manifest["assets"] if a["path"].startswith("judge/real_layers")]
    assert item["path"] == "judge/real_layers/" and item["readable"] is True
    port = {"launcher": "attn-qat-train"}
    work, judge = mounts(port, manifest)
    assert not work and len(judge) == 1
    assert port["inputs"][0]["path"] == "judge/real_layers"
