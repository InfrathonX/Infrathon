"""READMEs, prompts and the dataset page: Infrathon's own text, true for the exported package."""
import json
import re
import tomllib

import pytest

from sforge.harbor.dataset import digest
from sforge.harbor.inventory import inventory
from sforge.harbor.ports.guide import introduction, texts
from sforge.harbor.ports.layout import ORGANIZATION, VERSION

from _harbor_support import EXTRAS, REPO, SOURCE, TASKS

ROWS = {row["launcher"]: row for row in inventory(SOURCE)}


def headings(text):
    return re.findall(r"^## (.*)$", re.sub(r"```.*?```", "", text, flags=re.S), re.M)


def task_table(readme):
    """Level, budget, Work GPUs and Judge GPUs of each task in a README's task table."""
    row = re.compile(r"^\| \[`?([\w-]+)`?\]\(.*?\| ((?:training|inference) \w+) \| (\d+ h) \| ([^|]+) \| ([^|]+) \|", re.M)
    return {name: cells for name, *cells in row.findall(readme.replace("\u00a0", " "))}


@pytest.mark.parametrize("alias", ROWS)
def test_readme_is_short_and_links_the_infrathon_readme(alias):
    source, task = SOURCE / "tasks/latest" / ROWS[alias]["task"], TASKS / ROWS[alias]["task"]
    readme, (title, intro) = (task / "README.md").read_text(), introduction(source)
    assert readme.startswith(f"# {title}\n\n{intro}\n") and intro
    assert headings(readme) == ["Run", "Notes", "License"]
    assert f"/tasks/latest/{source.name}#readme)" in readme
    assert len(readme.split()) < 800
    # The Hub shows plain Markdown only and drops HTML.
    prose = re.sub(r"```.*?```|`[^`]*`", "", readme, flags=re.S)
    assert not re.search(r"</?(?:p|img|a|br|div|details|summary|sub|sup)\b|@[a-z_]+@", prose)
    for target in re.findall(r"\]\(([^)#\s]+)", prose):
        assert target.startswith("https://") or (task / target).exists(), target


def test_gpu_columns_agree_everywhere():
    page, root = task_table((TASKS / "README.md").read_text()), task_table((REPO / "README.md").read_text())
    assert page == root and set(page) == {row["task"] for row in ROWS.values()}
    for task, (_, budget, work, judge) in page.items():
        assert f"| {work} | {judge} | {budget} |" in (TASKS / task / "README.md").read_text()


def test_descriptions_and_metadata():
    for alias, row in ROWS.items():
        config = tomllib.loads((TASKS / row["task"] / "task.toml").read_text())
        text = texts()["tasks"][alias]
        assert config["task"]["name"] == f"{ORGANIZATION}/{row['task']}" and config["task"]["version"] == VERSION
        assert config["task"]["description"] == text["description"] and len(text["description"]) <= 160
        assert config["metadata"]["score_unit"] == text["unit"]
        assert f"{config['metadata']['phase']} {config['metadata']['category']}" == row["level"]
    assert set(texts()["tasks"]) == set(ROWS)


@pytest.mark.parametrize("alias", ROWS)
def test_prompt_corrects_what_the_workspace_documents_get_wrong(alias):
    task = TASKS / ROWS[alias]["task"]
    prompt = (task / "instruction.md").read_text()
    notes = texts()["tasks"][alias].get("prompt", ())
    assert ("### This Environment" in prompt) == bool(notes)
    assert all(" ".join(note.split()) in prompt for note in notes)
    # Work has no such command unless the task's own image brings it.
    work = SOURCE / "tasks/latest" / ROWS[alias]["task"] / "images/work"
    documents = [p.read_text() for p in work.rglob("*.md")]
    if any("sforge-save-version" in text for text in documents) and not (work / "commands/sforge-save-version").exists():
        assert "no `sforge-save-version` command" in prompt
    if any("`/scratch`" in text for text in documents):
        assert alias.startswith("miles-")
        assert "memory-backed file system of 96 GiB" in prompt


def test_dataset_lists_every_task_with_the_digest_harbor_computes():
    data = tomllib.loads((TASKS / "dataset.toml").read_text())
    assert data["dataset"]["name"] == f"{ORGANIZATION}/infrathon"
    folders = {f"{ORGANIZATION}/{row['task']}": TASKS / row["task"] for row in ROWS.values()}
    assert {t["name"]: t["digest"] for t in data["tasks"]} == {name: digest(path) for name, path in folders.items()}
    assert (TASKS / "LICENSE").read_bytes() == (SOURCE / "LICENSE").read_bytes()
    page = (TASKS / "README.md").read_text()
    assert all(f"/orgs/{ORGANIZATION}/tasks/{row['task']})" in page for row in ROWS.values())
    assert not re.search(r"</?(?:p|img|a|br|div|details|summary)\b|@[a-z_]+@|\{hub\}", page)
    packager = pytest.importorskip("harbor.publisher.packager").Packager
    manifest = pytest.importorskip("harbor.models.dataset.manifest").DatasetManifest
    assert manifest.from_toml((TASKS / "dataset.toml").read_text()).task_count == 25
    for path in folders.values():
        assert digest(path) == "sha256:" + packager.compute_content_hash(path)[0]


def test_reviewer_gets_every_brief_the_policy_names():
    task = TASKS / ROWS["sdv2-pipeline"]["task"]
    brief = "/workspace/benchmark/runtime/sdv2_core/UPSTREAM_PROVENANCE.md"
    assert brief in (task / "tests/llm_judge/POLICY.md").read_text()
    copy = f"COPY --from=work {brief} /opt/infrathon/review/baseline{brief}\n"
    assert (task / "tests/Dockerfile").read_text().count(copy) == 1
    others = [r["task"] for a, r in ROWS.items() if a != "sdv2-pipeline"]
    assert all((TASKS / t / "tests/Dockerfile").read_text().count("COPY --from=work ") == 1 for t in others)


@pytest.mark.parametrize("alias,packages", [("kvpress-kv-eviction-scratch", ["pyarrow"]), (
    "kvzip-kv-scoring", ["pyarrow", "transformers", "tokenizers", "jinja2", "torch"])])
def test_missing_packages_are_reported_before_the_download(tmp_path, monkeypatch, alias, packages):
    import importlib.util
    import sys

    monkeypatch.syspath_prepend(str(TASKS / ROWS[alias]["task"] / "tests"))
    for key in ("upstream_assets", "prepare_extra"):
        monkeypatch.setitem(sys.modules, key, None)
        del sys.modules[key]
    spec = importlib.util.spec_from_file_location("prepare_extra", TASKS / ROWS[alias]["task"] / "tests/prepare_extra.py")
    extra = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(extra)
    assert (TASKS / ROWS[alias]["task"] / "tests/prepare_extra.py").read_bytes() == (EXTRAS / "kv_inputs.py").read_bytes()
    asked = []
    monkeypatch.setattr(extra.subprocess, "check_output", lambda cmd, **_: asked.append(cmd[3:]) or "pyarrow\n")
    with pytest.raises(ValueError, match="lacks pyarrow. Set INFRATHON_KV_PYTHON"):
        extra.requirements(tmp_path)
    assert asked == [packages]
    # The packages are needed once: finished inputs are only verified.
    judge = tmp_path / ROWS[alias]["task"] / "judge"
    judge.mkdir(parents=True)
    for name in ("final_items.jsonl.gz", "released_weights_fingerprint.pt"):
        (judge / name).touch()
    monkeypatch.setattr(extra.subprocess, "check_output", lambda cmd, **_: "")
    extra.requirements(tmp_path)


def test_serving_loopback_bypasses_the_proxy():
    import yaml

    compose = yaml.safe_load((TASKS / ROWS["concurrent-serving"]["task"] / "environment/docker-compose.yaml").read_text())
    environment = compose["services"]["main"]["environment"]
    assert environment["HTTP_PROXY"] == environment["https_proxy"] == "http://work-egress:3128"
    assert environment["NO_PROXY"] == environment["no_proxy"] == "127.0.0.1,localhost"
    assert json.dumps(compose["networks"]["work-internal"]).count("true")


@pytest.mark.parametrize("alias", ROWS)
def test_third_party_code_is_named_with_its_notices(alias):
    import yaml

    from sforge.harbor.shared import HERE

    task = TASKS / ROWS[alias]["task"]
    data = yaml.safe_load((HERE / "ports/third_party.yaml").read_text())
    text = (task / "tests/licenses/THIRD_PARTY_NOTICES.md").read_text()
    rows = data["tasks"].get(alias, [])
    for row in rows:
        assert list(task.glob(row["files"])), row["files"]
        assert f"`{row['files']}`" in text
        if "project" in row:
            origin = data["projects"][row["project"]]
            assert origin["commit"] in text and origin.get("copyright", "") in text
            if origin["license"] == "MIT License":
                assert data["mit"].strip() in text and origin["copyright"]
    assert ("no third-party code" in text) == (not rows)
