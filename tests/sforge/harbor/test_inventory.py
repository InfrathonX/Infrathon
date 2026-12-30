"""The source inventory reads literal values and never runs a launcher or task script."""
import json

import pytest

from sforge.harbor.inventory import inventory

ALIAS = "standalone-kgrouped-wgrad"
SLUG = "example-v1"


def put(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


@pytest.fixture
def upstream(tmp_path):
    root = tmp_path / "source"
    task = root / "tasks/latest" / SLUG
    put(root / "README.md", f"| [`{SLUG}`](tasks/latest/{SLUG}) | [`launch/{ALIAS}/`](launch/{ALIAS}) | "
                            "inference operator | 12 h | 1 + 1 |\n")
    put(root / "launch/README.md", f"| `{ALIAS}/` | `{SLUG}` | 2: 1 Work + 1 Judge | flags | 12 h | 1 |\n")
    # No launcher or task code should run during inspection.
    put(root / "launch" / ALIAS / "run.sh", f'touch "{tmp_path}/ran"\nexport TASK_TIMEOUT="43200"\n')
    put(task / "scripts/run_fixed_budget.sh",
        'TASK_TIMEOUT="${TASK_TIMEOUT:-7200}"\nEVAL_INTERVAL="${EVAL_INTERVAL:-1800}"\n'
        'SUBMISSION_COOLDOWN="${SUBMISSION_COOLDOWN:-300}"\n'
        'run --submission-cooldown "${SUBMISSION_COOLDOWN}"\n')
    put(task / "tasks/sample.json", json.dumps({
        "task_id": "sample", "cwd": "/lab", "submit_paths": ["candidates", "FINAL_VERSION"],
        "submit_exclude": ["tests/"], "work": {"agent_query": "Write a kernel.", "specs_dir": "/lab",
                                               "cpu_limit": 8, "mem_limit": "32g"},
        "judge": {"eval_timeout": 4800, "parser": "structured_json", "selection": "valid_then_score",
                  "eval_cmd": "judge", "score_direction": "maximize", "private_artifact_path": "/logs/proof",
                  "cpu_limit": 8, "mem_limit": "32g"},
    }))
    put(task / "assets/manifest.json", json.dumps({
        "task_directory": SLUG, "assets": [{"consumer": "judge", "path": "judge/edge_cases.json"}],
    }))
    put(task / "images/judge/Dockerfile", "WORKDIR /judge\n")
    put(task / "images/work/Dockerfile", "COPY hook.sh /lab/.sforge/prepare_submit.sh\n")
    put(task / "llm_judge/POLICY.md", "Use normal admission.\n")
    put(task / "oracle/FINAL_VERSION", "3\n")
    put(task / "oracle/forced_judge/Dockerfile", "FROM scratch\n")
    put(task / "baseline/FINAL_VERSION", "1\n")
    put(task / "baseline/candidates/kernel_v001/submission.py", "pass\n")
    return root


def test_manual_cooldown_and_budget_are_read_without_execution(upstream):
    info, = inventory(upstream)
    assert (info["cooldown"], info["budget_hours"], info["level"]) == (300, 12, "inference operator")
    assert info["judge_workdir"] == "/judge" and info["pre_submit_hook"] == "/lab/.sforge/prepare_submit.sh"
    assert info["reference"]["candidate"] == "baseline/candidates/kernel_v001/submission.py"
    assert info["reference"]["forced_judge"] is True
    assert not (upstream.parent / "ran").exists()
    assert inventory(upstream, ALIAS) == inventory(upstream, SLUG) == [info]


def test_selector_and_frozen_cooldown_are_rechecked(upstream):
    task = upstream / "tasks/latest" / SLUG
    launch = upstream / "launch"
    (launch / ALIAS).rename(launch / "standalone-fp8")
    put(launch / "README.md", (launch / "README.md").read_text().replace(ALIAS, "standalone-fp8"))
    put(task / "oracle/ADMISSIBLE_VERSION", "2")
    put(task / "oracle/candidates/kernel_v002/submission.py", "pass\n")
    put(task / "scripts/run_fixed_budget.sh",
        'SUBMISSION_COOLDOWN="${POLICY_SUBMISSION_COOLDOWN}"\n'
        'run --submission-cooldown "${SUBMISSION_COOLDOWN}"\n')
    put(task / "workload_policy.json", '{"interactive":{"cooldown_seconds":1200.0}}')
    info, = inventory(upstream)
    assert info["cooldown"] == 1200
    assert info["reference"]["candidate"] == "oracle/candidates/kernel_v002/submission.py"
    put(task / "scripts/run_fixed_budget.sh", "run --submission-cooldown unknown\n")
    with pytest.raises(ValueError, match="cooldown"):
        inventory(upstream)


def test_judge_settings_without_a_mapping_are_reported(upstream):
    path = upstream / "tasks/latest" / SLUG / "tasks/sample.json"
    raw = json.loads(path.read_text())
    raw["judge"]["public_eval_cmd"] = "example"
    put(path, json.dumps(raw))
    assert inventory(upstream)[0]["unmapped_judge_keys"] == ["public_eval_cmd"]
