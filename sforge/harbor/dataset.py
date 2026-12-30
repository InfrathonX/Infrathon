"""The dataset that lists the exported tasks on Harbor Hub: ``dataset.toml``, its page and the license."""
import hashlib
import json

from .ports.guide import gpu_columns, size_label, texts
from .ports.layout import ORGANIZATION, VERSION, render

NAME = "infrathon"
HUB = "https://hub.harborframework.com/orgs"


def digest(folder):
    """Harbor's digest of a task package: path and SHA-256 of every packaged file, in path order."""
    outer = hashlib.sha256()
    for path in sorted(p.relative_to(folder).as_posix() for p in folder.rglob("*")
                       if p.is_file() and p.name != ".gitignore" and "__pycache__" not in p.parts):
        outer.update(f"{path}\0{hashlib.sha256((folder / path).read_bytes()).hexdigest()}\n".encode())
    return "sha256:" + outer.hexdigest()


def write_dataset(out, rows, source, release):
    """Needs the task directories in ``out``."""
    ports = {row["task"]: json.loads((out / row["task"] / "tests/port.json").read_text()) for row in rows}
    order = {"operator": 0, "module": 1, "system": 2}
    rows = sorted(rows, key=lambda r: (order[r["level"].split()[1]], r["level"], r["task"]))
    lines = []
    for r in rows:
        port = ports[r["task"]]
        work, judge = gpu_columns(port["gpus"])
        size = size_label(port["input_bytes"]).replace(" ", chr(0xa0))
        lines.append(f"| [{r['task']}]({HUB}/{ORGANIZATION}/tasks/{r['task']}) | {r['level']} | "
                     f"{r['budget_hours']}\u00a0h | {work} | {judge} | {size} |")
    page = render("../dataset-README.md", organization=ORGANIZATION, dataset=NAME, release=release,
                  tasks="\n".join(lines))
    (out / "README.md").write_text(page, encoding="utf-8")
    (out / "LICENSE").write_bytes((source / "LICENSE").read_bytes())
    head = {"name": f"{ORGANIZATION}/{NAME}", "version": VERSION, "description": texts()["dataset"]["description"]}
    lines = ['schema_version = "1.0"', "", "[dataset]"]
    lines += [f"{key} = {json.dumps(value, ensure_ascii=False)}" for key, value in head.items()]
    lines += ['authors = [{ name = "The Infrathon authors" }]',
              'keywords = ["infrathon", "gpu", "h100", "ai-infrastructure", "performance", "long-horizon"]']
    for row in sorted(rows, key=lambda r: r["task"]):
        lines += ["", "[[tasks]]", f'name = "{ORGANIZATION}/{row["task"]}"', f'digest = "{digest(out / row["task"])}"']
    lines += ["", "[[files]]", 'path = "LICENSE"',
              f'digest = "sha256:{hashlib.sha256((out / "LICENSE").read_bytes()).hexdigest()}"']
    (out / "dataset.toml").write_text("\n".join(lines) + "\n", encoding="utf-8")
