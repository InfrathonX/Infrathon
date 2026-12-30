"""The README of each exported task: how to run it with Harbor.

What the task is about comes from its Infrathon README; the rest of that README
is linked, not repeated.  ``texts.yaml`` holds what is specific to a task.
"""
import functools
import re
from pathlib import Path

import yaml

from .layout import ORGANIZATION, render

TEXTS = Path(__file__).with_name("texts.yaml")


@functools.lru_cache(maxsize=None)
def texts():
    return yaml.safe_load(TEXTS.read_text(encoding="utf-8"))


def size_label(size):
    for suffix, divisor in (("GB", 10**9), ("MB", 10**6), ("kB", 10**3)):
        if size >= divisor:
            return f"{size / divisor:.3g} {suffix}"
    return f"{size} B"


def introduction(src):
    """Title and first paragraphs of the task's Infrathon README."""
    title, _, rest = (src / "README.md").read_text(encoding="utf-8").partition("\n")
    return title.removeprefix("# ").strip(), rest.partition("\n## ")[0].strip()


def gpu_columns(plan):
    """GPUs of Work and of the Judge, as in the task table of Infrathon's README."""
    if plan["mode"] == "backend":
        return "0", "2 (vLLM backend)"
    return str(plan["work"]), f"the same {plan['judge']}" if plan["mode"] == "shared" else str(plan["judge"])


def gpu_sentence(plan):
    def indices(first, count):
        return f"`{','.join(map(str, range(first, first + count)))}`"

    work, judge = plan["work"], plan["judge"]
    return {
        "optional": f"The wizard asks for both. To share GPUs, enter the same indices (Work {indices(0, work)}, Judge "
                    f"{indices(0, work)}; the default). To separate them, enter different ones (Work "
                    f"{indices(0, work)}, Judge {indices(work, judge)}).",
        "separate": f"The two cannot share GPUs. Enter different indices in the wizard, for example Work "
                    f"{indices(0, work)} and Judge {indices(work, judge)}.",
        "shared": f"Work and the Judge always take turns on the same GPUs, so the wizard asks once ({indices(0, work)}).",
        "backend": "You start the vLLM backend yourself; every evaluation runs against it.",
    }[plan["mode"]] + " Supported are the H100 NVL 94 GB and the H100 SXM 80 GB."


def reference_sentence(text):
    reference = text.get("reference")
    if not reference:
        return ""
    minutes, unit = reference["minutes"], text["unit"]
    digits = max(len(str(reference[key]).partition(".")[2]) for key in ("submission", "final"))
    unit = f" {unit}" if len(unit) < 25 and "=" not in unit else f" ({unit})"
    return (f"On H100 NVL, the reference solution scored {reference['final']:.{digits}f}{unit} in "
            f"{f'{minutes} minutes' if minutes < 100 else f'{minutes / 60:.1f} hours'}.")


def wrapped(text, width=112):
    lines, line = [], ""
    for word in re.findall(r"(?:`[^`]*`|\S)+", text):
        if line and len(line) + 1 + len(word) > width:
            lines.append(line)
            line = word
        else:
            line = f"{line} {word}".strip()
    return "\n".join([*lines, line])


def paragraphs(items):
    text = "\n".join("- " + item.strip().replace("\n", "\n  ") for item in items)
    return re.sub(r"[ \t]+$", "", text, flags=re.M)


def describe(src, dst, port, row):
    text, plan = texts()["tasks"][port["launcher"]], port["gpus"]
    title, intro = introduction(src)
    work, judge = gpu_columns(plan)
    readme = render(
        "README.md", title=title, introduction=intro, slug=port["slug"], organization=ORGANIZATION,
        release=port["upstream"], work_gpus=work, judge_gpus=judge, gpu_sentence=wrapped(gpu_sentence(plan)),
        budget_hours=row["budget_hours"], download=size_label(port["input_bytes"]),
        reference=reference_sentence(text), image_disk=text["image_disk"], notes=paragraphs(text["notes"]))
    for target in re.findall(r"\]\(([^)#]+)\)", readme):
        if not target.startswith("https://") and not (dst / target).exists():
            raise ValueError(f"{port['slug']}: README link to {target} has no file in the package")
    return re.sub(r"\n{3,}", "\n\n", readme)
