"""Package only candidates that use the normal, admission-enforcing Judge."""
import hashlib
from pathlib import Path
import re
import shlex
import shutil

from .layout import render, write


FP8_REFERENCE_SHA256 = "b02cdf56d02b066886a75c6d64adac8660bb059013e132aa814fea3269075d20"
LLADA_REFERENCE_SHA256 = "a7e985b842a59dffaced4a946508c4caa8b96fe55427212aad9b07971e14386e"
OPCD_ENTRY_SHA256 = "06bb39faee61d59a9f1507836729579f540826c892cf23f2220ebfea68023faa"
ALFWORLD_ENTRY_SHA256 = "2cfead4e0338cfe4601e8955be9681e98dbd9973aa42777f8bc6c7894626047e"
ALFWORLD_PATCH_SHA256 = "7c7426f4ac13cc1e0f8889aa999ea0e4039fb6ca01ef9752a255c60e312f93e8"
WAN_PATCH_SHA256 = "d9dd2b5e35d752b3e35ea4dd5cb9d6cb2a72046fc3f5c53ddb9a9f128f0ecfb0"


def alfworld_entry(original: bytes) -> bytes:
    """Keep whole episodes. The Miles session layer otherwise crops *after* sampling."""
    if hashlib.sha256(original).hexdigest() != ALFWORLD_ENTRY_SHA256:
        raise ValueError("ALFWorld reference changed upstream. Recheck episode collection.")
    switch = b' "--max-seq-len", "24576",'
    if original.count(switch) != 1:
        raise ValueError("Unexpected ALFWorld sequence limit")
    return original.replace(switch, b"")


def fp8_reference(source: bytes) -> bytes:
    """Promote offsets before the products that can overflow Triton's int32."""
    if hashlib.sha256(source).hexdigest() != FP8_REFERENCE_SHA256:
        raise ValueError("FP8 reference changed upstream; re-check the index adjustment")
    for line in (b"group = tl.program_id(axis=1)",
                 b"previous_end = tl.load(metadata_ptr + group - 1, mask=group > 0, other=0)"):
        if source.count(line + b"\n") != 1:
            raise ValueError("Unexpected FP8 reference layout")
        source = source.replace(line + b"\n", line + b".to(tl.int64)\n")
    return source


def llada_reference(source: bytes) -> bytes:
    """Recompute with the entire sequence when the public model omits the KV cache."""
    if hashlib.sha256(source).hexdigest() != LLADA_REFERENCE_SHA256:
        raise ValueError("LLaDA reference changed upstream. Recheck the cache API.")
    text = source.decode().replace(
        "            prefix = _crop_prefix(full.past_key_values, start)",
        """            try:
                cache = full.past_key_values
            except AttributeError:
                cache = None
            prefix = _crop_prefix(cache, start) if cache is not None else None
            del cache""",
    )
    start = text.index("                suffix = self.model(")
    end = text.index("                nfe += 1", start)
    text = text[:start] + """                if prefix is None:
                    block_logits = self.model(tokens).logits[:, start:end]
                else:
                    block_logits = self.model(
                        tokens[:, start:],
                        past_key_values=prefix,
                        use_cache=False,
                    ).logits[:, : spec.block_length]
""" + text[end:]
    return text.replace("suffix.logits[:, : spec.block_length]", "block_logits").encode()


def opcd_entry(original: bytes) -> str:
    """Adapt the released host entry to the public starter's custom loss API."""
    if hashlib.sha256(original).hexdigest() != OPCD_ENTRY_SHA256:
        raise ValueError("OPCD entry changed upstream; inspect its launch arguments")
    text = original.decode()
    start = text.index("OPCD_ARGS = ")
    end = text.index("\n\n\ndef sh", start)
    text = text[:start] + '''OPCD_ARGS = ["--loss-type", "custom_loss", "--custom-loss-function-path", "config.opcd_loss.loss_function",
             "--disable-compute-advantages-and-returns", "--calculate-per-token-loss",
             "--kl-coef", "0.0", "--entropy-coef", "0.0"]''' + text[end:]
    start = text.index('        "--opcd-context-file"')
    end = text.index('        "--seed"', start)
    text = text[:start] + '''        "--train-env-vars", json.dumps({"HARBOR_OPCD": json.dumps({
            "teacher_hf": c["teacher_hf"], "context_file": c["context_file"], "top_k": c["top_k"],
            "template_kwargs": c["template_kwargs"], "steps": str(out / "steps"),
        })}),
''' + text[end:]
    # The checkpoint exists only for the final HF conversion. That converter
    # skips the optimizer keys. Megatron still performs and records each real
    # update, including the provenance checks on the live optimizer state.
    return text.replace('''"--max-tokens-per-gpu", "16384"''',
                        '''"--max-tokens-per-gpu", "4096", "--no-save-optim"''')


def install_solution(src, dst, row):
    alias = row["launcher"]
    lab = Path(row["cwd"])
    seed = src / "images/work/workdir" / lab.name
    oracle = src / "oracle"
    folder = dst / "solution"
    folder.mkdir(exist_ok=True)
    files, commands = {}, []
    version = row["reference"].get("version")

    def copy(file, dest, flat=None, mode="0644"):
        root = src.parents[2]
        if not file.is_file() or file.is_symlink() or not file.resolve().is_relative_to(root.resolve()):
            raise ValueError(f"Missing or unsafe reference {file}")
        if dest and Path(dest).parts[0] not in row["submit_paths"]:
            raise ValueError(f"Reference path outside submit_paths: {dest}")
        name = flat or dest.replace("/", "--")
        if name in files or not re.fullmatch(r"[\w.-]+", name):
            raise ValueError(f"Invalid or duplicate solution file {name}")
        shutil.copyfile(file, folder / name)
        relative = (file.relative_to(src) if file.is_relative_to(src) else file.relative_to(root))
        files[name] = {"source": relative.as_posix(), "target": dest,
                       "sha256": hashlib.sha256(file.read_bytes()).hexdigest()}
        adjustment = {
            ("standalone-fp8", "kernel_v001.py"): (
                fp8_reference, "int64 group and previous_end offsets"),
            ("llada-h100", "solutions--decoder_v001--candidate.py"): (
                llada_reference, "Recompute from the full sequence when no KV cache is returned"),
            ("miles-alfworld", "task_entry.py"): (
                alfworld_entry, "Keep full episodes when collecting training samples"),
        }.get((alias, name))
        if adjustment:
            transform, reason = adjustment
            adjusted = transform(file.read_bytes())
            (folder / name).write_bytes(adjusted)
            files[name].update(upstream_sha256=files[name]["sha256"], adjustment=reason,
                               sha256=hashlib.sha256(adjusted).hexdigest())
        if dest:
            commands.append(f'install -D -m {mode} "$HERE/{name}" {shlex.quote(dest)}')

    def tree(base, dest):
        for path in sorted(base.rglob("*")):
            if path.is_file() and path.suffix in (".py", ".ref", ".md", ".sh"):
                copy(path, f"{dest}/{path.relative_to(base)}", mode="0755" if path.suffix == ".sh" else "0644")

    def append_local_patch(name):
        fix = Path(__file__).parent / "references" / name
        shutil.copyfile(fix, folder / name)
        files[name] = dict(source=f"sforge/harbor/ports/references/{name}", origin="harbor",
                           target=None, sha256=hashlib.sha256(fix.read_bytes()).hexdigest())
        commands.append(f'git -C repo apply --whitespace=nowarn "$HERE/{name}"')

    if alias.startswith("miles-"):
        # The released Work image already contains the exact upstream checkout
        # (including task-specific seed changes), config and notes.md.
        scripts = src.parents[2] / "scripts"
        if alias == "miles-opcd":
            # The separate reference tree is optional. Keep its entry byte
            # exact, and identify the independent implementation explicitly.
            entry = src / "reference/task_entry.py"
            copy(entry, None, "upstream_entry.py")
            write(folder / "task_entry.py", opcd_entry(entry.read_bytes()))
            loss = Path(__file__).parent / "references/opcd_loss.py"
            shutil.copyfile(loss, folder / "opcd_loss.py")
            files["task_entry.py"] = dict(
                source="reference/task_entry.py", upstream_sha256=OPCD_ENTRY_SHA256,
                adjustment="Use the starter's custom loss API for the independent Harbor baseline",
                target="task_entry.py", sha256=hashlib.sha256((folder / "task_entry.py").read_bytes()).hexdigest())
            files["opcd_loss.py"] = dict(source="sforge/harbor/ports/references/opcd_loss.py", origin="harbor",
                                         target="config/opcd_loss.py", sha256=hashlib.sha256(loss.read_bytes()).hexdigest())
            commands.extend([
                "ref=/opt/opcd-reference",
                'if [[ -e "$ref" ]]; then',
                '  test -f "$ref/repo/miles/backends/training_utils/loss_hub/opcd.py" && test -d "$ref/config" || {',
                '    echo "Invalid external OPCD reference-tree/miles_lab. See README.md." >&2',
                '    exit 2',
                '  }',
                '  seed="$(mktemp -d .starter-XXXXXXXX)"',
                '  mv repo config "$seed/"',
                '  cp -R --no-preserve=ownership "$ref/repo" "$ref/config" .',
                '  if [[ -f "$ref/notes.md" ]]; then install -m 0644 "$ref/notes.md" notes.md; fi',
                '  install -m 0644 "$HERE/upstream_entry.py" task_entry.py',
                '  echo "Using operator-provided OPCD reference tree."',
                'else',
                '  install -m 0644 "$HERE/task_entry.py" task_entry.py',
                '  install -m 0644 "$HERE/opcd_loss.py" config/opcd_loss.py',
                '  echo "Independent Harbor OPCD baseline, frozen HF teacher and Miles custom loss." > notes.md',
                '  echo "Using bundled independent OPCD baseline."',
                'fi',
            ])
        if alias not in ("miles-diffusion-wan", "miles-opcd"):
            copy(src / "reference/task_entry.py", "task_entry.py")
        if alias in ("miles-opd", "miles-alfworld"):
            kind = alias.split("-")[-1]
            base = scripts / ("miles_" + kind)
            if kind == "opd":
                starter = "opd-starter-78527b910.patch"
                copy(base / "starter" / starter, None, starter)
                commands.append(f'git -C repo apply --whitespace=nowarn -R "$HERE/{starter}"')
            patch = kind + "-reference-78527b910.patch"
            copy(base / "reference" / patch, None, patch)
            commands.append(f'git -C repo apply --whitespace=nowarn "$HERE/{patch}"')
            if kind == "alfworld":
                if files[patch]["sha256"] != ALFWORLD_PATCH_SHA256:
                    raise ValueError("ALFWorld environment changed. Recheck the idle worker lifecycle.")
                append_local_patch("alfworld-workers.patch")
        if alias.startswith("miles-diffusion-"):
            if alias == "miles-diffusion-wan":
                stub = src / "images/work/starter/task_entry.py"
                commands.append(f'echo "{hashlib.sha256(stub.read_bytes()).hexdigest()}  repo/task_entry.py" | sha256sum -c -')
                commands.append('mv repo/task_entry.py "$(mktemp .starter-XXXXXXXX)"')
            patches = ["md-opd-reference.patch"] if alias.endswith("-opd") else [
                "miles_diffusion_wan.patch", "miles_diffusion_wan_h100.patch",
                "miles_diffusion_wan_h100_80g.patch"]
            for patch in patches:
                copy(src / "reference" / patch, None, patch)
                apply = f'git -C repo apply --whitespace=nowarn "$HERE/{patch}"'
                if patch.endswith("_80g.patch"):
                    apply = 'if [[ "${INFRATHON_HARDWARE:?}" == h100-80gb-700w ]]; then\n  ' + apply + '\nfi'
                commands.append(apply)
            if alias == "miles-diffusion-wan":
                if files["miles_diffusion_wan.patch"]["sha256"] != WAN_PATCH_SHA256:
                    raise ValueError("Wan reference changed. Recheck gradients and optimizer offload.")
                append_local_patch("wan-host-memory.patch")
    elif alias == "concurrent-serving":
        tree(oracle / "reference_gateway", "submission")
    elif alias == "quant-videogen":
        tree(oracle, "submission")
    elif alias == "kvzip-kv-scoring":
        # The default host scorer is exempted from the released-weights gate.
        # Use the published KNorm reference admitted without that exemption.
        version = 1
        dest = "candidates/scorer_v001/submission.py"
        copy(oracle / "references/knorm" / dest, dest, "scorer_v001.py")
    elif alias == "flash-kmeans":
        copy(src / "host_reference/official_oracle_fa3epi_h100/generated_task_adapter.py",
             "kernels/flash_kmeans_v001.py", "flash_kmeans_v001.py")
        version = 1
    elif alias in ("eagle3-spec-decode", "qwen3-orpo", "qwen3-gkd", "llada-h100"):
        version = 1
        prefix = {"eagle3-spec-decode": "engine", "llada-h100": "decoder"}.get(alias, "objective")
        base = src / "host_reference/gkd_oracle" if alias == "qwen3-gkd" else seed
        dest = f"solutions/{prefix}_v001"
        if alias == "llada-h100":
            copy(base / dest / "__init__.py", dest + "/__init__.py")
            copy(src / "host_reference/corrected_decoder/candidate.py", dest + "/candidate.py")
        else:
            tree(base / dest, dest)
    else:
        parent = (src / row["reference"]["selector"]).parent
        prefix = {"kvpress-kv-eviction-scratch": "policy", "kvzip-kv-scoring": "scorer",
                  "sdv2-pipeline": "runtime"}.get(alias, "kernel")
        candidate = f"{prefix}_v{version:03d}"
        dest = "candidates/" + candidate
        if prefix == "runtime":
            tree(parent / dest, dest)
        else:
            submission, = (parent / dest).glob("submission.*")
            copy(submission, f"{dest}/{submission.name}", candidate + submission.suffix)
            if (parent / dest / "assets.ref").exists():
                copy(parent / dest / "assets.ref", dest + "/assets.ref")
    if not files:
        raise ValueError(f"No reference inputs for {alias}")
    if version:
        write(folder / "FINAL_VERSION", str(version))
        notes = f"Upstream {alias} reference for the standard Judge, version {version}."
        if alias == "standalone-fp8":
            notes += " The Harbor reference promotes group and previous_end to int64 before indexing."
        write(folder / "notes.md", notes)
        commands.append('install -m 0644 "$HERE/FINAL_VERSION" "$HERE/notes.md" .')
    chosen = "the chosen OPCD baseline" if alias == "miles-opcd" else "the ordinary upstream reference"
    write(folder / "solve.sh", render("solution/solve.sh", reference=chosen, cwd=shlex.quote(str(lab)),
                                      install="\n".join(commands)), executable=True)
    metadata = {"version": version, "files": files}
    if alias == "miles-opcd":
        metadata.update(implementation="independent", external_override="INFRATHON_OPCD_REFERENCE")
    return metadata
