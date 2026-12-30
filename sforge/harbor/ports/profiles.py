"""Hardware and filesystem contracts of the released Infrathon images."""
import json
import re

ASSETS = "${INFRATHON_ASSETS_ROOT:-${HOME}/.cache/infrathon/assets}"
HARDWARE = "${INFRATHON_HARDWARE:-h100-94gb-400w}"
CACHE = "${HF_HUB_CACHE:-${HF_HOME:-${XDG_CACHE_HOME:-${HOME}/.cache}/huggingface}/hub}"
HF8B = "models--Qwen--Qwen3-8B"
HF17B = "models--Qwen--Qwen3-1.7B"
HF4B = "models--Qwen--Qwen3-4B"

# The two-phase KV judges check 1.25 * handoff_bytes + 1 GiB before CUDA
# startup. The pinned suites require over 10 and 32 GiB respectively.
# StreamDiffusionV2 retains the seed ledgers while rendering candidate output.
# Both the interactive Judge and the independent verifier use these limits.
JUDGE_TMP_GIB = {
    "kvpress-kv-eviction-scratch": 16,
    "kvzip-kv-scoring": 40,
    "sdv2-pipeline": 32,
}


def gpu_plan(alias):
    """Upstream default topology is recorded separately from the allowed sharing policy."""
    if alias == "concurrent-serving":
        return dict(work=0, judge=0, mode="backend")
    if alias == "flux-moe-ag":
        return dict(work=8, judge=8, mode="shared")
    if alias.startswith(("kvpress-", "kvzip-")):
        return dict(work=1, judge=7, mode="separate")
    if alias == "quant-videogen":
        return dict(work=1, judge=6, mode="separate")
    if alias == "minference-v3":
        return dict(work=1, judge=1, mode="separate")
    if alias.startswith(("miles-", "qwen3-", "sdv2-")):
        return dict(work=2, judge=2, mode="optional")
    return dict(work=1, judge=1, mode="optional")


def apply_launcher(row):
    """Reflect the actual fixed-count launcher overrides, not just task JSON defaults."""
    if row["launcher"].startswith(("kvpress-", "kvzip-")):
        # scripts/run_agent.sh: 8 CPUs per GPU, 32 GiB plus 8 per GPU.
        row["limits"]["judge"] = {"cpu_limit": 56, "mem_limit": "88g"}
    if row["launcher"] == "quant-videogen":
        # The size a default SForge run applies (sforge/harness/resource_profiles.json). It replaces
        # the 24 CPUs and 336g of scripts/lib.sh judge_plan; the time limit is judge_plan's for six GPUs.
        row["limits"]["judge"] = {"cpu_limit": 32, "mem_limit": "448g"}
        row["eval_timeout"] = 11560


def service_environment(port, manifest, role):
    a = port["launcher"]
    judge = role == "judge"
    env = {"PYTHONDONTWRITEBYTECODE": "1"}
    count = port["gpus"][role]
    if count and not (judge and a.startswith(("quant-", "kvpress-", "kvzip-"))):
        env["CUDA_VISIBLE_DEVICES"] = ",".join(str(i) for i in range(count))
    if port["category"] != "operator" and a != "concurrent-serving":
        env.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1",
                   HF_DATASETS_OFFLINE="1")
    pinned = {item["source"]["repo_id"]: item["source"]["revision"] for item in manifest["assets"]
              if item["source"]["kind"] == "hf"}
    if a.startswith(("kvpress-", "kvzip-")):
        key = "KV_EVICTION" if a.startswith("kvpress-") else "KV_SCORING"
        env[key + "_MODEL_DIR"] = "/opt/models/qwen3-8b/snapshots/" + pinned["Qwen/Qwen3-8B"]
        if judge:
            env.update({key + "_CANDIDATE_TIMEOUT": "7200", key + "_TOTAL_TIMEOUT": "10800",
                        key + "_JUDGE_TIMEOUT": "10900"})
    if a.startswith("qwen3-"):
        env.update(TOKENIZERS_PARALLELISM="false", WANDB_DISABLED="true", WANDB_MODE="offline")
        student = "/models/Qwen3-1.7B-repo/snapshots/" + pinned["Qwen/Qwen3-1.7B"]
        partition = "private" if judge else "public"
        if a == "qwen3-orpo":
            env.update(ORPO_MODEL_PATH=student, ORPO_DATA_PATH="/datasets/tldr-preference",
                       ORPO_DATA_PARTITION=partition)
        else:
            env.update(GKD_STUDENT_MODEL_PATH=student, GKD_DATA_PATH="/datasets/tldr-gkd",
                       GKD_DATA_PARTITION=partition,
                       GKD_TEACHER_MODEL_PATH="/models/Qwen3-4B-repo/snapshots/" + pinned["Qwen/Qwen3-4B"])
        if judge:
            env.update(PIP_NO_INDEX="1")
    if a.startswith("miles-"):
        key = {"miles-diffusion-wan": "MDWAN", "miles-diffusion-opd": "MDOPD",
               "miles-alfworld": "ALFW", "miles-opcd": "OPCD", "miles-opd": "OPD"}[a]
        env.update(WANDB_MODE="disabled", RAY_USAGE_STATS_ENABLED="0", INFRATHON_HARDWARE=HARDWARE)
        env[key + "_RUN_ID"] = "${COMPOSE_PROJECT_NAME}"
        if judge:
            env.update(PIP_NO_INDEX="1")
    if a == "eagle3-spec-decode":
        env.update(EAGLE3_TARGET="single-cuda-sm80-34g", EAGLE3_GPU_ROLE=role,
                   EAGLE3_TARGET_REPO="/opt/models/qwen3-8b-hf", EAGLE3_HEAD_DIR="/opt/models/eagle3-head")
        if judge:
            env.update(EAGLE3_INTERACTIVE_JUDGE_TIMEOUT="5400", EAGLE3_FINAL_JUDGE_TIMEOUT="5400")
    if a == "llada-h100":
        env.update(LLADA_GPU_ROLE=role, LLADA_TARGET="${INFRATHON_LLADA_PROFILE:-single-cuda-sm80-34g}",
                   LLADA_MODEL_PATH="/opt/models/llada-hf/snapshots/" + pinned["GSAI-ML/LLaDA-8B-Instruct"])
        if judge:
            env.update(LLADA_INTERACTIVE_JUDGE_TIMEOUT="6600", LLADA_FINAL_JUDGE_TIMEOUT="6600")
    return env


def inputs(src, alias):
    manifest = json.loads((src / "assets/manifest.json").read_text())
    # Generation inputs and fixtures already inside published images must not
    # force a second download on every host.
    def needed(path):
        if alias == "standalone-paged-gqa-v2" and path.startswith("judge/source/"):
            return False
        if path.startswith("public/") and alias in (
                "attn-qat-train", "tilelang-mamba2-ssd-v2", "sageattention-qattn"):
            return path in ("public/public_layers/", "public/licenses/")
        if alias.startswith("miles-") and path in (
                "public/task-data/", "public/work-task-data/", "public/models/video_prompts/"):
            return False
        return True
    manifest["assets"] = [item for item in manifest["assets"] if needed(item["path"])]
    return manifest


def mounts(port, manifest):
    """Return explicit Work and Judge bind mounts, never a whole asset root or HF home."""
    a = port["launcher"]
    work, judge = [], []
    inputs = port["inputs"] = []

    def bind(group, source, target):
        base, path = "asset", source
        if source.startswith(CACHE + "/"):
            base, path = "hf", source.removeprefix(CACHE + "/")
        elif source == "@bridge":
            base, path = "bridge", ""
        elif a == "quant-videogen" and source.startswith("public/staging/"):
            path = ".infrathon-quant/" + source
        index = len(inputs)
        variable = "INFRATHON_HOST_BRIDGE" if base == "bridge" else f"INFRATHON_INPUT_{index}"
        name = f"input-{index}"
        inputs.append(dict(name=name, variable=variable, root=base, path=path.replace(HARDWARE, "{hardware}"),
                           target=target, roles=["work" if v is work else "judge" for v in group]))
        for volumes in group:
            volumes.append(dict(type="volume", source=name, target=target, read_only=True,
                                volume={"nocopy": True}))

    if a == "attn-qat-train":
        bind([judge], "judge/real_layers", "/opt/attn_qat_judge/fixtures/real_layers")
    if a == "sageattention-qattn":
        # Each layer has its own checksum and read permissions. The enclosing
        # directory may be 0700 and may contain unrelated private files.
        layers = set()
        for asset in manifest["assets"]:
            path = asset["path"]
            if not path.startswith("judge/real_layers/"):
                continue
            match = re.fullmatch(r"judge/real_layers/([a-zA-Z0-9][a-zA-Z0-9_.-]*)/", path)
            if not match or asset.get("readable") is not True or path in layers:
                raise ValueError(f"Invalid SageAttention layer mount: {path}")
            layers.add(path)
            bind([judge], path.rstrip("/"),
                 "/opt/sageattention_quant_attention_judge/fixtures/real_layers/" + match[1])
        if not layers:
            raise ValueError("Missing SageAttention layer mounts")
    both = [work, judge]
    if a == "eagle3-spec-decode":
        bind(both, CACHE + "/" + HF8B, "/opt/models/qwen3-8b-hf")
        bind(both, "public/eagle3-head", "/opt/models/eagle3-head")
    if a == "llada-h100":
        bind(both, CACHE + "/models--GSAI-ML--LLaDA-8B-Instruct", "/opt/models/llada-hf")
    if a.startswith(("kvpress-", "kvzip-")):
        bind(both, CACHE + "/" + HF8B, "/opt/models/qwen3-8b")
    if a.startswith("qwen3-"):
        bind(both, CACHE + "/" + HF17B, "/models/Qwen3-1.7B-repo")
        if a == "qwen3-orpo":
            bind([work], "public/tldr_preference_v1/public", "/datasets/tldr-preference/public")
            bind([judge], "judge/tldr_preference_cross_v4", "/datasets/tldr-preference")
        else:
            bind(both, CACHE + "/" + HF4B, "/models/Qwen3-4B-repo")
            # The released GKD dataset groups public and private partitions.
            # Only the public/ child is readable from Work.
            bind([work], "judge/tldr_gkd_v1/public", "/datasets/tldr-gkd/public")
            bind([judge], "judge/tldr_gkd_v1", "/datasets/tldr-gkd")
    if a in ("miles-alfworld", "miles-opd", "miles-opcd"):
        if a != "miles-alfworld":
            bind(both, CACHE + "/" + HF17B, "/models/qwen3-1.7b")
        if a != "miles-opcd":
            bind(both, CACHE + "/" + HF4B, "/models/qwen3-4b")
        bind(both, "public/megatron", "/data/megatron")
    if a == "miles-diffusion-opd":
        # Staging can leave intermediate directories owner-only. Keep the
        # original container paths, mounting each verified model directly.
        bind(both, "public/models/sd35m/stable-diffusion-3.5-medium",
             "/models/sd35m/stable-diffusion-3.5-medium")
        bind(both, "public/models/teachers/DiffusionOPD-38686355", "/models/teachers")
        for scorer in ("PickScore_v1", "CLIP-ViT-H-14-processor"):
            bind(both, "public/scorers/" + scorer, "/models/scorers/" + scorer)
        for name in ("probe", "replay"):
            bind([work], "public/data/" + name, "/data/public/" + name)
        bind([judge], "judge/private", "/judge_private")
    if a == "miles-diffusion-wan":
        for model in ("Wan2.2-TI2V-5B-Diffusers", "HPSv3", "Qwen2-VL-7B-Instruct-config"):
            bind(both, "public/models/" + model, "/models/" + model.removesuffix("-config"))
        bind(both, "public/data", "/data/public")
        bind([judge], f"hw/{HARDWARE}/judge/private", "/judge_private")
    if a == "minference-v3":
        bind([work], "public/models/Llama-3-8B-Instruct-262k", "/workspace/benchmark/model")
        bind([work], "public/public-prompts", "/workspace/benchmark/public-prompts")
    if port.get("host_adapter"):
        bind([judge], "@bridge", "/run/infrathon-host")
    if a == "quant-videogen":
        bind(both, "public/staging/vbench", "/opt/vbench")
        bind(both, "public/staging/vbench-cache", "/opt/vbench-cache")
        bind([work], "public/staging/self-forcing", "/opt/qvg-src/ckpts/Self-Forcing")
        bind([work], f"hw/{HARDWARE}/public-eval", "/eval/public")
        bind([judge], f"hw/{HARDWARE}/judge/hidden", "/eval/hidden")
        bind([judge], "public/staging/longcat/LongCat-Video", "/models/hidden/longcat")
        for source, target in {
                "HunyuanVideo-1.5/transformer": "base/transformer", "HunyuanVideo-1.5/vae": "base/vae",
                "HunyuanVideo-1.5/scheduler": "base/scheduler", "HY-WorldPlay/ar_distilled_action_model": "action",
                "Qwen2.5-VL-7B-Instruct": "base/text_encoder/llm", "byt5-small": "base/text_encoder/byt5-small",
                "Glyph-SDXL-v2": "base/text_encoder/Glyph-SDXL-v2", "FLUX.1-Redux-dev": "base/vision_encoder/siglip",
        }.items():
            bind([judge], "public/staging/hy-worldplay-8b/" + source, "/models/hidden/hy-worldplay/" + target)
    return work, judge


def contexts(port, src):
    """Named Docker build contexts for each phase. None of these reach the reviewer."""
    root = ASSETS + "/" + port["slug"]
    a = port["launcher"]
    work, judge = {}, {}
    if (src / "images/judge/Dockerfile.private").exists():
        judge["private"] = root + "/judge"
    if a == "sageattention-qattn":
        work["public_layers"] = root + "/public/public_layers"
    if a == "sdv2-pipeline":
        judge["goldens_judge"] = root + f"/hw/{HARDWARE}/judge/goldens_judge"
    if a == "quant-videogen":
        judge["quality"] = root + f"/hw/{HARDWARE}/judge"
    return work, judge


def private_layer(port, src):
    """Preserve upstream install paths, ownership and modes in the final Judge stage."""
    path = src / "images/judge/Dockerfile.private"
    if not path.exists():
        return ""
    body = path.read_text().split("FROM ${JUDGE_PUBLIC_IMAGE}", 1)[1].strip()
    for context in ("final_cases", "hidden_cases", "final_items", "release", "assets"):
        body = body.replace(f"--from={context} ", "--from=private ")
    body = body.replace("--from=real_layers . ", "--from=private real_layers/ ")
    body = body.replace("--from=private_data . ", "--from=private private_data/ ")
    body = body.replace("COPY private/", "COPY --from=private private/")
    if port["launcher"] == "sdv2-pipeline":
        body = body.replace("COPY --from=protected_hashes protected_hashes.txt",
                            'ARG INFRATHON_HARDWARE\nCOPY protected_hashes/${INFRATHON_HARDWARE}.txt')
    if port["launcher"] == "quant-videogen":
        body = body.replace("h100_scratch_v4_release.json h100_scratch_v4_quality.json* ",
                            "h100_scratch_v4_release.json /opt/mlsysforge/configs/\n"
                            "COPY --from=quality h100_scratch_v4_quality.json ")
    return body + "\n"
