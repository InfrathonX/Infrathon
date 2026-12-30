"""Local MInference v3. Preserve the original two-bind, physical-GPU contract."""
from contextlib import contextmanager
import importlib.util
from pathlib import Path
import shutil
import sys
from types import SimpleNamespace

from host_runner import HERE, JUDGE, CleanupError, bind, command, docker, pinned_image

sys.path.insert(0, str(HERE / "host"))
from sforge.harness import minference_kernel_bootstrap as kernel


def physical_device(index):
    if not index.isdecimal():
        raise ValueError("Expected a physical NVIDIA GPU index")
    device = command(["nvidia-smi", "-i", index, "--query-gpu=uuid", "--format=csv,noheader"],
                     timeout=10).stdout.decode().strip()
    if not kernel.GPU.fullmatch(device):
        raise ValueError("Expected exactly one full physical GPU UUID")
    return device


class Adapter:
    def __init__(self, values, assets, port):
        if JUDGE["private_bootstrap"] != kernel.PROTOCOL:
            raise ValueError("Unsupported private bootstrap")
        self.gpu = physical_device(values["INFRATHON_JUDGE_GPU"])
        if self.gpu == physical_device(values["INFRATHON_WORK_GPU"]):
            raise ValueError("Choose separate GPUs for Work and Judge")
        self.task = HERE / "host" / port["slug"]
        module = importlib.util.spec_from_file_location(
            "kernel_bootstrap", self.task / "scripts/bootstrap/bootstrap.py")
        self.native = importlib.util.module_from_spec(module)
        module.loader.exec_module(self.native)
        self.native.private_payload_metadata(self.task)
        self.image = pinned_image(port["judge_image"])
        self.prompts = assets / "judge/kernel-prompts"
        self.model = assets / "public/models/Meta-Llama-3.1-8B-Instruct"
        for path in (self.prompts, self.model):
            if path.is_symlink() or not path.is_dir():
                raise ValueError("Missing MInference assets")

    def private_copy(self, directory, operation):
        docker("run", "--rm", "--network", "none", "--user", "0", "--log-driver", "none",
               "--env", "NVIDIA_VISIBLE_DEVICES=void", "--entrypoint", "/bin/sh",
               *bind(directory, "/target", writable=True), self.image, "-ec", operation)

    @contextmanager
    def plan(self, request, directory):
        # Mirror local_run_lib.sh. Never change the ownership of the shared input cache.
        target = directory / "kernel-prompts"
        files = sorted(p.name for p in self.prompts.iterdir())
        if files != ["manifest.json", "prompts.jsonl"]:
            raise ValueError("Unexpected private prompt inventory")
        target.mkdir(mode=0o700)
        for name in files:
            source = self.prompts / name
            if source.is_symlink() or not source.is_file():
                raise ValueError("Unexpected prompt type")
            shutil.copyfile(source, target / name)
        try:
            self.private_copy(directory, "chown -R 0:0 /target/kernel-prompts && "
                              "chmod 0500 /target/kernel-prompts && chmod 0400 /target/kernel-prompts/*")
            base = "/opt/minference_prefill_judge"
            options = ["--cpus", "8", "--memory", "48g", "--gpus", "driver=nvidia,device=" + self.gpu,
                       *bind(self.model, base + "/model/d10aef7999a2b5ba950ab3974312feeedbfe0b77"),
                       *bind(target, base + "/external-assets/kernel-prompts")]
            yield options, self.image
        finally:
            try:
                self.private_copy(directory, "rm -rf -- /target/kernel-prompts")
            except Exception as exc:
                raise CleanupError("Cannot remove temporary root-owned prompt copy") from exc

    def bootstrap(self, backend, handle, context, directory):
        self.native.install_private_judge(backend, handle, self.task)
        kernel.install(backend, handle, phase=context["private"]["EVALUATION_PHASE"],
                       execution_image=self.image,
                       accelerator_allocation=SimpleNamespace(vendor="nvidia", device_ids=(self.gpu,)),
                       private_context=context["private"], log_dir=directory)
