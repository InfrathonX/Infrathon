"""Build the KVBench Judge-side images when vLLM runs on a separate machine."""
import argparse
import hashlib
import os
from pathlib import Path
import subprocess


BUILD_SHA256 = "2371f63ffabb4698285aa6ec15d1848b4355962d04706373e9c672ae82b9041b"


def remote_build(source):
    """Run the pinned script in memory with no local backend ID in its manifest."""
    if hashlib.sha256(source).hexdigest() != BUILD_SHA256:
        raise ValueError("Different upstream build_images.sh. Check the revision in tests/port.json.")
    text = source.decode()
    lookup = '''backend_id="$(docker image inspect --format '{{.Id}}' "${BACKEND_IMAGE}" 2>/dev/null | head -n1)"'''
    # bash -c supplies the original path as $0, but not BASH_SOURCE[0].
    if text.count(lookup) != 1 or text.count("${BASH_SOURCE[0]}") != 1:
        raise ValueError("Unexpected upstream Docker build script")
    return text.replace("${BASH_SOURCE[0]}", "$0").replace(lookup, 'backend_id="null"')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", action="store_true", help="Build images. Without this flag, only check syntax.")
    args = parser.parse_args()
    value = os.getenv("INFRATHON_SERVING_ROOT")
    if not value or not Path(value).is_absolute():
        parser.error("Set INFRATHON_SERVING_ROOT to the absolute path of the trusted upstream task")
    try:
        root = Path(value).resolve(strict=True)
        source = root / "scripts/build_images.sh"
        script = remote_build(source.read_bytes())
        subprocess.run(["bash", "-n"], input=script, text=True, check=True, timeout=10)
        if not args.build:
            print("Remote-backend build script verified. No Docker commands executed.")
            return
        # Require working Docker access before the upstream entry point can
        # attempt to re-exec the unmodified script under another group.
        subprocess.run(["docker", "info", "--format", "{{.ServerVersion}}"], check=True, timeout=20)
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", SKIP_BACKEND_IMAGE="1")
        env.setdefault("INFRATHON_PULL", "1")
        subprocess.run(["bash", "-c", script, str(source)], env=env, cwd=root, check=True)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"KVBench build failed: {exc}\n")
    except subprocess.SubprocessError:
        parser.exit(1, "KVBench build failed. Inspect the build output above.\n")


if __name__ == "__main__":
    main()
