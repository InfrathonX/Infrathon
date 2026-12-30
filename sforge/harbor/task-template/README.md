# @title@

@introduction@

The rules, workloads and scoring are described in
[Infrathon's README of this task](https://github.com/InfrathonX/Infrathon/tree/@release@/tasks/latest/@slug@#readme).
This page covers running it with Harbor.

| Work GPUs | Judge GPUs | Time budget | Download |
|---|---|---|---|
| @work_gpus@ | @judge_gpus@ | @budget_hours@ h | @download@ |

@gpu_sentence@

## Run

On Linux x86-64 with [uv](https://docs.astral.sh/uv/), in an empty directory:

```bash
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install 'harbor==0.28.0' 'huggingface_hub==2.8.0'
harbor download @organization@/@slug@
cd @slug@
python tests/setup_run.py
```

The setup wizard offers four options:

| Option | What it prepares |
|---|---|
| `0` | a check of the package; no GPU, data or API key |
| `1` | a run of the reference solution |
| `2` | a run with Codex |
| `3` | a run with Claude Code |

It downloads the data, asks for GPUs and credentials, and prints the command that starts the run. Start it in
the same terminal, inside `tmux` on a remote host. The score is in `jobs/<job>/<trial>/verifier/reward.json`.
@reference@

You need:

- Docker Engine with Docker Compose 2.35 or newer, the NVIDIA Container Toolkit and about @image_disk@ GB of
  free space for images.
- Access to the [Infrathon dataset](https://huggingface.co/datasets/Infrathon/Infrathon) (`hf auth login`).
- For options `2` and `3`, two credentials: one for the agent and one for the integrity reviewer.

Keep the local Judge image, the downloaded data and `jobs/` private: they contain held-out cases.

## Notes

@notes@

## License

[PolyForm Noncommercial 1.0.0](tests/licenses/Infrathon-LICENSE), like Infrathon. The bundled SForge code is under
the [Apache License 2.0](tests/licenses/sforge/LICENSE); code from other projects is listed in
[THIRD_PARTY_NOTICES.md](tests/licenses/THIRD_PARTY_NOTICES.md).
