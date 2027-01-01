# Infrathon (Harbor version)

**[GitHub](https://github.com/InfrathonX/Infrathon)** · **[Paper](https://arxiv.org/abs/2611.11995)** · **[Website](https://infrathonx.github.io)** · **[Data](https://huggingface.co/datasets/Infrathon/Infrathon)**

This is the [Harbor](https://github.com/harbor-framework/harbor) version of Infrathon, a benchmark in which an agent
has 12 or 24 hours to make a real ML system faster or better and an independent Judge scores its submissions on
held-out workloads. It has the same 25 tasks as the
[original version on GitHub](https://github.com/InfrathonX/Infrathon), which runs on Infrathon's own harness, SForge,
and produced the paper's results. The rules of each task are described there; this page covers running them with Harbor.

![How a run works: the agent edits and tests in its Work container and submits; an LLM integrity review passes or rejects the submission; the Judge runs the held-out workloads and scores it; the feedback goes back to the agent. The result is the best valid score within the time budget.](https://infrathonx.github.io/assets/img/homepage/run-overview.gif)

## Run a task

[Flash-KMeans](https://hub.harborframework.com/orgs/@organization@/tasks/flash-kmeans-paper-h100-v7-scratch) is the
easiest start: one H100 and a 10 kB download. On Linux x86-64 with [uv](https://docs.astral.sh/uv/), in an empty
directory:

```bash
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install 'harbor==0.28.0' 'huggingface_hub==2.8.0'
harbor download @organization@/flash-kmeans-paper-h100-v7-scratch
cd flash-kmeans-paper-h100-v7-scratch
python tests/setup_run.py
```

The setup wizard downloads the data, asks for GPUs and credentials, and prints the command that starts the run:

| Option | What it prepares |
|---|---|
| `0` | a check of the package; no GPU, data or API key |
| `1` | a run of the reference solution |
| `2` | a run with Codex |
| `3` | a run with Claude Code |

Start each task through its wizard. A plain `harbor run -d @organization@/@dataset@` skips the preparation and does
not work. `harbor download @organization@/@dataset@` fetches all 25 tasks.

You need Docker Engine with Docker Compose 2.35 or newer, the NVIDIA Container Toolkit, access to the
[Infrathon dataset](https://huggingface.co/datasets/Infrathon/Infrathon) (`hf auth login`) and the GPUs below.

## Tasks

| Task | Level | Budget | Work GPUs | Judge GPUs | Download |
|---|---|---|---|---|---|
@tasks@

The agent works on the Work GPUs, and the Judge measures on the Judge GPUs. The wizard asks for both:

- **Shared:** enter the same indices, for example Work `0` and Judge `0`, or `0,1` and `0,1`. This is the default for
  tasks with 1 and 1 or 2 and 2 GPUs, and halves the number they need. MInference is the exception: it needs two.
- **Separate:** enter different indices, for example Work `0` and Judge `1`, or `0,1` and `2,3`.

The agent is paused during evaluations either way. All tasks support the H100 NVL 94 GB and the H100 SXM 80 GB.

## Differences from the original version

- The agent is stopped during every evaluation, so evaluations take time out of its budget.
- The integrity reviewer can use the public web, and a submission it cannot review is not evaluated.
- An agent whose CLI exits is not restarted.

Compare Harbor results with each other rather than with those of the original version.

## License

[PolyForm Noncommercial 1.0.0](https://github.com/InfrathonX/Infrathon/blob/@release@/LICENSE), like Infrathon. Each
task lists the third-party code it contains.
