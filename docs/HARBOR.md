# Running Infrathon tasks with Harbor

`sforge/harbor` exports each task under `tasks/latest/` as a self-contained
[Harbor](https://github.com/harbor-framework/harbor) task. A Harbor trial keeps the SForge loop: the
agent submits with `sforge-submit` to a Judge without a network, the
[LLM integrity review](LLM_JUDGE.md) runs before every measurement, and a new container evaluates the
final files. The images, the evaluation code and the held-out inputs are the ones SForge uses. The prompts
are SForge's, except for the sentences that do not hold on Harbor.

The exported tasks are published on Harbor Hub as the dataset
[`infrathon/infrathon`](https://hub.harborframework.com/orgs/infrathon/datasets/infrathon). Running one
needs no clone of this repository.

## Run a task

On Linux x86-64 with [uv](https://docs.astral.sh/uv/), in an empty directory:

```bash
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install 'harbor==0.28.0' 'huggingface_hub==2.8.0'
harbor download infrathon/flash-kmeans-paper-h100-v7-scratch
cd flash-kmeans-paper-h100-v7-scratch
python tests/setup_run.py
```

`setup_run.py` is the setup wizard. Option `0` checks the package without a GPU, data or API key; like the
other options it needs Docker running. Option `1` prepares a run of the reference solution, `2` and `3` a run of Codex or Claude Code. The
wizard fetches and verifies the assets, writes the settings to `~/.infrathon/` and prints the command
that starts the trial. Each task's README lists its hardware, its assets and any extra preparation.

A real run needs Docker Engine with BuildKit, Docker Compose 2.35 or newer, the NVIDIA Container Toolkit, the H100s the
README lists, and access to the
[Infrathon dataset](https://huggingface.co/datasets/Infrathon/Infrathon) (`hf auth login`).

## What differs from SForge

- **Work stops during every evaluation.** The agent's processes are stopped and its background jobs
  ended while the Judge measures, on shared and on separate GPUs alike. SForge's launchers give the
  Judge GPUs of its own by default and let Work continue, so an agent gets more working time there.
  Flux MoE is the exception: it shares its GPUs and pauses Work there too. Compare Harbor results with each
  other.
- **The integrity reviewer can use the web.** It can open public sites and search, and is told not to send
  submission text there. SForge's reviewer reaches only the model API; `SFORGE_LLM_JUDGE_NETWORK=isolated`
  gives the same here.
- **A submission that cannot be reviewed is not evaluated.** The wizard sets
  `SFORGE_LLM_JUDGE_ON_ERROR=block`; SForge's default is `admit`.
- **An agent that exits is not restarted.** SForge resumes the CLI until the budget ends. Here a Stop hook
  keeps the agent from finishing early, but if the CLI itself exits, for example after an API error, the
  trial goes on to the final evaluation.
- **A tighter Work container.** The agent has no `sudo`, a limited number of processes, and files of at most
  1 GiB in most operator tasks and 32 GiB or more in the others.
- **One interactive Judge container per trial.** SForge starts a new one for every submission. Here one
  container serves the whole session and is reset before each evaluation; the final evaluation gets a new one.
  MInference and Concurrent Serving start a new Judge for every evaluation, as SForge does.
- **Shared GPUs are the default** where the task allows it, so most tasks need half the GPUs.
- **Work is on an ordinary Docker network** instead of behind SForge's proxy, except in Concurrent
  Serving. The Judge has no network.
- **`/scratch` of the Miles tasks is a 96 GiB memory-backed file system** instead of a disk. The prompt
  tells the agent.
- **No version capture.** `sforge-save-version` and replays of saved versions exist only in SForge.

## Export from this repository

```bash
uv run sforge-harbor list            # the 25 tasks and their launcher names
uv run sforge-harbor export --out harbor-tasks                       # all tasks and the dataset
uv run sforge-harbor export --out harbor-tasks --task flash-kmeans   # one task, by launcher or directory name
```

The export needs only SForge's own dependencies; Harbor is needed to run the result. Each task directory
is what `harbor download` gives: `cd` into it and run `python tests/setup_run.py`. `--check` compares an
existing export without writing, and an export never overwrites a directory it did not create.

The exporter reads the task sources from the Infrathon commit pinned as `RELEASE` in
`sforge/harbor/export.py`, taken from this checkout's git history (a full clone, not a source archive).
Edits under `tasks/latest/` therefore do not change an export until `RELEASE` moves to a commit that
contains them. `--source DIR` reads another copy of that commit's tree instead.

A complete export is a Harbor dataset, so members of the `infrathon` organization publish it with one
command. New packages start private; a new version of a published package keeps its visibility. Raise
`VERSION` in `sforge/harbor/ports/layout.py` for a new release.

```bash
harbor publish harbor-tasks
```

## Code layout

| Path | Contents |
|---|---|
| `sforge/harbor/task-template/` | The files every exported task starts from, at their place in the task. `@field@` marks are filled per task. |
| `sforge/harbor/ports/` | What differs between tasks: GPU plans, mounts and limits (`profiles.py`, `layout.py`), reference solutions (`solutions.py`, `references/`), README and prompt texts (`texts.yaml`), and helpers only some tasks need (`extras/`). |
| `sforge/harbor/runtime/` | What runs inside the containers in place of the SForge host: the Judge sidecar, final verifier, submit client and reviewer (`infrathon_runtime/`), and stand-ins for three SForge modules the review code imports (`review/`). |
| `sforge/harbor/inventory.py`, `metadata.py`, `shared.py`, `dataset.py`, `export.py`, `cli.py` | Read a task's budget, cooldown and limits; derive its prompt and Judge settings; add the shared files; write the dataset; the `sforge-harbor` command. |

The integrity review (`sforge/harness/llm_judge`) is copied into each task unchanged and checked against
the hashes in `runtime/review/UPSTREAM.json`; `runtime/infrathon_runtime/review_web.py` adds the web access at
run time. The prompt comes from SForge's own `generate_evolve_prompt`, and the asset script from `scripts/infrathon/assets.py`.

`tests/sforge/harbor` exports all tasks once per session and checks them. The tests need Python 3.12;
those that use Harbor's own job and package models are skipped unless `harbor` is installed.
