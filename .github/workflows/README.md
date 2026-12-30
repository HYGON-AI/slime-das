# HCU CI

The HCU workflows validate the supported single-node rollout and training
paths in an isolated HCU execution environment. They are intentionally
separate from the static and build smoke workflows.

## Running tests for a pull request

After reviewing a non-draft PR, a maintainer with write access adds `run-ci`.
The default branch handles all PR targets, including new release branches.
There is no path filter. Pushes, other labels and ready-for-review events do
not request HCU capacity. Review new changes before removing and reapplying
the label. To test a branch directly, use **Run workflow** on **PR Test
(HCU)** or **Upstream Core Tests (HCU)** and select the branch.

1. `hcu-pr-router.yml` handles `pull_request_target: labeled` on a GitHub-hosted
   runner. It checks the reviewer, current label, open PR, base, head and
   both parents of the GitHub merge ref. It dispatches `hcu-pr-tests.yml`
   on the repository's default branch. It never checks out contributor code.
2. The dispatched workflow verifies the same revision again and posts a
   pending **HCU / run-ci** status on the PR head. Follow its link to see
   preflight and test logs. The final status requires every applicable suite
   to pass. If there is no status, inspect **Route HCU PR tests** and the
   validation job first. A changed or conflicting PR needs a fresh review.
3. Hosted jobs inspect the base commit's file tree and check the target
   repository variables before requesting hardware. The HCU jobs check
   out the exact verified merge SHA, including for PRs from forks.

| Base layout | HCU coverage |
| --- | --- |
| `hcu_example/run_hcu_ci.sh` | Four-card smoke and six core scenarios |
| `examples/run_hcu_ci.sh` with `tools/prepare_slime.py` and the `3rdparty/slime` gitlink | Same suites after submodule checkout and HCU override application |
| Legacy `hcu_example/run_qwen3_4b.sh` with the Ray helper scripts only | Eight-card BW1000 smoke for same-repository PRs only |

For submodule branches, the merged `requirements.txt` selects a reviewed
`straw-queue` pin. Hosted runners download and verify both Python wheels
before the pods install one offline. Review new pins and hashes on the
default branch before using them. The legacy runner requires its original
`SLIME_DAS_*` variables. Unsupported or ambiguous layouts fail before a test
job starts. Branches with a known layout need no new label workflow.

When migrating a branch from the native layout to submodules, the label
handler still selects the native launcher from the pre-migration base.
Run both manual workflows on the reviewed migration branch in the target
repository before merging. Check that the tested SHA is still current.
After the migration, the router selects the submodule launcher for new PRs.

Keep release branches' manual workflows, and remove any branch-local
`pull_request: labeled` HCU triggers before enabling the router. Otherwise
the old and new handlers may both schedule work for the same label.

## Runtime requirements

The four-card jobs run on the `hygon-bw1100-4card` ARC K8s pool. The job template
injects four HCU devices, `/dev/shm`, `/opt/hyhal`, `/public` and
`/ci_public`, and the job itself runs inside `HCU_BASE_IMAGE`, so no
Docker-in-Docker is involved.

Both jobs add `/opt/hyhal/share/smi` to `PYTHONPATH` so the Python `amdsmi`
bindings match the `libamd_smi.so` provided by the runner's HyHAL mount.

HCU Megatron and the test datasets are bundled at `/opt/hcu-megatron` and
`/opt/slime-data`. These are paths inside the container image rather than pod
mounts. SGLang is loaded from the same image. The model directory is read
from `CI_MODEL_PATH` inside the pod and must contain `config.json`.

The workflows read non-secret infrastructure settings from repository
variables in the target repository:

- `HCU_BASE_IMAGE`: image used as the job container for the HCU tests.
- `CI_MODEL_PATH`: model directory readable inside the pod; it must contain
  `config.json` and `model.safetensors.index.json`. A directory named
  `Qwen3-8B` selects the Qwen3-8B Megatron arguments for tests using the full model.

Environment-specific pod paths belong only in these repository variables;
the workflow, README, and scripts must not provide cluster-path fallbacks.

Do not commit cluster host paths, tokens, passwords, or writable production
paths. Use repository variables for non-secret CI settings and repository
secrets only when an external credential is strictly required.

## Test scope and pass criteria

The workflow starts an isolated local Ray head, runs the existing
`examples/models/run_qwen3_4b.sh` on main with one rollout and minimum batch sizes, then
uploads logs and stops Ray. The smoke test and disaggregated scenarios use
two devices for training and two for rollout. The colocated PPO scenario
shares all four devices between the actor, critic, and rollout. The smoke test
passes only when all of the following succeed:

1. Required model, data, and runtime roots exist.
2. Ray, PyTorch, and HCU Megatron import successfully and four HCU devices are
   visible.
3. The Ray head becomes available.
4. The configured Qwen3 model completes rollout and training with exit status zero.

The smoke and `fully-async` tests disable checkpoint writes. The `checkpoint` and
`checkpoint-extended` scenarios create a two-layer Qwen3 model with the configured
model's tokenizer inside the job to reduce checkpoint storage. They verify saving,
resuming, and, in the extended scenario, asynchronous saving and CPU/GPU optimizer
state compatibility. The other HCU scenarios use the configured model weights.

## Runner isolation

The smoke suite runs independently of the six serial core jobs. The HCU
jobs use only `contents: read` and discard checkout credentials. They receive
no repository secrets. The only jobs with write permissions are the hosted
dispatcher and status reporters. They never execute PR code or consume its
artifacts.

Review fork code before applying `run-ci`. It can access devices, mounted
files, repository variables and the runner network. Use disposable,
isolated ARC pods without production credentials or unrelated writable
mounts. Treat repository variables as public. The legacy BW1000 runner
remains unavailable to fork PRs.
