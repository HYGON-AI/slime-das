# GLM-5.3 Flash on HCU

Run the launchers from the repository root on the Ray head. All nodes
must see the same source, checkpoint and dataset paths.

The v0.4.0 command paths below are also available on this branch. They
invoke the same launchers as the corresponding hcu_example scripts:

- examples/run_glm53_online_fp8.sh starts the online reproduction preset.
- examples/run_glm53_flash_fp8_deterministic.sh selects the deterministic FP8
  training settings and accepts the regular multi-node launcher arguments.
- examples/run_glm53_flash_multinode.sh submits the regular GLM-5.3 Flash job.

The examples entry points use an already running Ray cluster by default.
Set USE_EXISTING_RAY=0 for the regular or deterministic FP8 launcher to
use the SSH startup workflow. The online preset always reuses Ray.
Slime source is part of this branch and needs no submodule preparation.

- Single-node smoke test: set SMOKE_MODEL_PATH and BRIDGE_ROOT, then run
  bash hcu_example/run_glm53_flash_8gpu.sh.
- Existing multi-node Ray cluster: set HOSTFILE, MODEL_PATH, PROMPT_DATA and
  BRIDGE_ROOT, then run USE_EXISTING_RAY=1 bash hcu_example/run_glm53_flash_multinode.sh.
- Online FP8 reproduction: use the commands below. The hostfile lists the
  Ray head first, followed by its worker. Each node advertises 4 GPUs.

    export HOSTFILE=/shared/hosts
    export MODEL_PATH=/shared/GLM-5.3-Flash-4layers
    export PROMPT_DATA=/shared/gsm8k_slime.jsonl
    export BRIDGE_ROOT=/shared/Megatron-bridge-das-dev
    export SGLANG_ROOT=/shared/sglang-0.5.22
    export RUN_DIR=/shared/glm53-online-run1
    bash hcu_example/run_glm53_online_fp8.sh

The online launcher requires the patched SGLang seeded sampling path,
the fixed HCU adapter, and begin/end weight-update support. Set
GLM53_SGLANG_ADAPTER or GLM53_SGLANG_ADAPTER_CONFIG if they are installed
outside the default location in the SGLang checkout. The launcher uses
the container's training packages by default. Set GLM53_RL_RUNTIME only
to select a separate runtime available on both nodes. The container must
provide compatible HCU PyTorch, Transformer Engine, hip_dsa and flash_train.

The online preset uses hybrid blockwise FP8, 30 rollouts, TP8 inference,
training seed 1234 and rollout seed 42. It saves rollout and training
debug data in RUN_DIR and disables checkpoint saving. Pick a new RUN_DIR
for each run. It connects to Ray at port 63792 and the dashboard at 8265
unless overridden with RAY_PORT and DASHBOARD_PORT.

The original experiment reproduced sampled tokens, response lengths and
rewards across two runs. Its gradient norms were zero, so additional
nonzero-gradient tests are needed to validate training determinism.
