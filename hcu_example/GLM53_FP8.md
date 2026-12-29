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
provide compatible HCU PyTorch, Transformer Engine and the full flash_train
package. The deterministic FP8 launcher selects flash_train for KDA and HIP
DSA. A KDA-only wheel lacks the DSA forward and backward operators. Check
the actual training environment on each node before launching.

```bash
python3 - <<'PY'
from flash_train.torch import DSA, chunk_kda, sparse_attn_forward

for op in (chunk_kda, sparse_attn_forward, DSA.sparse_attention_backward_wrapper):
    print(op.__module__, op.__name__)
PY
```

With `--deterministic-mode`, the GLM-5.3 KDA output uses Megatron's FP32
order for RMS normalization, weight scaling and sigmoid gating. Only the
final output is cast to the input dtype. The default path retains the
fused FLA gate. Verify actor reproducibility with fixed rollouts and
nonzero gradients. Test online sampling separately.

The online preset uses hybrid blockwise FP8, 30 rollouts, TP8 inference,
training seed 1234 and rollout seed 42. It saves rollout and training
debug data in RUN_DIR and disables checkpoint saving. Pick a new RUN_DIR
for each run. It connects to Ray at port 63792 and the dashboard at 8265
unless overridden with RAY_PORT and DASHBOARD_PORT.

The original experiment reproduced sampled tokens, response lengths and
rewards across two runs. Its gradient norms were zero, so additional
nonzero-gradient tests are needed to validate training determinism.

## Colocated tensor weight updates

For a multi-node job with a session-capable SGLang server, keep your model,
dataset and topology settings and add the following options on the Ray head.

```bash
UPDATE_WEIGHT_BUFFER_SIZE=1073741824 bash examples/run_glm53_flash_multinode.sh \
  --tensor-weight-update-session \
  --weight-update-empty-cache-interval 8 \
  --prefetch-weight-bucket
```

- The bucket size is in bytes. The multi-node launcher defaults to 512 MiB
  and the single-node 8-GPU launcher to 1 GiB. Use 536870912 for a 512 MiB comparison.
- The cache interval defaults to 1. At 8, Slime collects IPC handles after
  each bucket but empties the device cache every eight buckets and at the end
  of each update. Remove any previous cache trial hook before using this option.
- Prefetch is off by default. It prepares the next bucket while the engine
  processes the current one. The IPC group waits for acknowledgement before
  releasing buffers. Mixed deployments and separate expert transfers stay
  sequential. Both larger buckets and prefetch can increase peak memory.
- These settings do not change the weight update frequency. The lighter
  device memory check is automatic and retains the 3 GiB cleanup threshold.
