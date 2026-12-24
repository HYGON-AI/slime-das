#!/usr/bin/env bash
# Online RL settings from the 2026-11-26 GLM-5.3 Flash experiment.
set -euo pipefail
here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
export SLIME_ROOT="${SLIME_ROOT:-$(cd -- "${here}/../.." && pwd -P)}"
: "${SGLANG_ROOT:?Set SGLANG_ROOT to the patched SGLang checkout}"
: "${RUN_DIR:?Set RUN_DIR to a new directory for debug data}"
export SGLANG_ROOT
if [[ -n "${GLM53_RL_RUNTIME:-}" ]]; then
  [[ -d "${GLM53_RL_RUNTIME}" ]] || { echo "Missing training runtime: ${GLM53_RL_RUNTIME}" >&2; exit 2; }
  export GLM53_RL_RUNTIME
fi
for arg in "$@"; do
  case "${arg}" in
    --load-debug-rollout-data|--load-debug-rollout-data=*|--debug-train-only)
      echo "This is an online rollout experiment; ${arg} is incompatible." >&2; exit 2 ;;
  esac
done
example="${SGLANG_ROOT}/examples/runtime/glm5.3-flash-blockfp8"
adapter="${GLM53_SGLANG_ADAPTER:-${example}/adapter-das-d7f47cdbb32f20976a38108adcc862d92ce93968}"
adapter_config="${GLM53_SGLANG_ADAPTER_CONFIG:-${example}/hcu_adapter.yaml}"
for file in "${adapter}/sitecustomize.py" "${adapter_config}" "${SGLANG_ROOT}/python/sglang/launch_server.py"; do
  [[ -r "${file}" ]] || { echo "Missing SGLang dependency: ${file}" >&2; exit 2; }
done
grep -q SLIME_HCU_SEEDED_SAMPLING "${SGLANG_ROOT}/python/sglang/srt/sampling/sampling_batch_info.py" || {
  echo 'SGLang is missing the SLIME_HCU_SEEDED_SAMPLING change.' >&2; exit 2;
}
python3 "${SLIME_ROOT}/tools/prepare_slime.py" check
export USE_EXISTING_RAY=1 RUN_MODE=smoke SMOKE_LAYERS=4 GPUS_PER_NODE=4
export TP=1 PP=2 CP=1 EP=4 ROLLOUT_TP=8
export ROLLOUT_BATCH_SIZE=2 N_SAMPLES_PER_PROMPT=8 GLOBAL_BATCH_SIZE=16
export SEQ_LENGTH=4096 MAX_TOKENS_PER_GPU=4096 MAX_RESPONSE_LEN=64 NUM_ROLLOUT=30
export TRAIN_SEED=1234 ROLLOUT_SEED=42 RM_TYPE=deepscaler DISABLE_CHECKPOINT_SAVE=1
export NCCL_SOCKET_IFNAME="${NCCL_SOCKET_IFNAME:-eno2}" GLOO_SOCKET_IFNAME="${GLOO_SOCKET_IFNAME:-eno2}"
if [[ -z "${GLM53_TMS_PRELOAD:-}" ]]; then
  GLM53_TMS_PRELOAD="$(python3 - <<'PY'
from importlib.util import find_spec
from pathlib import Path

spec = find_spec("torch_memory_saver")
if spec and spec.origin:
    candidate = Path(spec.origin).resolve().parents[1] / "torch_memory_saver_hook_mode_preload.abi3.so"
    if candidate.is_file():
        print(candidate)
PY
)"
fi
[[ -r "${GLM53_TMS_PRELOAD}" ]] || { echo "Missing rollout preload: ${GLM53_TMS_PRELOAD}" >&2; exit 2; }
export GLM53_TMS_PRELOAD
# Existing Ray workers need the Megatron paths before they deserialize the rollout actor.
rollout_env="$(
source "${here}/glm53_flash_env.sh" >&2 || exit $?
python3 - "${SGLANG_ROOT}" "${adapter}" "${adapter_config}" <<'PY'
import json, os, sys
root, adapter, config = sys.argv[1:]
print(json.dumps({
    'PYTHONPATH': os.pathsep.join([root + '/python', adapter, os.environ['PYTHONPATH']]),
    'LD_LIBRARY_PATH': os.environ.get('LD_LIBRARY_PATH', ''),
    'SLIME_TMS_PRELOAD': '1', 'LD_PRELOAD': os.environ['GLM53_TMS_PRELOAD'],
    'TMS_INIT_ENABLE': '1', 'TMS_INIT_ENABLE_CPU_BACKUP': '1',
    'HCU_CONFIG': config, 'HCU_ADAPTER_HOST': 'sglang', 'SGLANG_PLUGINS': 'none',
    'HCU_FUSED_MOE_IMPL': 'triton', 'HCU_GLM53_LIGHTOP_BLOCK_FP8_MOE': '0',
    'SGLANG_OPT_USE_TILELANG_MHC_PRE': 'false', 'SGLANG_OPT_USE_TILELANG_MHC_POST': 'false',
    'NCCL_SOCKET_IFNAME': os.environ['NCCL_SOCKET_IFNAME'], 'GLOO_SOCKET_IFNAME': os.environ['GLOO_SOCKET_IFNAME'],
    'NCCL_IB_DISABLE': '1', 'SLIME_HCU_SEEDED_SAMPLING': '1',
    'SGLANG_MEMORY_SAVER_CUDA_GRAPH': 'false', 'SGLANG_DSA_FUSE_TOPK': 'false',
}))
PY
)"
mkdir -p -- "$(dirname -- "${RUN_DIR}")"
mkdir -- "${RUN_DIR}"
RUN_DIR="$(cd -- "${RUN_DIR}" && pwd -P)"
exec bash "${here}/run_glm53_flash_fp8_deterministic.sh" \
  --rotary-base 800000 --rollout-request-seeds --rollout-engine-env-vars "${rollout_env}" \
  --tensor-weight-update-session \
  --sglang-config "${here}/glm53_online_fp8.yaml" \
  --save-debug-rollout-data "${RUN_DIR}/rollout_{rollout_id}.pt" \
  --save-debug-train-data "${RUN_DIR}/train_{rollout_id}.pt" "$@"
