#!/usr/bin/env bash
# GLM-5.3 Flash FP8 training with the HIP DSA records backend.
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

export SLIME_GLM53_DSA_BACKEND="${SLIME_GLM53_DSA_BACKEND:-hip}"
export SLIME_GLM53_KDA_BACKEND="${SLIME_GLM53_KDA_BACKEND:-flash_train}"
export HIP_DSA_DETERMINISTIC="${HIP_DSA_DETERMINISTIC:-1}"
export HIP_DSA_DET_LAYOUT="${HIP_DSA_DET_LAYOUT:-records}"
export HIP_DSA_DET_WAVE="${HIP_DSA_DET_WAVE:-128}"
export HIP_DSA_DET_PLANES="${HIP_DSA_DET_PLANES:-16}"
export NVTE_USE_HIPBLASLT_GROUPEDGEMM="${NVTE_USE_HIPBLASLT_GROUPEDGEMM:-0}"
export NCCL_ALGO="${NCCL_ALGO:-Ring}"
export DISABLE_CHECKPOINT_SAVE="${DISABLE_CHECKPOINT_SAVE:-1}"

export USE_EXISTING_RAY="${USE_EXISTING_RAY:-1}"

# Ray training actors need these settings even if they run on another node.
export GLM53_TRAIN_ENV_JSON="$(python3 - <<'PY'
import json, os
env = {
    'FLA_TILELANG': '0', 'TE_HIPBLASLT_ALGO_SELECTION': '0',
    'NVTE_FORCE_ROCM_GEMM': '1', 'NVTE_USE_HIPBLASLT': '1',
    'NVTE_USE_ROCBLAS': '1', 'HIPBLASLT_ATOMICS_MOD': '0',
    'ROCBLAS_ATOMICS_MOD': '0', 'NVTE_ALLOW_NONDETERMINISTIC_ALGO': '0',
    'NCCL_ALGO': 'Ring', 'NCCL_EP_HT_EM_AG_SCAN_MODE': '1',
    'CUBLAS_WORKSPACE_CONFIG': ':4096:8', 'MAMBA_DETERMINISTIC': '1',
    'CAUSAL_CONV1D_DETERMINISTIC': '1',
}
env.update({k: v for k, v in os.environ.items() if k.startswith(('HIP_DSA_', 'SLIME_GLM53_'))})
env.update({k: os.environ[k] for k in ('NCCL_SOCKET_IFNAME', 'GLOO_SOCKET_IFNAME') if k in os.environ})
env.update(json.loads(os.environ.get('GLM53_TRAIN_ENV_JSON', '{}')))
print(json.dumps(env))
PY
)"

exec bash "${SCRIPT_DIR}/run_glm53_flash_multinode.sh" \
  --transformer-impl transformer_engine --fp8-format "${FP8_FORMAT:-hybrid}" \
  --fp8-recipe "${FP8_RECIPE:-blockwise}" --deterministic-mode \
  --seed "${TRAIN_SEED:-1234}" --rollout-seed "${ROLLOUT_SEED:-42}" \
  "$@"
