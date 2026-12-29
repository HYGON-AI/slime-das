#!/usr/bin/env bash
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

# ===== User configuration =====
RUN_MODE="${RUN_MODE:-smoke}" # smoke: 4-layer checkpoint; full: 45-layer checkpoint
here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
SLIME_ROOT="${SLIME_ROOT:-$(cd -- "${here}/.." && pwd -P)}"
export HCU_SLIME_MEGATRON_ADAPTER="${HCU_SLIME_MEGATRON_ADAPTER:-bridge}"
BRIDGE_ROOT="${BRIDGE_ROOT:-$(dirname -- "${SLIME_ROOT}")/Megatron-bridge-das}"
SGLANG_ROOT="${SGLANG_ROOT:-}" # optional source checkout; empty uses installed package
FULL_MODEL_PATH="${FULL_MODEL_PATH:-}"
SMOKE_MODEL_PATH="${SMOKE_MODEL_PATH:-}"
PROMPT_DATA="${PROMPT_DATA:-}" # required in full mode; smoke makes a temporary example
SAVE_ROOT="${SAVE_ROOT:-${SLIME_ROOT}/hcu_example/output/glm53_flash}"
NODE_IP="${NODE_IP:-127.0.0.1}"
RAY_PORT="${RAY_PORT:-63792}"
SEQ_LENGTH="${SEQ_LENGTH:-4096}"
MAX_RESPONSE_LEN="${MAX_RESPONSE_LEN:-64}"
SGLANG_MEM_FRACTION="${SGLANG_MEM_FRACTION:-0.45}"
OPTIMIZER_CPU_OFFLOAD="${OPTIMIZER_CPU_OFFLOAD:-}" # defaults to 0 for smoke, 1 for full
# ==============================

if [[ -d "${BRIDGE_ROOT}/3rdparty/Megatron-LM/megatron" ]]; then
  bridge_default="${BRIDGE_ROOT}"
else
  bridge_default="${BRIDGE_ROOT}/3rdparty/Megatron-Bridge"
fi
MEGATRON_BRIDGE_ROOT="${MEGATRON_BRIDGE_ROOT:-${bridge_default}}"
MEGATRON_LM_ROOT="${MEGATRON_LM_ROOT:-${MEGATRON_BRIDGE_ROOT}/3rdparty/Megatron-LM}"
HCU_BRIDGE_SRC="${HCU_BRIDGE_SRC:-${BRIDGE_ROOT}/hcu_megatron_bridge/src}"
case "${RUN_MODE}" in
  smoke)
    MODEL_PATH="${SMOKE_MODEL_PATH:?Set SMOKE_MODEL_PATH to the 4-layer checkpoint directory}"; MODEL_LAYERS=4; MODEL_MOE_LAYER_FREQ='[0]*3+[1]*1'
    NUM_ROLLOUT="${NUM_ROLLOUT:-1}"; ROLLOUT_BATCH_SIZE="${ROLLOUT_BATCH_SIZE:-1}"
    N_SAMPLES_PER_PROMPT="${N_SAMPLES_PER_PROMPT:-8}"; GLOBAL_BATCH_SIZE="${GLOBAL_BATCH_SIZE:-8}"
    RM_TYPE="${RM_TYPE:-random}"; OPTIMIZER_CPU_OFFLOAD="${OPTIMIZER_CPU_OFFLOAD:-0}" ;;
  full)
    MODEL_PATH="${FULL_MODEL_PATH:?Set FULL_MODEL_PATH to the full checkpoint directory}"; MODEL_LAYERS=45; MODEL_MOE_LAYER_FREQ='[0]*3+[1]*42'
    NUM_ROLLOUT="${NUM_ROLLOUT:-100}"; ROLLOUT_BATCH_SIZE="${ROLLOUT_BATCH_SIZE:-2}"
    N_SAMPLES_PER_PROMPT="${N_SAMPLES_PER_PROMPT:-8}"; GLOBAL_BATCH_SIZE="${GLOBAL_BATCH_SIZE:-16}"
    RM_TYPE="${RM_TYPE:-deepscaler}"; OPTIMIZER_CPU_OFFLOAD="${OPTIMIZER_CPU_OFFLOAD:-1}"
    : "${PROMPT_DATA:?Set PROMPT_DATA to a prompt/label JSONL dataset for full mode}"
    echo "WARNING: full-model BF16 training parameters exceed 8 x 64 GB; this mode is expected to run out of memory." >&2 ;;
  *) echo "RUN_MODE must be smoke or full" >&2; exit 2 ;;
esac

[[ -r "${MODEL_PATH}/config.json" ]] || { echo "Missing ${MODEL_PATH}/config.json; create the sliced model first." >&2; exit 1; }
[[ -f "${SLIME_ROOT}/train.py" ]] || { echo "Invalid SLIME_ROOT: ${SLIME_ROOT}" >&2; exit 1; }
[[ -d "${MEGATRON_LM_ROOT}/megatron" ]] || { echo "Invalid MEGATRON_LM_ROOT: ${MEGATRON_LM_ROOT}" >&2; exit 1; }
[[ -d "${MEGATRON_BRIDGE_ROOT}/src" ]] || { echo "Invalid MEGATRON_BRIDGE_ROOT: ${MEGATRON_BRIDGE_ROOT}" >&2; exit 1; }
python3 - "${MODEL_PATH}/config.json" "${MODEL_LAYERS}" <<'PY'
import json, sys
with open(sys.argv[1], encoding="utf-8") as f:
    config = json.load(f)
text = config.get("text_config", config)
if config.get("model_type") != "glm5_next":
    raise SystemExit("The checkpoint is not GLM5-next.")
if text.get("num_hidden_layers") != int(sys.argv[2]):
    raise SystemExit(f"Expected {sys.argv[2]} layers; checkpoint has {text.get('num_hidden_layers')}.")
if text.get("first_k_dense_replace") != 3 or text.get("n_routed_experts") != 288:
    raise SystemExit("Expected 3 initial dense layers and 288 routed experts.")
PY

if [[ "${OPTIMIZER_CPU_OFFLOAD}" == 1 ]]; then
  python3 - "${MEGATRON_LM_ROOT}/megatron/core/optimizer/cpu_offloading/hybrid_optimizer.py" <<'PY'
import ast, pathlib, sys
path = pathlib.Path(sys.argv[1])
try:
    tree = ast.parse(path.read_text(encoding="utf-8"))
except (OSError, SyntaxError) as exc:
    raise SystemExit(f"Cannot inspect CPU offload optimizer: {exc}")
fn = next((n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)
           and n.name == "update_fp32_param_by_new_param"), None)
if fn is None:
    raise SystemExit("CPU-offload parameter refresh method not found; check Megatron-LM.")
attrs = {n.attr for n in ast.walk(fn) if isinstance(n, ast.Attribute)}
if "param_to_fp32_param" in attrs and not ({"param_to_inner_param", "gpu_params_map_cpu_copy"} & attrs):
    raise SystemExit("Old CPU-offload FP32 refresh detected; apply the GLM-5.3 optimizer fix first.")
PY
elif [[ "${OPTIMIZER_CPU_OFFLOAD}" != 0 ]]; then
  echo "OPTIMIZER_CPU_OFFLOAD must be 0 or 1" >&2; exit 2
fi

export PYTHONPATH="${SLIME_ROOT}:${BRIDGE_ROOT}:${HCU_BRIDGE_SRC}:${MEGATRON_BRIDGE_ROOT}/src:${MEGATRON_LM_ROOT}${SGLANG_ROOT:+:${SGLANG_ROOT}/python}${PYTHONPATH:+:${PYTHONPATH}}"
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1
export CUDA_DEVICE_MAX_CONNECTIONS=1 HSA_USE_SVM=0 HSA_FORCE_FINE_GRAIN_PCIE=1
export RAY_EXPERIMENTAL_NOSET_HIP_VISIBLE_DEVICES=1
export USE_HCU_CUSTOM_ALLREDUCE=0 SGLANG_USE_AITER_AR=0 SGLANG_ROCM_USE_AITER_MOE=0
export SGLANG_USE_LIGHTOP=1 SGLANG_ROCM_USE_AITER_TILELANG_MHC=1
export SGLANG_OPT_USE_TILELANG_MHC_PRE=1 SGLANG_OPT_USE_TILELANG_MHC_POST=1
export SGLANG_OPT_DEEPGEMM_HC_PRENORM=0 SGLANG_OPT_SWIGLU_CLAMP_FUSION=0
export GLIBC_TUNABLES="${GLIBC_TUNABLES:-glibc.rtld.optional_static_tls=0x40000}"
export SGLANG_UVICORN_WORKER_STARTUP_TIMEOUT=3600 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export NVTE_USE_HIPBLASLT_GROUPEDGEMM=1
export SLIME_GLM5_INDEXER_BLOCK_N=64 SLIME_GLM5_INDEXER_NUM_STAGES=1 SLIME_GLM5_INDEXER_THREADS=256
export SLIME_GLM5_SPARSE_MLA_BLOCK_I=16 SLIME_GLM5_SPARSE_MLA_NUM_STAGES=1
export SLIME_GLM5_SPARSE_MLA_THREADS=64 SLIME_GLM5_SPARSE_MLA_HEADS_PER_BLOCK=16
export SLIME_GLM5_SPARSE_MLA_BWD_BLOCK_SIZE=16 SLIME_GLM5_SPARSE_MLA_BWD_NUM_STAGES=0
export SLIME_GLM5_SPARSE_MLA_BWD_THREADS=64 SLIME_GLM5_SPARSE_MLA_BWD_HEADS_PER_BLOCK=16
export SLIME_GLM5_SPARSE_MLA_BWD_SPLIT_STORE=4

python3 - <<'PY'
import importlib.util
needed = ("ray", "torch", "transformers", "sglang", "sglang_router", "fla", "tilelang", "torch_memory_saver", "hcu_megatron")
missing = [name for name in needed if importlib.util.find_spec(name) is None]
if missing:
    raise SystemExit("Missing Python dependencies in this image: " + ", ".join(missing))
PY
command -v ray >/dev/null || { echo "ray command not found" >&2; exit 1; }

SMOKE_PROMPT_FILE=""
if [[ "${RUN_MODE}" == smoke && -z "${PROMPT_DATA}" ]]; then
  SMOKE_PROMPT_FILE="$(mktemp "${TMPDIR:-/tmp}/glm53-smoke.XXXXXX.jsonl")"
  PROMPT_DATA="${SMOKE_PROMPT_FILE}"
  printf '%s\n' '{"prompt":[{"role":"user","content":"What is 1+1?"}],"label":"2"}' > "${PROMPT_DATA}"
  trap 'rm -f -- "${SMOKE_PROMPT_FILE}"' EXIT
fi
[[ -f "${PROMPT_DATA}" ]] || { echo "Missing prompt data: ${PROMPT_DATA}" >&2; exit 1; }
export RAY_ADDRESS="${NODE_IP}:${RAY_PORT}"
if ! ray status --address="${RAY_ADDRESS}" >/dev/null 2>&1; then
  ray start --head --node-ip-address="${NODE_IP}" --port="${RAY_PORT}" --num-gpus=8 --include-dashboard=true --disable-usage-stats
else
  echo "Using existing Ray cluster at ${RAY_ADDRESS}; check its worker environment."
fi

source "${SLIME_ROOT}/scripts/models/glm5.3-flash-300B.sh"
for ((i=0; i<${#MODEL_ARGS[@]}; i++)); do
  case "${MODEL_ARGS[i]}" in
    --num-layers) MODEL_ARGS[i+1]="${MODEL_LAYERS}" ;;
    --moe-layer-freq) MODEL_ARGS[i+1]="${MODEL_MOE_LAYER_FREQ}" ;;
  esac
done
OPTIMIZER_ARGS=(
  --optimizer adam
  --lr 1e-6
  --lr-decay-style constant
  --weight-decay 0.1
  --start-weight-decay 0.1
  --end-weight-decay 0.1
  --adam-beta1 0.9
  --adam-beta2 0.98
)
if [[ "${OPTIMIZER_CPU_OFFLOAD}" == 1 ]]; then
  OPTIMIZER_ARGS+=(--optimizer-cpu-offload --overlap-cpu-optimizer-d2h-h2d --use-precision-aware-optimizer)
fi
SAVE_ARGS=()
if [[ "${RUN_MODE}" == full ]]; then
  mkdir -p "${SAVE_ROOT}"
  SAVE_ARGS=(--save "${SAVE_ROOT}" --save-interval "${SAVE_INTERVAL:-20}" --no-save-optim)
fi
echo "Mode=${RUN_MODE}; model=${MODEL_PATH}; layers=${MODEL_LAYERS}; Ray=${RAY_ADDRESS}"
echo "Megatron TP=1 PP=1 EP=8 CP=1; SGLang TP=8; both colocated on 8 devices."
echo "Stop the separate standalone SGLang server before launching this job."
cd "${SLIME_ROOT}"
LOG_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/logs"
mkdir -p "${LOG_DIR}"
LOG_FILE="${LOG_DIR}/glm53_flash_$(date '+%Y%m%d_%H%M%S')_$$.log"
echo "Training log: ${LOG_FILE}"
#
python3 "${SLIME_ROOT}/train.py" \
  --actor-num-nodes 1 --actor-num-gpus-per-node 8 --num-gpus-per-node 8 --colocate \
  "${MODEL_ARGS[@]}" --hf-checkpoint "${MODEL_PATH}" --load "${MODEL_PATH}" --megatron-to-hf-mode raw \
  --no-load-optim --no-load-rng --prompt-data "${PROMPT_DATA}" --input-key prompt --label-key label --apply-chat-template \
  --rm-type "${RM_TYPE}" --num-rollout "${NUM_ROLLOUT}" --rollout-batch-size "${ROLLOUT_BATCH_SIZE}" \
  --n-samples-per-prompt "${N_SAMPLES_PER_PROMPT}" --global-batch-size "${GLOBAL_BATCH_SIZE}" --micro-batch-size 1 \
  --rollout-max-response-len "${MAX_RESPONSE_LEN}" --rollout-temperature 1.0 --advantage-estimator grpo \
  --tensor-model-parallel-size 1 --pipeline-model-parallel-size 1 --context-parallel-size 1 \
  --expert-model-parallel-size 8 --expert-tensor-parallel-size 1 --moe-token-dispatcher-type alltoall \
  --recompute-granularity full --recompute-method uniform --recompute-num-layers 1 \
  --seq-length "${SEQ_LENGTH}" --max-position-embeddings "${SEQ_LENGTH}" \
  --use-dynamic-batch-size --max-tokens-per-gpu "${MAX_TOKENS_PER_GPU:-512}" --data-pad-size-multiplier 128 \
  "${OPTIMIZER_ARGS[@]}" "${SAVE_ARGS[@]}" --freeze-params-name-list 'model.visual.*' \
  --rollout-num-gpus-per-engine 8 --sglang-attention-backend dsa --sglang-disable-custom-all-reduce \
  --sglang-dsa-prefill-backend flashmla_auto --sglang-dsa-decode-backend flashmla_kv \
  --sglang-linear-attn-backend triton --sglang-disable-shared-experts-fusion \
  --sglang-cuda-graph-backend-prefill disabled --sglang-cuda-graph-backend-decode disabled \
  --sglang-mem-fraction-static "${SGLANG_MEM_FRACTION}" --sglang-context-length "${SEQ_LENGTH}" \
  --sglang-max-running-requests 4 --sglang-max-mamba-cache-size 8 --sglang-watchdog-timeout 3600 \
  --attention-dropout 0 --hidden-dropout 0 --bf16 --accumulate-allreduce-grads-in-fp32 --rotary-base 10000 \
  --attention-softmax-in-fp32 --no-gradient-accumulation-fusion --distributed-timeout-minutes 60 \
  --update-weight-buffer-size "${UPDATE_WEIGHT_BUFFER_SIZE:-1073741824}" \
  --no-offload-train --no-offload-rollout \
    --sglang-fp8-gemm-backend triton \
     --train-env-vars '{"FLA_TILELANG":"0"}' \
  "$@" 2>&1 | tee "${LOG_FILE}"
