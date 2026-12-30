#!/usr/bin/env bash
# Multi-node GLM-5.3 Flash launcher for BW1000.
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/glm53_flash_env.sh"
if [[ "${USE_EXISTING_RAY:-0}" == 1 ]]; then
  check_slime_source
fi

# Run on the first host inside its container. All paths must exist on every node.
HOSTFILE="${HOSTFILE:-}"
MODEL_PATH="${MODEL_PATH:?Set MODEL_PATH to the shared checkpoint directory}"
PROMPT_DATA="${PROMPT_DATA:-}" # JSONL; accessible at the same path on each node
DOCKER_CONTAINER="${DOCKER_CONTAINER:-slime_glm53flash}"
SSH_USER="${SSH_USER:-root}"
SSH_PORT="${SSH_PORT:-12333}"
SSH_KEY="${SSH_KEY:-/tmp/mpi-ssh/id_ed25519}"
SSH_KNOWN_HOSTS="${SSH_KNOWN_HOSTS:-/tmp/mpi-ssh/known_hosts}"
GPUS_PER_NODE="${GPUS_PER_NODE:-8}"
RAY_PORT="${RAY_PORT:-63792}"
DASHBOARD_PORT="${DASHBOARD_PORT:-8265}"
SEQ_LENGTH="${SEQ_LENGTH:-4096}"
# 动态 batch 下，每个训练 GPU 的 token 预算
# 当前 CP=1，先与 SEQ_LENGTH 保持一致
MAX_TOKENS_PER_GPU="${MAX_TOKENS_PER_GPU:-4096}"
# 每个 rollout 回答最多生成多少 token
MAX_RESPONSE_LEN="${MAX_RESPONSE_LEN:-2048}"

# 每个 SGLang 引擎的 token 缓存池上限
SGLANG_MAX_TOTAL_TOKENS="${SGLANG_MAX_TOTAL_TOKENS:-8192}"
SGLANG_MEM_FRACTION="${SGLANG_MEM_FRACTION:-0.60}"
N_SAMPLES_PER_PROMPT="${N_SAMPLES_PER_PROMPT:-16}"
RUN_MODE="${RUN_MODE:-smoke}"
SAVE_ROOT="${SAVE_ROOT:-${SLIME_ROOT}/examples/output/glm53_flash_8layers_rl}"
SAVE_INTERVAL="${SAVE_INTERVAL:-10}"
TP="${TP:-1}"
case "${RUN_MODE}" in
  smoke)
    LAYERS="${SMOKE_LAYERS:-8}"
    if [[ ! "${LAYERS}" =~ ^[0-9]+$ ]] || (( LAYERS <= 3 )); then
      echo "SMOKE_LAYERS must be an integer greater than 3" >&2
      exit 2
    fi
    MOE_FREQ="[0]*3+[1]*$((LAYERS - 3))"
    PP="${PP:-2}"
    CP="${CP:-1}"
    EP="${EP:-8}"
    ROLLOUT_TP="${ROLLOUT_TP:-8}"
    RM_TYPE="${RM_TYPE:-random}"
    NUM_ROLLOUT="${NUM_ROLLOUT:-1}"
    ROLLOUT_BATCH_SIZE="${ROLLOUT_BATCH_SIZE:-1}"
    GLOBAL_BATCH_SIZE="${GLOBAL_BATCH_SIZE:-8}"
    ;;
  full)
    LAYERS=45
    MOE_FREQ='[0]*3+[1]*42'
    PP="${PP:-4}"
    CP="${CP:-2}"
    EP="${EP:-16}"
    ROLLOUT_TP="${ROLLOUT_TP:-16}"
    RM_TYPE="${RM_TYPE:-deepscaler}"
    NUM_ROLLOUT="${NUM_ROLLOUT:-100}"
    ROLLOUT_BATCH_SIZE="${ROLLOUT_BATCH_SIZE:-2}"
    GLOBAL_BATCH_SIZE="${GLOBAL_BATCH_SIZE:-16}"
    echo 'Full topology and memory requirements are unverified on BW1000.' >&2
    ;;
  *) echo 'RUN_MODE must be smoke or full' >&2; exit 2 ;;
esac
export NCCL_SOCKET_IFNAME="${NCCL_SOCKET_IFNAME:-bond1}"
export NCCL_PXN_DISABLE="${NCCL_PXN_DISABLE:-0}"
export RCCL_PXN_GPU_BALANCE="${RCCL_PXN_GPU_BALANCE:-1}"
export NCCL_NET_PLUGIN="${NCCL_NET_PLUGIN:-shca}"
export NCCL_PLUGIN_P2P="${NCCL_PLUGIN_P2P:-ib}"
export NCCL_NET_GDR_LEVEL="${NCCL_NET_GDR_LEVEL:-4}"
export NCCL_NET_GDR_READ="${NCCL_NET_GDR_READ:-1}"
export NCCL_TOPO_FILE="${NCCL_TOPO_FILE:-/usr/local/built-in-508-topo-input-tj-default.xml}"

[[ -n "${HOSTFILE}" && -r "${HOSTFILE}" ]] || { echo 'Set HOSTFILE to a readable hostfile.' >&2; exit 1; }
[[ -n "${PROMPT_DATA}" && -r "${PROMPT_DATA}" ]] || { echo 'Set PROMPT_DATA to a shared JSONL file.' >&2; exit 1; }
[[ -r "${MODEL_PATH}/config.json" ]] || { echo "Missing model: ${MODEL_PATH}" >&2; exit 1; }
if [[ "${USE_EXISTING_RAY:-0}" != 1 ]]; then
  [[ -r "${SSH_KEY}" && -r "${SSH_KNOWN_HOSTS}" ]] || { echo 'SSH key or known_hosts missing; set SSH_KEY and SSH_KNOWN_HOSTS.' >&2; exit 1; }
fi
mapfile -t HOSTS < <(awk '!/^[[:space:]]*(#|$)/ {print $1}' "${HOSTFILE}")
(( ${#HOSTS[@]} >= 2 )) || { echo 'Hostfile must contain at least two nodes.' >&2; exit 1; }
for host in "${HOSTS[@]}"; do
  [[ "${host}" =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ]] || { echo "Invalid host: ${host}" >&2; exit 1; }
done
[[ $(printf '%s\n' "${HOSTS[@]}" | sort -u | wc -l) -eq ${#HOSTS[@]} ]] || { echo 'Duplicate hosts in hostfile.' >&2; exit 1; }
NNODES="${#HOSTS[@]}"; MASTER_ADDR="${HOSTS[0]}"
export MODEL_PATH
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1
export CUDA_DEVICE_MAX_CONNECTIONS=1 HSA_USE_SVM=0 HSA_FORCE_FINE_GRAIN_PCIE=1
export HSA_VMEM_POOL_SIZE=102400
export RAY_EXPERIMENTAL_NOSET_HIP_VISIBLE_DEVICES=1
export RAY_ACCEL_ENV_VAR_OVERRIDE_ON_ZERO=0
export USE_HCU_CUSTOM_ALLREDUCE=0 SGLANG_USE_AITER_AR=0 SGLANG_ROCM_USE_AITER_MOE=0
export SGLANG_USE_LIGHTOP=1 SGLANG_ROCM_USE_AITER_TILELANG_MHC=1
export SGLANG_OPT_USE_TILELANG_MHC_PRE=1 SGLANG_OPT_USE_TILELANG_MHC_POST=1
export SGLANG_OPT_DEEPGEMM_HC_PRENORM=0 SGLANG_OPT_SWIGLU_CLAMP_FUSION=0
export GLIBC_TUNABLES="${GLIBC_TUNABLES:-glibc.rtld.optional_static_tls=0x40000}"
export SGLANG_UVICORN_WORKER_STARTUP_TIMEOUT=3600 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export NVTE_USE_HIPBLASLT_GROUPEDGEMM="${NVTE_USE_HIPBLASLT_GROUPEDGEMM:-1}"
export SLIME_GLM5_INDEXER_BLOCK_N=64 SLIME_GLM5_INDEXER_NUM_STAGES=1 SLIME_GLM5_INDEXER_THREADS=256
export SLIME_GLM5_SPARSE_MLA_BLOCK_I=16 SLIME_GLM5_SPARSE_MLA_NUM_STAGES=1
export SLIME_GLM5_SPARSE_MLA_THREADS=64 SLIME_GLM5_SPARSE_MLA_HEADS_PER_BLOCK=16
export SLIME_GLM5_SPARSE_MLA_BWD_BLOCK_SIZE=16 SLIME_GLM5_SPARSE_MLA_BWD_NUM_STAGES=0
export SLIME_GLM5_SPARSE_MLA_BWD_THREADS=64 SLIME_GLM5_SPARSE_MLA_BWD_HEADS_PER_BLOCK=16 SLIME_GLM5_SPARSE_MLA_BWD_SPLIT_STORE=4

# export TILELANG_DISABLE_CACHE=1
python3 - "${MODEL_PATH}/config.json" "${LAYERS}" <<'PY'
import json, sys
with open(sys.argv[1], encoding='utf-8') as f: config = json.load(f)
text = config.get('text_config', config)
if config.get('model_type') != 'glm5_next' or text.get('num_hidden_layers') != int(sys.argv[2]):
    raise SystemExit('Checkpoint layer count does not match RUN_MODE.')
if text.get('first_k_dense_replace') != 3 or text.get('n_routed_experts') != 288:
    raise SystemExit('Expected 3 dense layers and 288 routed experts.')
PY
if [[ "${USE_EXISTING_RAY:-0}" != 1 ]]; then
SSH_ARGS=(-p "${SSH_PORT}" -i "${SSH_KEY}" -o BatchMode=yes -o IdentitiesOnly=yes -o "UserKnownHostsFile=${SSH_KNOWN_HOSTS}" -o StrictHostKeyChecking=yes)
# Check all worker paths and Python environment before starting any Ray processes.
for host in "${HOSTS[@]:1}"; do
  printf -v container_check \
    'test -r %q && test -r %q && test -f %q && test -d %q && test -d %q && command -v ray >/dev/null' \
    "${MODEL_PATH}/config.json" "${PROMPT_DATA}" \
    "${SLIME_ROOT}/train.py" "${MEGATRON_BRIDGE_ROOT}/src/megatron/bridge" "${MEGATRON_LM_ROOT}/megatron"

  printf -v remote_check 'docker exec %q bash -lc %q' \
    "${DOCKER_CONTAINER}" "${container_check}"

  ssh "${SSH_ARGS[@]}" "${SSH_USER}@${host}" "${remote_check}" || {
    echo "Preflight failed on ${host} in container ${DOCKER_CONTAINER}" >&2
    exit 1
  }
done
if ray status --address="${MASTER_ADDR}:${RAY_PORT}" >/dev/null 2>&1; then
  echo 'A Ray cluster already exists at this address. Stop or select a dedicated port before launching.' >&2; exit 1
fi
echo "Starting Ray head ${MASTER_ADDR}; ${NNODES} nodes x ${GPUS_PER_NODE} devices."
RAY_DASHBOARD_PORT="${DASHBOARD_PORT}" NUM_GPUS="${GPUS_PER_NODE}" bash "${EXAMPLES_UTILS_DIR}/start_ray.sh" "${MASTER_ADDR}"
for host in "${HOSTS[@]:1}"; do
  printf -v container_cmd \
    'export SLIME_ROOT=%q HCU_MEGATRON_ROOT=%q HCU_MEGATRON_BRIDGE_ROOT=%q MEGATRON_BRIDGE_ROOT=%q GLM53_MEGATRON_LM_ROOT=%q HCU_SLIME_MEGATRON_ADAPTER=%q SGLANG_ROOT=%q RAY_PORT=%q NUM_GPUS=%q; source %q && bash %q %q %q' \
    "${SLIME_ROOT}" "${HCU_MEGATRON_ROOT}" "${HCU_MEGATRON_BRIDGE_ROOT}" "${MEGATRON_BRIDGE_ROOT}" "${MEGATRON_LM_ROOT}" "${HCU_SLIME_MEGATRON_ADAPTER}" "${SGLANG_ROOT:-}" "${RAY_PORT}" "${GPUS_PER_NODE}" \
    "${SCRIPT_DIR}/glm53_flash_env.sh" "${EXAMPLES_UTILS_DIR}/start_ray_worker.sh" "${MASTER_ADDR}" "${host}"

  printf -v remote_cmd \
    'docker exec -e RAY_ACCEL_ENV_VAR_OVERRIDE_ON_ZERO=0 %q bash -lc %q' \
    "${DOCKER_CONTAINER}" "${container_cmd}"

  ssh "${SSH_ARGS[@]}" "${SSH_USER}@${host}" "${remote_cmd}"
done
fi
# Verify this exact set of nodes is alive before submitting.
python3 - "${MASTER_ADDR}:${RAY_PORT}" "${GPUS_PER_NODE}" "${HOSTS[@]}" <<'PY'
import socket, sys, time
import ray
address, gpu_count, *hosts = sys.argv[1:]
expected = {socket.gethostbyname(h) for h in hosts}
ray.init(address=address, log_to_driver=False)
deadline = time.monotonic() + 120
while time.monotonic() < deadline:
    alive = {n['NodeManagerAddress']: n for n in ray.nodes() if n['Alive']}
    if expected <= alive.keys() and all(alive[ip]['Resources'].get('GPU', 0) >= int(gpu_count) for ip in expected):
        print('Ray nodes ready:', sorted(expected)); break
    time.sleep(3)
else:
    raise SystemExit(f'Ray nodes not ready: expected={expected}, alive={set(alive)}')
ray.shutdown()
PY
source "${SLIME_ROOT}/scripts/models/glm5.3-flash-300B.sh"
for ((i=0; i<${#MODEL_ARGS[@]}; i++)); do
  case "${MODEL_ARGS[i]}" in --num-layers) MODEL_ARGS[i+1]="${LAYERS}" ;; --moe-layer-freq) MODEL_ARGS[i+1]="${MOE_FREQ}" ;; esac
done
PIPELINE_ARGS=()
if [[ "${RUN_MODE}" == full && "${PP}" == 4 ]]; then
  PIPELINE_ARGS=(--decoder-first-pipeline-num-layers 12 --decoder-last-pipeline-num-layers 11)
fi
CP_ARGS=()
if (( CP > 1 )); then CP_ARGS=(--allgather-cp); fi
SAVE_ARGS=()
if [[ "${DISABLE_CHECKPOINT_SAVE:-0}" != 1 && -n "${SAVE_ROOT}" ]]; then
  mkdir -p "${SAVE_ROOT}"
  echo 'Checkpoint saving on this Megatron/HCU stack has not been verified.' >&2
  SAVE_ARGS=(--save "${SAVE_ROOT}" --save-interval "${SAVE_INTERVAL:-}" --no-save-optim)
fi
# Forward only the settings used by this job. Prefix matching can include
# credentials such as HF_TOKEN or SGLANG_API_KEY in the Ray job metadata.
RUNTIME_ENV_FILE="$(mktemp "${TMPDIR:-/tmp}/glm53-ray.XXXXXXXX")"
trap 'rm -f -- "$RUNTIME_ENV_FILE"' EXIT
python3 - "$RUNTIME_ENV_FILE" <<'PY'
import json
import os
import sys

names = """
PATH PYTHONPATH LD_LIBRARY_PATH GLIBC_TUNABLES CUDA_DEVICE_MAX_CONNECTIONS
OMP_NUM_THREADS PYTHONUNBUFFERED TOKENIZERS_PARALLELISM NVTE_USE_HIPBLASLT_GROUPEDGEMM
TILELANG_DISABLE_CACHE HCU_SLIME_MEGATRON_ADAPTER USE_HCU_CUSTOM_ALLREDUCE
HF_HUB_OFFLINE TRANSFORMERS_OFFLINE HF_HOME HF_HUB_CACHE TRANSFORMERS_CACHE
RAY_EXPERIMENTAL_NOSET_HIP_VISIBLE_DEVICES HSA_FORCE_FINE_GRAIN_PCIE
HSA_KERNARG_POOL_SIZE HSA_USE_SVM HSA_VMEM_POOL_SIZE
NCCL_SOCKET_IFNAME NCCL_PXN_DISABLE NCCL_NET_PLUGIN NCCL_PLUGIN_P2P NCCL_NET_GDR_LEVEL
NCCL_NET_GDR_READ NCCL_TOPO_FILE NCCL_ALGO NCCL_MAX_NCHANNELS NCCL_MIN_NCHANNELS
NCCL_IB_HCA NCCL_IB_GID_INDEX NCCL_IB_DISABLE NCCL_DEBUG RCCL_PXN_GPU_BALANCE RCCL_SDMA_COPY_ENABLE
SGLANG_ROOT SGLANG_MAX_TOTAL_TOKENS SGLANG_MEM_FRACTION
SGLANG_USE_AITER_AR SGLANG_ROCM_USE_AITER_MOE SGLANG_USE_LIGHTOP
SGLANG_ROCM_USE_AITER_TILELANG_MHC SGLANG_OPT_USE_TILELANG_MHC_PRE SGLANG_OPT_USE_TILELANG_MHC_POST
SGLANG_OPT_DEEPGEMM_HC_PRENORM SGLANG_OPT_SWIGLU_CLAMP_FUSION SGLANG_UVICORN_WORKER_STARTUP_TIMEOUT
SGLANG_ENABLE_JIT_DEEPGEMM SGLANG_KVALLOC_KERNEL SGLANG_CHUNKED_PREFIX_CACHE_THRESHOLD
SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT SGLANG_SET_CPU_AFFINITY SGLANG_ENABLE_SPEC_V2
SGLANG_CREATE_EXTEND_AFTER_DECODE_SPEC_INFO SGLANG_ASSIGN_EXTEND_CACHE_LOCS
SGLANG_ASSIGN_REQ_TO_TOKEN_POOL SGLANG_GET_LAST_LOC SGLANG_CREATE_FLASHMLA_KV_INDICES_TRITON
SGLANG_CREATE_CHUNKED_PREFIX_CACHE_KV_INDICES SGLANG_DISABLE_TP_MEMORY_INBALANCE_CHECK
SGLANG_ENABLE_TP_MEMORY_INBALANCE_CHECK SLIME_GLM53_DSA_BACKEND SLIME_GLM53_KDA_BACKEND
HIP_DSA_DETERMINISTIC HIP_DSA_DET_LAYOUT HIP_DSA_DET_PLANES HIP_DSA_DET_WAVE
SLIME_GLM5_INDEXER_BLOCK_N SLIME_GLM5_INDEXER_NUM_STAGES SLIME_GLM5_INDEXER_THREADS
SLIME_GLM5_SPARSE_MLA_BLOCK_I SLIME_GLM5_SPARSE_MLA_NUM_STAGES SLIME_GLM5_SPARSE_MLA_THREADS
SLIME_GLM5_SPARSE_MLA_HEADS_PER_BLOCK SLIME_GLM5_SPARSE_MLA_BWD_BLOCK_SIZE
SLIME_GLM5_SPARSE_MLA_BWD_NUM_STAGES SLIME_GLM5_SPARSE_MLA_BWD_THREADS
SLIME_GLM5_SPARSE_MLA_BWD_HEADS_PER_BLOCK SLIME_GLM5_SPARSE_MLA_BWD_SPLIT_STORE
""".split()
with open(sys.argv[1], "w", encoding="utf-8") as stream:
    json.dump({"env_vars": {key: os.environ[key] for key in names if key in os.environ}}, stream)
PY
LOG_DIR="${LOG_DIR:-${SLIME_ROOT}/examples/logs}"; mkdir -p "${LOG_DIR}"
LOG_FILE="${LOG_DIR}/glm53_flash_multinode_$(date '+%Y%m%d_%H%M%S')_$$.log"
echo "Training log: ${LOG_FILE}"
cd "${SLIME_ROOT}"
GLM53_TRAIN_ENV_JSON="${GLM53_TRAIN_ENV_JSON:-}"
if [[ -z "${GLM53_TRAIN_ENV_JSON}" ]]; then GLM53_TRAIN_ENV_JSON='{"FLA_TILELANG":"0"}'; fi
if [[ -n "${GLM53_RL_RUNTIME:-}" ]]; then
  [[ -d "${GLM53_RL_RUNTIME}" ]] || { echo "Missing training runtime: ${GLM53_RL_RUNTIME}" >&2; exit 2; }
  export GLM53_TRAIN_ENV_JSON
  GLM53_TRAIN_ENV_JSON="$(python3 - <<'PY'
import json, os
env = json.loads(os.environ['GLM53_TRAIN_ENV_JSON'])
runtime = os.environ['GLM53_RL_RUNTIME']
env['PYTHONPATH'] = runtime + os.pathsep + os.environ.get('PYTHONPATH', '')
env['LD_LIBRARY_PATH'] = os.pathsep.join([runtime + '/torch/lib', runtime + '/torch.libs', runtime + '/flash_train', os.environ.get('LD_LIBRARY_PATH', '')])
print(json.dumps(env))
PY
)"
fi
# --no-offload-train --no-offload-rollout

ray job submit --address="http://127.0.0.1:${DASHBOARD_PORT}" --runtime-env="${RUNTIME_ENV_FILE}" -- python3 "${SLIME_ROOT}/train.py" \
  --actor-num-nodes "${NNODES}" --actor-num-gpus-per-node "${GPUS_PER_NODE}" --num-gpus-per-node "${GPUS_PER_NODE}" --colocate \
  "${MODEL_ARGS[@]}" --hf-checkpoint "${MODEL_PATH}" --load "${MODEL_PATH}" \
  --no-load-optim --no-load-rng --prompt-data "${PROMPT_DATA}" --input-key prompt --label-key label --apply-chat-template \
  --rm-type "${RM_TYPE}" --num-rollout "${NUM_ROLLOUT}" --rollout-batch-size "${ROLLOUT_BATCH_SIZE}" \
  --n-samples-per-prompt "${N_SAMPLES_PER_PROMPT}" --global-batch-size "${GLOBAL_BATCH_SIZE}" --micro-batch-size 1 \
  --rollout-max-response-len "${MAX_RESPONSE_LEN}" --rollout-temperature 1.0 --advantage-estimator grpo \
  --tensor-model-parallel-size "${TP}" --pipeline-model-parallel-size "${PP}" --context-parallel-size "${CP}" "${PIPELINE_ARGS[@]}" "${CP_ARGS[@]}" \
  --expert-model-parallel-size "${EP}" --expert-tensor-parallel-size 1 --moe-token-dispatcher-type alltoall \
  --recompute-granularity full --recompute-method uniform --recompute-num-layers 1 \
  --seq-length "${SEQ_LENGTH}" --max-position-embeddings "${SEQ_LENGTH}" --use-dynamic-batch-size --max-tokens-per-gpu "${MAX_TOKENS_PER_GPU}" --data-pad-size-multiplier 128 \
  --optimizer adam --lr 1e-6 --lr-decay-style constant --weight-decay 0.1 --adam-beta1 0.9 --adam-beta2 0.98 \
  "${SAVE_ARGS[@]}" --freeze-params-name-list 'model.visual.*' --rollout-num-gpus-per-engine "${ROLLOUT_TP}" \
  --sglang-attention-backend dsa --sglang-disable-custom-all-reduce \
  --sglang-dsa-prefill-backend flashmla_auto --sglang-dsa-decode-backend flashmla_kv \
  --sglang-linear-attn-backend triton --sglang-fp8-gemm-backend triton --sglang-disable-shared-experts-fusion \
  --sglang-cuda-graph-backend-prefill disabled --sglang-cuda-graph-backend-decode disabled \
  --sglang-mem-fraction-static "${SGLANG_MEM_FRACTION}" --sglang-context-length "${SEQ_LENGTH}" \
  --sglang-max-running-requests 4 --sglang-max-mamba-cache-size 24 --sglang-watchdog-timeout 3600 \
  --attention-dropout 0 --hidden-dropout 0 --bf16 --accumulate-allreduce-grads-in-fp32 --rotary-base 10000 \
  --attention-softmax-in-fp32 --no-gradient-accumulation-fusion --distributed-timeout-minutes 60 \
  --update-weight-buffer-size "${UPDATE_WEIGHT_BUFFER_SIZE:-536870912}" \
   --train-env-vars "${GLM53_TRAIN_ENV_JSON}" \
   --no-offload-train --sglang-ep-size 8 \
   --sglang-max-total-tokens "${SGLANG_MAX_TOTAL_TOKENS}" \
   "$@" 2>&1 | tee "${LOG_FILE}"
