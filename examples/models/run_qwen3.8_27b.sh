#!/usr/bin/env bash
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

if [[ "${1:-}" == --help || "${1:-}" == -h ]]; then
  cat <<'EOF'
Usage: MODEL_PATH=... PROMPT_DATA=... SAVE_ROOT=... bash run_qwen3.8_27b.sh [training arguments]

Run a single-node Qwen3.8-27B text RL smoke test with 4 training and 2 rollout GPUs.
Start Ray with NUM_GPUS=6 and SGLANG_USE_CAUSAL_CONV1D=0 before running this script.
MODEL_PATH points to the full HF model and supplies the initial training weights by default.
Set TORCH_DIST_PATH to initialize Megatron from a converted checkpoint instead.
PROMPT_DATA is a JSONL file with prompt and label fields. Use a fresh SAVE_ROOT for each run.
Optional environment variables: NODE_IP, RAY_HEAD_ADDRESS, NUM_ROLLOUT, LOG_DIR.
EOF
  exit 0
fi

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/../utils/common_env.sh"
source "${SLIME_ROOT}/3rdparty/slime/scripts/models/qwen3.5-27B.sh"

: "${MODEL_PATH:?Set MODEL_PATH to the full Qwen3.8-27B Hugging Face checkpoint}"
: "${PROMPT_DATA:?Set PROMPT_DATA to a prompt/label JSONL file}"
: "${SAVE_ROOT:?Set SAVE_ROOT to the checkpoint output directory}"

LOAD_PATH="${TORCH_DIST_PATH:-${LOAD_PATH:-${MODEL_PATH}}}"
required_files=(
  "${MODEL_PATH}/config.json"
  "${PROMPT_DATA}"
)
if [[ -n "${TORCH_DIST_PATH:-}" ]]; then
  required_files+=("${TORCH_DIST_PATH}/latest_checkpointed_iteration.txt")
fi
for required in "${required_files[@]}"; do
  [[ -r "${required}" ]] || { echo "Cannot read ${required}" >&2; exit 1; }
done

check_slime_source
export RAY_ADDRESS="${RAY_HEAD_ADDRESS:-${NODE_IP:-127.0.0.1}:${RAY_PORT}}"
LOG_DIR="${LOG_DIR:-${SAVE_ROOT}/logs}"
mkdir -p "${SAVE_ROOT}" "${LOG_DIR}"
LOG_FILE="${LOG_DIR}/qwen3.8-27b-$(date '+%Y%m%d-%H%M%S')-$$.log"

echo "Qwen3.8-27B: Ray=${RAY_ADDRESS}"
echo "Training weights: ${LOAD_PATH}"
echo "Training log: ${LOG_FILE}"
train_command=(
  python3 -u "${SLIME_ROOT}/train.py"
  --actor-num-nodes 1 --actor-num-gpus-per-node 4 --rollout-num-gpus 2
  "${MODEL_ARGS[@]}"
  --hf-checkpoint "${MODEL_PATH}" --load "${LOAD_PATH}" --ref-load "${LOAD_PATH}"
  --save "${SAVE_ROOT}" --save-interval 99 --no-save-optim --no-load-optim --no-load-rng
  --prompt-data "${PROMPT_DATA}" --input-key prompt --label-key label --apply-chat-template
  --rm-type random --num-rollout "${NUM_ROLLOUT:-3}" --rollout-batch-size 1 --n-samples-per-prompt 4
  --rollout-max-response-len 32 --rollout-temperature 1 --global-batch-size 4
  --optimizer adam --lr 1e-6 --lr-decay-style constant --weight-decay 0.1
  --adam-beta1 0.9 --adam-beta2 0.98 --optimizer-cpu-offload
  --overlap-cpu-optimizer-d2h-h2d --use-precision-aware-optimizer
  --advantage-estimator grpo --kl-coef 0 --entropy-coef 0.001 --eps-clip 0.2
  --tensor-model-parallel-size 1 --pipeline-model-parallel-size 4
  --recompute-granularity full --recompute-method uniform --recompute-num-layers 1
  --use-dynamic-batch-size --calculate-per-token-loss --max-tokens-per-gpu 1024
  --rollout-num-gpus-per-engine 2 --sglang-mem-fraction-static 0.82
  --sglang-max-running-requests 4 --sglang-context-length 1024
  --sglang-attention-backend fa3 --sglang-page-size 64 --sglang-disable-radix-cache
  --sglang-disable-custom-all-reduce --attention-backend flash
  --attention-dropout 0 --hidden-dropout 0 --attention-softmax-in-fp32
  --accumulate-allreduce-grads-in-fp32 --no-gradient-accumulation-fusion
)
"${train_command[@]}" "$@" 2>&1 | tee "${LOG_FILE}"
