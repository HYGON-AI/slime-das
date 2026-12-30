#!/usr/bin/env bash
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

case ${1:-} in
  -h|--help)
    cat <<'EOF'
Usage: bash examples/coding_agent_rl/run_qwen38_27b_fully_async.sh [--dry-run] [Slime arguments...]

Set HF_CHECKPOINT, DATA_ROOT, SUNABAKO_CLUSTER and the CLI archives as in README.md.
For training, set RUN_ROOT, RAY_ADDRESS, RAY_DASHBOARD_ADDRESS and SOCKET_IFNAME.
--dry-run  Check local inputs and print the trainer command without contacting Ray.
EOF
    exit 0 ;;
esac

# The compatibility image also contains older copies of all three repositories.
example_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
SLIME_ROOT=$(cd -- "$example_dir/../.." && pwd)
export SLIME_ROOT
unset HCU_MEGATRON_ROOT HCU_MEGATRON_BRIDGE_ROOT MEGATRON_LM_ROOT MEGATRON_BRIDGE_ROOT
topo_file=${NCCL_TOPO_FILE:-}
export USE_HCU_CUSTOM_ALLREDUCE=${USE_HCU_CUSTOM_ALLREDUCE:-0}
# DTK's env.sh appends to optional library paths even on a clean shell.
set +u
source "$SLIME_ROOT/examples/utils/common_env.sh"
set -u
[[ -n "$topo_file" ]] || unset NCCL_TOPO_FILE
check_slime_source

upstream="$SLIME_ROOT/3rdparty/slime/examples/coding_agent_rl/run_qwen38_27b_fully_async.sh"
export MEGATRON_DIR="$MEGATRON_LM_ROOT"
export SGLANG_USE_CAUSAL_CONV1D=${SGLANG_USE_CAUSAL_CONV1D:-0}
export ROLLOUT_DATA_TRANSPORT=${ROLLOUT_DATA_TRANSPORT:-object-store}
export SERVER_CONCURRENCY=${SERVER_CONCURRENCY:-6}
export GROUP_PREFETCH_FACTOR=${GROUP_PREFETCH_FACTOR:-1}
export MAX_TOKENS_PER_GPU=${MAX_TOKENS_PER_GPU:-16384}
hcu_sglang_args=(
  --sglang-attention-backend "${SGLANG_ATTENTION_BACKEND:-fa3}"
  --sglang-page-size "${SGLANG_PAGE_SIZE:-64}"
  --sglang-disable-custom-all-reduce
  --recompute-loss-function
  --log-probs-chunk-size "${LOG_PROBS_CHUNK_SIZE:-256}"
  --no-pin-cpu-grads
  --no-pin-cpu-params
)
hcu_pythonpath=$PYTHONPATH
dry_run=false

# Source the pinned launcher to keep its model flags, CLI setup and sampling
# settings intact. Adapt only its Ray submission, including the private env file.
ray() {
  if [[ $# -lt 8 || $1 != job || $2 != submit || $3 != "--address=$RAY_DASHBOARD_ADDRESS" ||
        $4 != "--runtime-env=$RUNTIME_ENV" || $5 != -- || $6 != python ||
        $7 != -u || $8 != "$SLIME_ROOT/3rdparty/slime/train.py" ]]; then
    echo "Unexpected upstream Ray invocation. Check the pinned Coding Agent launcher." >&2
    return 2
  fi
  export PYTHONPATH="$hcu_pythonpath"
  python3 "$example_dir/utils/job.py" prepare "$RUNTIME_ENV" "$HF_CHECKPOINT" "$PROMPT_DATA" || return $?
  if [[ "$dry_run" == true ]]; then
    printf '%q ' python -u "$SLIME_ROOT/train.py" "${@:9}"
    printf '\n'
    return 0
  fi
  command ray "${@:1:7}" "$SLIME_ROOT/train.py" "${@:9}"
}

if [[ ${1:-} == --dry-run ]]; then
  shift
  dry_run=true
  # Upstream tees to run.log and refuses to overwrite it. Keep the user's
  # actual run directory untouched and isolate the upstream EXIT trap.
  preview=$(mktemp -d)
  trap 'rm -f -- "$preview/run.log"; rmdir -- "$preview"' EXIT
  (
    # The external Slime launcher reads these overrides only for the preview.
    # shellcheck source=/dev/null
    RUN_ROOT=$preview LOG_ROOT=$preview \
      RAY_ADDRESS=auto RAY_DASHBOARD_ADDRESS=http://localhost:8265 SOCKET_IFNAME=lo \
      source "$upstream" "${hcu_sglang_args[@]}" "$@"
  )
else
  # Upstream changes directory before submitting and removing its runtime file.
  # Resolve relative output paths first so the EXIT trap always finds it.
  : "${RUN_ROOT:?Set RUN_ROOT to a fresh shared experiment directory}"
  [[ $RUN_ROOT == /* || $RUN_ROOT == ?:/* ]] || RUN_ROOT="$PWD/$RUN_ROOT"
  LOG_ROOT=${LOG_ROOT:-$RUN_ROOT}
  [[ $LOG_ROOT == /* || $LOG_ROOT == ?:/* ]] || LOG_ROOT="$PWD/$LOG_ROOT"
  # The upstream launcher is supplied by the pinned Slime submodule.
  # shellcheck source=/dev/null
  source "$upstream" "${hcu_sglang_args[@]}" "$@"
fi
