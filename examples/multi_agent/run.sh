#!/usr/bin/env bash
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
MODEL_PATH= MODEL_CONFIG= PROMPT_DATA= SAVE_DIR=
colocate=()
disable_permute_fusion=false
extra_args=()

while (( $# )); do
  case "$1" in
    -h|--help)
      cat <<'EOF'
Usage: bash examples/multi_agent/run.sh --model-path PATH --model-config NAME_OR_PATH --prompt-data PATH [options]

  --model-path PATH        Hugging Face weights directory (required)
  --model-config NAME      Megatron model script name or path (required)
  --prompt-data PATH       Training JSONL (required)
  --save-root DIR          Save checkpoints in DIR/checkpoints (or set SAVE_ROOT)
  --save DIR               Use this exact checkpoint directory instead
  --load-path PATH         Initial weights or checkpoint (defaults to --model-path)
  --ray-address ADDR       Ray cluster address (defaults to the local session)
  --colocate               Share GPUs between training and rollout (default: separate)
  --no-moe-permute-fusion  Remove --moe-permute-fusion from the model script's arguments

Pass GPU counts, parallelism, batch sizes and sequence lengths as Slime arguments.
See examples/multi_agent/README.md for complete commands. Use -- to stop parsing launcher options.
EOF
      exit 0 ;;
    --) shift; break ;;
    --colocate) colocate=(--colocate); shift; continue ;;
    --no-colocate) colocate=(); shift; continue ;;
    --no-moe-permute-fusion) disable_permute_fusion=true; shift; continue ;;
    --model|--model=*) echo "Use --model-path PATH to select the model directory." >&2; exit 2 ;;
    --model-path)   option=MODEL_PATH ;;
    --model-config) option=MODEL_CONFIG ;;
    --prompt-data)  option=PROMPT_DATA ;;
    --save-root)    option=SAVE_ROOT ;;
    --save)         option=SAVE_DIR ;;
    --load-path)    option=LOAD_PATH ;;
    --ray-address)  option=RAY_ADDRESS ;;
    *) extra_args+=("$1"); shift; continue ;;
  esac
  if [[ -z "${2:-}" || "$2" == -* ]]; then
    echo "Missing value for $1" >&2
    exit 2
  fi
  printf -v "$option" '%s' "$2"
  shift 2
done

missing=()
[[ -n "$MODEL_PATH" ]] || missing+=(--model-path)
[[ -n "$MODEL_CONFIG" ]] || missing+=(--model-config)
[[ -n "$PROMPT_DATA" ]] || missing+=(--prompt-data)
if (( ${#missing[@]} )); then
  echo "Missing required options: ${missing[*]}" >&2
  exit 2
fi
if [[ -z "$SAVE_DIR" ]]; then
  SAVE_DIR="${SAVE_ROOT:?Pass --save-root, --save or set SAVE_ROOT}/checkpoints"
fi

# Respect an unset topology file even if DTK sets one during initialization.
topo_file="${NCCL_TOPO_FILE:-}"
source "$SCRIPT_DIR/../utils/common_env.sh"
[[ -n "$topo_file" ]] || unset NCCL_TOPO_FILE
if [[ "${RAY_ADDRESS:-auto}" == auto && -r "$RAY_TMPDIR/ray_current_cluster" ]]; then
  RAY_ADDRESS="$(<"$RAY_TMPDIR/ray_current_cluster")"
fi
if [[ -z "${RAY_ADDRESS:-}" && -n "${NODE_IP:-}" ]]; then
  RAY_ADDRESS="$NODE_IP:$RAY_PORT"
fi
export RAY_ADDRESS="${RAY_ADDRESS:-auto}"

if [[ "$MODEL_CONFIG" != */* ]]; then
  name="${MODEL_CONFIG%.sh}.sh"
  MODEL_CONFIG="$SLIME_ROOT/scripts/models/$name"
  [[ -e "$MODEL_CONFIG" ]] || MODEL_CONFIG="$SLIME_ROOT/3rdparty/slime/scripts/models/$name"
fi
for file in "$MODEL_PATH/config.json" "$PROMPT_DATA"; do
  [[ -f "$file" && -r "$file" ]] || { echo "Cannot read $file" >&2; exit 1; }
done
if [[ ! -f "$MODEL_CONFIG" || ! -r "$MODEL_CONFIG" ]]; then
  echo "Cannot read model configuration $MODEL_CONFIG" >&2
  exit 2
fi

# Some model scripts accept the checkpoint's RoPE base. Leave their defaults intact if absent.
rope="$(python3 - "$MODEL_PATH/config.json" <<'PY'
import json
import sys

try:
    with open(sys.argv[1], encoding="utf-8") as f:
        config = json.load(f)
except (OSError, ValueError) as exc:
    raise SystemExit(f"Cannot read model configuration {sys.argv[1]}: {exc}") from None
if not isinstance(config, dict):
    raise SystemExit(f"Expected a JSON object in {sys.argv[1]}")
text = config.get("text_config")
if not isinstance(text, dict):
    text = config
params = text.get("rope_parameters") or {}
if not isinstance(params, dict):
    raise SystemExit(f"Expected a JSON object for rope_parameters in {sys.argv[1]}")
rope = params.get("rope_theta", text.get("rope_theta"))
if rope is not None:
    if type(rope) not in (int, float) or not 0 < rope < float("inf") or rope != int(rope):
        raise SystemExit(f"Expected a positive integer rope_theta in {sys.argv[1]}")
    print(int(rope))
PY
)"
if [[ -n "$rope" ]]; then MODEL_ARGS_ROTARY_BASE="${MODEL_ARGS_ROTARY_BASE:-$rope}"; fi
MODEL_ARGS=()
source "$MODEL_CONFIG"
# Megatron only provides a positive flag, so suppress it before forwarding MODEL_ARGS.
if [[ "$disable_permute_fusion" == true ]]; then
  for i in "${!MODEL_ARGS[@]}"; do
    if [[ "${MODEL_ARGS[i]}" == --moe-permute-fusion ]]; then unset 'MODEL_ARGS[i]'; fi
  done
fi
(( ${#MODEL_ARGS[@]} )) || { echo "$MODEL_CONFIG must define MODEL_ARGS" >&2; exit 2; }

check_slime_source
mkdir -p "$SAVE_DIR"
exec python3 -u "$SLIME_ROOT/train.py" "${MODEL_ARGS[@]}" \
  --hf-checkpoint "$MODEL_PATH" --load "${LOAD_PATH:-$MODEL_PATH}" --save "$SAVE_DIR" \
  "${colocate[@]}" --no-offload-train \
  --custom-generate-function-path examples.multi_agent.rollout_with_multi_agents.generate_with_multi_agents \
  --prompt-data "$PROMPT_DATA" --input-key prompt --label-key label --apply-chat-template \
  --apply-chat-template-kwargs '{"enable_thinking":true}' --rollout-skip-special-tokens \
  --rollout-shuffle --rollout-temperature 1 \
  --recompute-granularity full --recompute-method uniform --recompute-num-layers 1 --use-dynamic-batch-size \
  --optimizer adam --lr 1e-6 --lr-decay-style constant --weight-decay 0.1 \
  --adam-beta1 0.9 --adam-beta2 0.98 --optimizer-cpu-offload \
  --overlap-cpu-optimizer-d2h-h2d --use-precision-aware-optimizer \
  --advantage-estimator grpo --eps-clip 0.2 --disable-rewards-normalization --entropy-coef 0.0 \
  --sglang-attention-backend fa3 --sglang-page-size 64 --sglang-disable-cuda-graph \
  --sglang-disable-radix-cache --sglang-disable-custom-all-reduce \
  --attention-dropout 0.0 --attention-softmax-in-fp32 --hidden-dropout 0.0 --attention-backend flash \
  --accumulate-allreduce-grads-in-fp32 --no-gradient-accumulation-fusion \
  "${extra_args[@]}" "$@"
