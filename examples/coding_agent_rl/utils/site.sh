#!/usr/bin/env bash
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
# Read the shared configuration files as data. Never execute assignments from them.
load_coding_site() {
    local utils_dir
    utils_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
    local config=${CODING_RL_CONFIG:-$utils_dir/site.env}
    if [[ ! -f $config || ! -r $config ]]; then
        echo "无法读取集群配置 $config，请复制并填写 utils/site.env.example。" >&2
        return 2
    fi
    CODING_RL_CONFIG=$(realpath -- "$config") || return 2
    export CODING_RL_CONFIG

    # Optional experiment-layer config: CLI env vars > train.env > smart defaults.
    local train_config=${CODING_RL_TRAIN_CONFIG:-}
    if [[ -n $train_config ]]; then
        if [[ ! -f $train_config || ! -r $train_config ]]; then
            echo "无法读取实验配置 $train_config，请参考 utils/train.env.example。" >&2
            return 2
        fi
        train_config=$(realpath -- "$train_config") || return 2
    elif [[ -f $utils_dir/train.env && -r $utils_dir/train.env ]]; then
        train_config=$(realpath -- "$utils_dir/train.env") || return 2
    fi
    export CODING_RL_TRAIN_CONFIG="$train_config"

    local line key value
    local -A seen=()
    local fields=(GPU_HOSTS SANDBOX_HOSTS SOCKET_IFNAME NCCL_IB_HCA
        BASE TOOLS HF_CHECKPOINT DATA_ROOT SANDBOX_DISK IMAGE SSH_USER SSH_PORT
        SANDBOX_PORT RAY_PORT RAY_DASHBOARD_PORT RAY_DASHBOARD_AGENT_LISTEN_PORT
        RAY_DASHBOARD_AGENT_GRPC_PORT)
    while IFS= read -r line || [[ -n $line ]]; do
        line=${line%$'\r'}
        [[ $line =~ ^[[:space:]]*(#|$) ]] && continue
        # Old profiles may still name a separate coordinator or pin an image ID.
        [[ $line == COORDINATOR=* || $line == IMAGE_ID=* ]] && continue
        key=${line%%=*}
        value=${line#*=}
        if [[ $line != *=* || ! $key =~ ^[A-Z_]+$ || " ${fields[*]} " != *" $key "* ]]; then
            echo "未知集群配置项 $key，请使用 site.env.example 中的 KEY=值 格式。" >&2
            return 2
        fi
        if [[ -n ${seen[$key]:-} || -z $value || $value == *'<'* || $value == *'>'* ]]; then
            echo "请检查 $key，替换完整的 <占位符>，不要留空或重复填写。" >&2
            return 2
        fi
        seen[$key]=1
        export "$key=$value"
    done < "$CODING_RL_CONFIG"
    for key in "${fields[@]}"; do
        [[ -n ${seen[$key]:-} ]] || { echo "集群配置缺少 $key" >&2; return 2; }
    done
    for key in BASE TOOLS HF_CHECKPOINT DATA_ROOT SANDBOX_DISK; do
        value=${!key}
        [[ $value == /* && $value != / && $value != *:* ]] ||
            { echo "$key 需要填写绝对目录路径。" >&2; return 2; }
        export "$key=${value%/}"
    done
    local -a hosts
    for key in GPU_HOSTS SANDBOX_HOSTS; do
        read -ra hosts <<<"${!key}"
        export "$key=${hosts[*]}"
    done

    # Load optional experiment-layer overrides without clobbering explicit CLI env vars.
    local train_fields=(
        ACTOR_NUM_NODES ROLLOUT_NUM_GPUS ROLLOUT_GPUS_PER_ENGINE
        TP_SIZE CP_SIZE GPUS_PER_NODE CPUS_PER_NODE
        NUM_ROLLOUT SAVE_INTERVAL ROLLOUT_BATCH_SIZE SAMPLES_PER_PROMPT LR LOAD_CHECKPOINT
        MAX_CONTEXT_LEN MAX_RESPONSE_LEN MAX_TOKENS_PER_GPU LOG_PROBS_CHUNK_SIZE
        SERVER_CONCURRENCY MAX_RUNNING_REQUESTS GROUP_PREFETCH_FACTOR FLUSH_CACHE_INTERVAL
        SGLANG_MEM_FRACTION ENABLE_HICACHE HICACHE_RATIO ROLLOUT_DATA_TRANSPORT
        SUNABAKO_MEMORY_MB SUNABAKO_PIDS_MAX EXTRA_TRAIN_ARGS
    )
    local -A train_seen=()
    if [[ -n $train_config ]]; then
        while IFS= read -r line || [[ -n $line ]]; do
            line=${line%$'\r'}
            [[ $line =~ ^[[:space:]]*(#|$) ]] && continue
            key=${line%%=*}
            value=${line#*=}
            if [[ $line != *=* || ! $key =~ ^[A-Z_]+$ || " ${train_fields[*]} " != *" $key "* ]]; then
                echo "未知实验配置项 $key，请参考 utils/train.env.example。" >&2
                return 2
            fi
            if [[ -n ${train_seen[$key]:-} ]]; then
                echo "实验配置 $train_config 中存在重复项 $key。" >&2
                return 2
            fi
            train_seen[$key]=1
            [[ -n $value ]] || continue
            if [[ -z ${!key+x} || -z ${!key} ]]; then
                export "$key=$value"
            fi
        done < "$train_config"
    fi

    # Derive defaults for unspecified experiment parameters.
    local -a _gpu_list
    read -ra _gpu_list <<<"$GPU_HOSTS"
    local num_gpu_hosts=${#_gpu_list[@]}
    export GPUS_PER_NODE="${GPUS_PER_NODE:-8}"
    export CPUS_PER_NODE="${CPUS_PER_NODE:-64}"
    if [[ -z ${ACTOR_NUM_NODES:-} ]]; then
        if (( num_gpu_hosts >= 8 )); then
            ACTOR_NUM_NODES=6
        else
            ACTOR_NUM_NODES=3
        fi
    fi
    export ACTOR_NUM_NODES
    if [[ -z ${ROLLOUT_NUM_GPUS:-} ]]; then
        if [[ $ACTOR_NUM_NODES =~ ^[0-9]+$ && $GPUS_PER_NODE =~ ^[0-9]+$ ]]; then
            ROLLOUT_NUM_GPUS=$(( (num_gpu_hosts - ACTOR_NUM_NODES) * GPUS_PER_NODE ))
        else
            ROLLOUT_NUM_GPUS=-1
        fi
    fi
    export ROLLOUT_NUM_GPUS
    export ROLLOUT_GPUS_PER_ENGINE="${ROLLOUT_GPUS_PER_ENGINE:-2}"
    export TP_SIZE="${TP_SIZE:-4}"
    if [[ -z ${CP_SIZE:-} ]]; then
        if [[ $ACTOR_NUM_NODES =~ ^[0-9]+$ ]] && (( ACTOR_NUM_NODES >= 6 )); then
            CP_SIZE=4
        else
            CP_SIZE=2
        fi
    fi
    export CP_SIZE
    if [[ -z ${SERVER_CONCURRENCY:-} ]]; then
        if [[ $ROLLOUT_NUM_GPUS =~ ^[0-9]+$ ]] && (( ROLLOUT_NUM_GPUS <= 16 )); then
            SERVER_CONCURRENCY=9
        else
            SERVER_CONCURRENCY=6
        fi
    fi
    export SERVER_CONCURRENCY

    export ROLLOUT_BATCH_SIZE="${ROLLOUT_BATCH_SIZE:-8}"
    export SAMPLES_PER_PROMPT="${SAMPLES_PER_PROMPT:-8}"
    export MAX_CONTEXT_LEN="${MAX_CONTEXT_LEN:-262144}"
    export MAX_RESPONSE_LEN="${MAX_RESPONSE_LEN:-131072}"
    export MAX_TOKENS_PER_GPU="${MAX_TOKENS_PER_GPU:-16384}"
    export LOG_PROBS_CHUNK_SIZE="${LOG_PROBS_CHUNK_SIZE:-256}"
    export MAX_RUNNING_REQUESTS="${MAX_RUNNING_REQUESTS:-8}"
    export GROUP_PREFETCH_FACTOR="${GROUP_PREFETCH_FACTOR:-1}"
    export FLUSH_CACHE_INTERVAL="${FLUSH_CACHE_INTERVAL:-3}"
    export SGLANG_MEM_FRACTION="${SGLANG_MEM_FRACTION:-0.8}"
    export ENABLE_HICACHE="${ENABLE_HICACHE:-1}"
    export HICACHE_RATIO="${HICACHE_RATIO:-2}"
    export ROLLOUT_DATA_TRANSPORT="${ROLLOUT_DATA_TRANSPORT:-object-store}"
    export NUM_ROLLOUT="${NUM_ROLLOUT:-10}"
    export SAVE_INTERVAL="${SAVE_INTERVAL:-0}"
    export SUNABAKO_MEMORY_MB="${SUNABAKO_MEMORY_MB:-8192}"
    export SUNABAKO_PIDS_MAX="${SUNABAKO_PIDS_MAX:-1024}"
    for key in LR LOAD_CHECKPOINT EXTRA_TRAIN_ARGS; do
        if [[ -n ${!key:-} ]]; then
            export "$key=${!key}"
        else
            unset "$key"
        fi
    done

    python3 -B - <<'PY' || return 2
import ipaddress
import math
import os
import re

addresses = []
for key, min_count in (("GPU_HOSTS", 2), ("SANDBOX_HOSTS", 1)):
    items = os.environ[key].split()
    if len(items) < min_count:
        raise SystemExit(f"{key} 至少需要 {min_count} 个 IPv4 地址，用空格分隔。")
    try:
        addresses.extend(ipaddress.IPv4Address(item) for item in items)
    except ValueError as exc:
        raise SystemExit(f"{key} 地址无效: {exc}")
if len(set(addresses)) != len(addresses):
    raise SystemExit("训练节点和沙箱节点的 IP 不能重复。")
if not re.fullmatch(r"\w[\w./:-]*:\w[\w.-]*", os.environ["IMAGE"], re.ASCII):
    raise SystemExit("IMAGE 请填写完整的镜像名:标签。")
for key in ("SSH_PORT", "SANDBOX_PORT", "RAY_PORT", "RAY_DASHBOARD_PORT",
            "RAY_DASHBOARD_AGENT_LISTEN_PORT", "RAY_DASHBOARD_AGENT_GRPC_PORT"):
    value = os.environ[key]
    if not value.isdecimal() or not (1024 if key == "SANDBOX_PORT" else 1) <= int(value) <= 65535:
        raise SystemExit(f"{key} 端口无效。")

def pos_int(name, min_val=1):
    raw = os.environ[name]
    if not raw.isdecimal() or int(raw) < min_val:
        raise SystemExit(f"{name} 必须为 >= {min_val} 的整数，当前为 {raw!r}。")
    return int(raw)

num_gpu_hosts = len(os.environ["GPU_HOSTS"].split())
gpus_per_node = pos_int("GPUS_PER_NODE")
pos_int("CPUS_PER_NODE")
actor_nodes = pos_int("ACTOR_NUM_NODES")
rollout_gpus = pos_int("ROLLOUT_NUM_GPUS", 1)
rollout_gpus_per_engine = pos_int("ROLLOUT_GPUS_PER_ENGINE")
tp_size = pos_int("TP_SIZE")
cp_size = pos_int("CP_SIZE")
pp_size = 3
total_gpus = num_gpu_hosts * gpus_per_node
actor_gpus = actor_nodes * gpus_per_node
if actor_gpus + rollout_gpus > total_gpus:
    raise SystemExit(
        f"GPU 资源不足：ACTOR_NUM_NODES({actor_nodes})*{gpus_per_node} + ROLLOUT_NUM_GPUS({rollout_gpus}) "
        f"= {actor_gpus + rollout_gpus}，超过 {num_gpu_hosts} 台 GPU 节点总卡数 {total_gpus}。"
    )
if actor_gpus % (tp_size * pp_size * cp_size) != 0:
    raise SystemExit(
        f"训练卡数 {actor_gpus}（{actor_nodes}*{gpus_per_node}）无法被 TP({tp_size})*PP({pp_size})*CP({cp_size})="
        f"{tp_size * pp_size * cp_size} 整除。"
    )
if rollout_gpus % rollout_gpus_per_engine != 0:
    raise SystemExit(
        f"ROLLOUT_NUM_GPUS({rollout_gpus}) 无法被 ROLLOUT_GPUS_PER_ENGINE({rollout_gpus_per_engine}) 整除。"
    )

pos_int("NUM_ROLLOUT")
pos_int("SAVE_INTERVAL", 0)
pos_int("ROLLOUT_BATCH_SIZE")
pos_int("SAMPLES_PER_PROMPT")
max_ctx = pos_int("MAX_CONTEXT_LEN")
max_resp = pos_int("MAX_RESPONSE_LEN")
if max_resp > max_ctx:
    raise SystemExit(f"MAX_RESPONSE_LEN({max_resp}) 不能大于 MAX_CONTEXT_LEN({max_ctx})。")
pos_int("MAX_TOKENS_PER_GPU")
pos_int("LOG_PROBS_CHUNK_SIZE")
pos_int("SERVER_CONCURRENCY")
pos_int("MAX_RUNNING_REQUESTS")
pos_int("GROUP_PREFETCH_FACTOR")
pos_int("FLUSH_CACHE_INTERVAL")
pos_int("HICACHE_RATIO")
pos_int("SUNABAKO_PIDS_MAX")
if os.environ["SUNABAKO_MEMORY_MB"] not in ("4096", "8192"):
    raise SystemExit(f"SUNABAKO_MEMORY_MB 必须为 4096 或 8192，当前为 {os.environ['SUNABAKO_MEMORY_MB']!r}。")
if os.environ["ENABLE_HICACHE"] not in ("0", "1"):
    raise SystemExit(f"ENABLE_HICACHE 必须为 0 或 1，当前为 {os.environ['ENABLE_HICACHE']!r}。")
if os.environ["ROLLOUT_DATA_TRANSPORT"] not in ("object-store", "straw"):
    raise SystemExit(f"ROLLOUT_DATA_TRANSPORT 必须为 object-store 或 straw。")
try:
    mem_frac = float(os.environ["SGLANG_MEM_FRACTION"])
    if not (0 < mem_frac <= 1.0) or not math.isfinite(mem_frac):
        raise ValueError
except ValueError:
    raise SystemExit(f"SGLANG_MEM_FRACTION 必须为 (0, 1] 内的数值。")
if "LR" in os.environ:
    try:
        lr = float(os.environ["LR"])
        if not (lr > 0 and math.isfinite(lr)):
            raise ValueError
    except ValueError:
        raise SystemExit(f"LR 必须为正浮点数，当前为 {os.environ['LR']!r}。")
if "LOAD_CHECKPOINT" in os.environ:
    ckpt = os.environ["LOAD_CHECKPOINT"]
    if not ckpt.startswith("/") or ckpt == "/" or ":" in ckpt:
        raise SystemExit(f"LOAD_CHECKPOINT 必须为绝对路径，当前为 {ckpt!r}。")
PY
    export GPU_IPS="$GPU_HOSTS" SANDBOX_IPS="$SANDBOX_HOSTS" HEAD_IP="${GPU_HOSTS%% *}"

    # Keep credentials separate from the repository, user SSH keys and per-job logs.
    SB_ROOT="$BASE/sessions/q38-auto"
    export SSH_DIR="$SB_ROOT/ssh" SUNABAKO_CLUSTER="$SB_ROOT/cluster.json"
    export PROMPT_DATA="$DATA_ROOT/train-mixed.jsonl" SUNABAKO_IMAGES="$DATA_ROOT/images.json"
    export SLIME_AGENT_CODEX_NATIVE_TARBALL="$TOOLS/agent-a.tgz"
    export SLIME_AGENT_CC_NATIVE_TARBALL="$TOOLS/claude.tgz"
    export SUNABAKO_ALLOW_TEST_MEMORY=0 ADAPTER_PUBLIC_HOST=auto ADAPTER_PORT=0
    export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=disabled
    unset WANDB_PROJECT NCCL_TOPO_FILE
}

# Both orchestration and Docker/Ray commands run directly on the first training host.
run_on_node() {
    local host=$1 command
    shift
    if [[ $host == "$HEAD_IP" ]]; then
        "$@" </dev/null
        return
    fi
    local -a ssh_args=(-nT -p "$SSH_PORT" -o BatchMode=yes -o StrictHostKeyChecking=yes -o ConnectTimeout=10
        -o ServerAliveInterval=30 -o ServerAliveCountMax=4)
    [[ -z ${SSH_KEY:-} ]] || ssh_args+=(-i "$SSH_KEY" -o IdentitiesOnly=yes)
    [[ -z ${SSH_KNOWN_HOSTS:-} ]] || ssh_args+=(-o "UserKnownHostsFile=$SSH_KNOWN_HOSTS")
    # SSH passes one command string to the remote shell. Preserve every argument.
    printf -v command '%q ' "$@"
    ssh_args+=("$SSH_USER@$host" "${command% }")
    ssh "${ssh_args[@]}"
}
