#!/usr/bin/env bash
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
# The first training host manages the sandbox session and runs the Ray head.
set -euo pipefail
umask 077

usage() {
    cat <<'EOF'
Usage: bash examples/coding_agent_rl/run.sh [--config FILE] [--train-config FILE] [MODE]

Layer 1 (cluster):   utils/site.env (from utils/site.env.example), or --config / CODING_RL_CONFIG.
Layer 2 (training):  optional utils/train.env (from utils/train.env.example), or --train-config / CODING_RL_TRAIN_CONFIG.
Precedence:          CLI env vars > train.env > defaults.
Run on the first of GPU_HOSTS. It manages the remaining GPU hosts and SANDBOX_HOSTS.

  (no arguments)      Prepare or reuse sandboxes, verify connectivity, then train.
  --dry-run           Check inputs and hosts without starting containers or Ray.
  --start-sandboxes   Start or reuse sandbox services without checking HCU nodes.
  --verify            Verify existing sandbox services from all GPU hosts.
  --prepare           Start and verify sandbox services without training.
  --status            Show the latest run and its log.
  --stop              Stop only the latest training containers.
  --stop-sandboxes    Release sandbox services and local rootfs copies.
  -h, --help          Show this help.

Training defaults: NUM_ROLLOUT=10 SAVE_INTERVAL=0
EOF
}

fail() { echo "$*" >&2; exit 1; }
while (( $# > 0 )); do
    case "$1" in
        --config)
            [[ -n ${2:-} && $2 != -* ]] || { echo 'Usage: run.sh [--config FILE] [--train-config FILE] [MODE]' >&2; exit 2; }
            export CODING_RL_CONFIG=$2
            shift 2
            ;;
        --train-config)
            [[ -n ${2:-} && $2 != -* ]] || { echo 'Usage: run.sh [--config FILE] [--train-config FILE] [MODE]' >&2; exit 2; }
            export CODING_RL_TRAIN_CONFIG=$2
            shift 2
            ;;
        *)
            break
            ;;
    esac
done
(( $# <= 1 )) || { echo '一次只能选择一种模式，请查看 run.sh --help。' >&2; exit 2; }
mode=${1-start}
case "$mode" in
    -h|--help) usage; exit 0 ;;
    start|--dry-run|--start-sandboxes|--verify|--prepare|--status|--stop|--stop-sandboxes) ;;
    *) echo "无效参数 $mode，请查看 run.sh --help。" >&2; exit 2 ;;
esac

here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/utils" && pwd)
repo=$(cd "$here/../../.." && pwd)
# shellcheck source=examples/coding_agent_rl/utils/site.sh
source "$here/site.sh"
load_coding_site
ip -o -4 addr show | awk -v head="$HEAD_IP" 'split($4,a,"/") && a[1]==head {found=1} END {exit !found}' ||
    fail "请登录 GPU_HOSTS 的第一个训练节点 $HEAD_IP，在宿主机上执行此命令。"

[[ -z ${SANDBOX_UNPACK_CONCURRENCY:-} || $SANDBOX_UNPACK_CONCURRENCY =~ ^[1-9][0-9]*$ ]] ||
    fail 'SANDBOX_UNPACK_CONCURRENCY 必须为正整数。'

node() {
    local action=$1 ip=$2
    shift 2
    local -a env_args=("CODING_RL_CONFIG=$CODING_RL_CONFIG")
    [[ -z ${CODING_RL_TRAIN_CONFIG:-} ]] || env_args+=("CODING_RL_TRAIN_CONFIG=$CODING_RL_TRAIN_CONFIG")
    [[ -z ${SANDBOX_UNPACK_CONCURRENCY:-} ]] || env_args+=("SANDBOX_UNPACK_CONCURRENCY=$SANDBOX_UNPACK_CONCURRENCY")
    run_on_node "$ip" env "${env_args[@]}" \
        bash "$here/node.sh" "$action" "$ip" "$@" || fail "$ip 的 $action 操作失败。"
}

# Resolve the tag afresh for each invocation, including sandbox-only preparation.
first_image=
check_node() {
    local ip=$1 current
    current=$(node check "$ip")
    [[ -n $current ]] || fail "$ip 未返回镜像 $IMAGE 的检查结果。"
    if [[ -z $first_image ]]; then
        first_image=$current
        first_host=$ip
    elif [[ $current != "$first_image" ]]; then
        fail "$ip 和 $first_host 上的 $IMAGE 指向不同镜像，请统一版本后重试。"
    fi
}

# Never source a pointer file as shell code, especially when stopping containers.
if [[ $mode == --status || $mode == --stop ]]; then
    [[ -s $SB_ROOT/latest ]] || fail "还没有通过此入口提交过训练。"
    read -r name < "$SB_ROOT/latest"
    [[ $name =~ ^q38-[0-9]{8}-[0-9]{6}-[a-zA-Z0-9]{8}$ ]] || fail "无效的作业目录名。"
    export RUN_ROOT="$BASE/runs/$name" CONTAINER_NAME="slime-$name"
    [[ -d $RUN_ROOT ]] || fail "找不到 $RUN_ROOT"
    echo "训练目录 $RUN_ROOT"
    if [[ $mode == --stop ]]; then
        for ip in $GPU_HOSTS; do node stop-training "$ip" "$CONTAINER_NAME"; done
        echo "已检查并清理 $CONTAINER_NAME，沙箱已保留。"
        exit 0
    fi
    if [[ -f $RUN_ROOT/exit.code ]]; then
        echo "退出码 $(cat "$RUN_ROOT/exit.code")"
    else
        echo "尚无退出码，正在检查 Head 容器。"
        node status "$HEAD_IP" "$CONTAINER_NAME"
    fi
    tail -n 25 "$RUN_ROOT/launcher.log"
    exit 0
fi

if [[ $mode != --dry-run ]]; then
    mkdir -p "$SB_ROOT"
    exec 9>"$SB_ROOT/launch.lock"
    flock -n 9 || fail "已有准备或训练任务在运行，请勿重复提交。"
fi

read -ra _gpu_arr <<<"$GPU_HOSTS"
read -ra _sb_arr <<<"$SANDBOX_HOSTS"

if [[ $mode == --stop-sandboxes ]]; then
    for ip in $GPU_HOSTS; do node idle "$ip"; done
    stop_pids=()
    stop_ips=()
    stop_failed=()
    for ip in $SANDBOX_HOSTS; do
        node stop "$ip" &
        stop_pids+=("$!")
        stop_ips+=("$ip")
    done
    for i in "${!stop_pids[@]}"; do
        rc=0
        wait "${stop_pids[$i]}" || rc=$?
        if (( rc != 0 )); then
            stop_failed+=("${stop_ips[$i]}")
        fi
    done
    (( ${#stop_failed[@]} == 0 )) || fail "沙箱清理失败: ${stop_failed[*]}"
    RUN_ROOT="$SB_ROOT" python3 "$here/sandbox_node.py" finish
    rm -f -- "$SSH_DIR"/{config,slime-hosts,slime-sandbox}
    echo "${#_sb_arr[@]} 台沙箱已释放，训练日志和共享数据已保留。"
    exit 0
fi

start_sandboxes() {
    echo "启动或复用沙箱。日志目录 $SB_ROOT"
    RUN_ROOT="$SB_ROOT" python3 "$here/sandbox_node.py" prepare
    local -a pids=() ips=() failed=()
    local ip i rc
    for ip in $SANDBOX_HOSTS; do
        (
            set -o pipefail
            node start "$ip" 2>&1 | tee "$SB_ROOT/start-$ip.log"
        ) &
        pids+=("$!")
        ips+=("$ip")
    done
    for i in "${!pids[@]}"; do
        rc=0
        wait "${pids[$i]}" || rc=$?
        if (( rc != 0 )); then
            failed+=("${ips[$i]}")
        fi
    done
    (( ${#failed[@]} == 0 )) || fail "沙箱启动失败: ${failed[*]}，请查看 $SB_ROOT/start-*.log。"
}

if [[ $mode == --verify ]]; then
    for path in "$SUNABAKO_CLUSTER" "$SB_ROOT/sandbox-auth/client"; do
        [[ -s $path ]] || fail '尚未准备沙箱，请先执行 bash examples/coding_agent_rl/run.sh --start-sandboxes'
    done
fi

echo "检查运行工具"
[[ -s $TOOLS/SHA256SUMS ]] ||
    fail "缺少 $TOOLS/SHA256SUMS，请按 README 第 1.2 节准备共享工具目录。"
(cd "$TOOLS" && sha256sum -c SHA256SUMS)
# Staging the task images on CPU hosts does not require idle HCU nodes.
if [[ $mode == --start-sandboxes ]]; then
    for ip in $SANDBOX_HOSTS; do check_node "$ip"; done
    start_sandboxes
    echo "${#_sb_arr[@]} 台沙箱服务已就绪。下一步请执行 bash examples/coding_agent_rl/run.sh --verify"
    exit 0
fi

# Preview and submission use the same script and training arguments.
trainer=examples/coding_agent_rl/run_qwen38_27b_fully_async.sh
trainer_args=(--start-rollout-id 0 --sglang-cuda-graph-max-bs-decode "$MAX_RUNNING_REQUESTS")
if [[ -n ${LR:-} ]]; then
    trainer_args+=(--lr "$LR")
fi
if [[ -n ${EXTRA_TRAIN_ARGS:-} ]]; then
    mapfile -t _extra_args < <(python3 -c 'import os, shlex; print("\n".join(shlex.split(os.environ["EXTRA_TRAIN_ARGS"])))')
    trainer_args+=("${_extra_args[@]}")
fi

# A new checkout may not have the HCU overrides yet. Preview in a private copy
# so even the first --dry-run can check the actual launcher without changing it.
preview() (
    cd "$repo"
    work=$(mktemp -d /tmp/coding-rl-preview.XXXXXXXX)
    trap 'rm -rf -- "$work"' EXIT
    export TMPDIR="$work" XDG_CACHE_HOME="$work/cache" RAY_TMPDIR="$work/ray"
    ln -s "$(command -v python3)" "$work/python"
    export PATH="$work:$PATH"
    RUN_ROOT="$work" python3 "$here/sandbox_node.py" preview
    export SUNABAKO_CLUSTER="$work/cluster.json"
    if ! python3 -B tools/prepare_slime.py check >/dev/null 2>&1; then
        mkdir -p "$work/src/3rdparty"
        cp -a .git tools examples hcu_slime train.py "$work/src/"
        cp -a 3rdparty/slime "$work/src/3rdparty/"
        cd "$work/src"
        python3 -B tools/prepare_slime.py apply >/dev/null
    fi
    bash "$trainer" --dry-run "${trainer_args[@]}" > "$work/preview.log" 2>&1 || {
        tail -n 25 "$work/preview.log" >&2
        exit 1
    }
    grep -Eq "Checked [0-9]+ image mappings for ${#_sb_arr[@]} sandbox nodes\." "$work/preview.log" ||
        fail "任务映射或沙箱节点数校验失败（期望 ${#_sb_arr[@]} 台沙箱）。"
    if [[ $mode == --dry-run ]]; then tail -n 1 "$work/preview.log"; fi
)

total_nodes=$(( ${#_gpu_arr[@]} + ${#_sb_arr[@]} ))
echo "[1/3] 检查模型、数据和 $total_nodes 台节点（训练 ${ACTOR_NUM_NODES} 节点 / 推理 ${ROLLOUT_NUM_GPUS} 卡 / 沙箱 ${#_sb_arr[@]} 节点，TP=${TP_SIZE} PP=3 CP=${CP_SIZE}，ctx=${MAX_CONTEXT_LEN}）"
python3 -B "$here/job.py" check-data "$HF_CHECKPOINT" "$PROMPT_DATA"
preview
for ip in $GPU_HOSTS $SANDBOX_HOSTS; do
    check_node "$ip"
    echo "$ip OK"
done
if [[ $mode == --dry-run ]]; then
    echo '预检通过。未启动沙箱、Ray 或训练。'
    exit 0
fi

if [[ $mode != --verify ]]; then start_sandboxes; fi
echo "[2/3] 验证 ${#_gpu_arr[@]} × ${#_sb_arr[@]} 条连接。日志目录 $SB_ROOT"
mkdir -p "$SSH_DIR"
verify_pids=()
verify_ips=()
verify_failed=()
for ip in $GPU_HOSTS; do
    log="$SB_ROOT/verify-$ip.log"
    (
        set -o pipefail
        node verify "$ip" 2>&1 | tee "$log"
    ) &
    verify_pids+=("$!")
    verify_ips+=("$ip")
done
for i in "${!verify_pids[@]}"; do
    rc=0
    wait "${verify_pids[$i]}" || rc=$?
    if (( rc != 0 )); then
        verify_failed+=("${verify_ips[$i]}")
    fi
done
(( ${#verify_failed[@]} == 0 )) || fail "节点回连验证失败: ${verify_failed[*]}，请查看 $SB_ROOT/verify-*.log。"
for ip in $GPU_HOSTS; do
    log="$SB_ROOT/verify-$ip.log"
    for ((index = 0; index < ${#_sb_arr[@]}; index++)); do
        grep -Fq "$ip verified sandbox-$index SSH, PRoot, delegated limits and callback" "$log" ||
            fail "回连验证不完整，请查看 $log"
    done
done
for file in config slime-hosts slime-sandbox; do
    [[ -s $SSH_DIR/$file ]] || fail "缺少沙箱 SSH 文件 $file"
done
echo "$(( ${#_gpu_arr[@]} * ${#_sb_arr[@]} )) 条连接验证通过。"
if [[ $mode == --prepare || $mode == --verify ]]; then
    echo '沙箱已就绪，未启动 Ray 或训练。'
    exit 0
fi

# Unpacking may take a long time. Recheck that the HCU nodes are still free.
for ip in $GPU_HOSTS; do check_node "$ip"; done
mkdir -p "$BASE/runs"
RUN_ROOT=$(mktemp -d "$BASE/runs/q38-$(date +%Y%m%d-%H%M%S)-XXXXXXXX")
export RUN_ROOT LOG_ROOT="$RUN_ROOT" CONTAINER_NAME="slime-${RUN_ROOT##*/}"
touch "$RUN_ROOT/launcher.log"
cp -- "$CODING_RL_CONFIG" "$RUN_ROOT/site.env"
[[ -z ${CODING_RL_TRAIN_CONFIG:-} ]] || cp -- "$CODING_RL_TRAIN_CONFIG" "$RUN_ROOT/train.env"
{
    echo "# Effective training parameters for ${RUN_ROOT##*/}"
    for var in GPU_HOSTS SANDBOX_HOSTS IMAGE ACTOR_NUM_NODES ROLLOUT_NUM_GPUS \
               ROLLOUT_GPUS_PER_ENGINE TP_SIZE CP_SIZE GPUS_PER_NODE CPUS_PER_NODE \
               NUM_ROLLOUT SAVE_INTERVAL ROLLOUT_BATCH_SIZE SAMPLES_PER_PROMPT LR LOAD_CHECKPOINT \
               MAX_CONTEXT_LEN MAX_RESPONSE_LEN MAX_TOKENS_PER_GPU LOG_PROBS_CHUNK_SIZE \
               SERVER_CONCURRENCY MAX_RUNNING_REQUESTS GROUP_PREFETCH_FACTOR FLUSH_CACHE_INTERVAL \
               SGLANG_MEM_FRACTION ENABLE_HICACHE HICACHE_RATIO ROLLOUT_DATA_TRANSPORT \
               SUNABAKO_MEMORY_MB SUNABAKO_PIDS_MAX EXTRA_TRAIN_ARGS; do
        [[ -n ${!var+x} ]] && printf '%s=%s\n' "$var" "${!var}"
    done
} > "$RUN_ROOT/effective-config.env"
printf '%s\n' "${RUN_ROOT##*/}" > "$SB_ROOT/latest.tmp"
mv -T "$SB_ROOT/latest.tmp" "$SB_ROOT/latest"
echo "[3/3] 开始训练 $NUM_ROLLOUT 步。日志目录 $RUN_ROOT"
rc=0
bash "$here/launch.sh" "$trainer" "${trainer_args[@]}" 2>&1 | tee "$RUN_ROOT/launcher.log" || rc=$?
if [[ $rc == 0 ]]; then
    python3 "$here/job.py" check-updates "$RUN_ROOT/run.log" "$NUM_ROLLOUT" \
        --batch-size "$((ROLLOUT_BATCH_SIZE * SAMPLES_PER_PROMPT))" 2>&1 |
        tee -a "$RUN_ROOT/launcher.log" || rc=$?
fi
echo "$rc" > "$RUN_ROOT/exit.code"
exit "$rc"
