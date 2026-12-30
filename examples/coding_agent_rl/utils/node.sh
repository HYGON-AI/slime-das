#!/usr/bin/env bash
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
# Runs on a single host, invoked by run.sh.
set -euo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
# shellcheck source=examples/coding_agent_rl/utils/site.sh
source "$here/site.sh"
load_coding_site

run_hcu() {
    ip -o -4 addr show dev "$SOCKET_IFNAME" | grep -Fq " $ip/" || {
        echo "$ip 不在 $SOCKET_IFNAME 上" >&2
        exit 1
    }
    case "$action" in
        status|stop-training)
            name=${1:?Missing training container}
            [[ $name =~ ^slime-q38-[0-9]{8}-[0-9]{6}-[a-zA-Z0-9]{8}$ ]]
            id=$(docker ps -aq --no-trunc --filter "name=^/$name$" --filter label=io.slime.coding=q38-auto)
            if [[ -z $id ]]; then
                echo "$ip 上没有本次作业的容器 $name"
            elif [[ $action == stop-training ]]; then
                docker rm -f "$id"
            else
                docker inspect -f '{{.State.Status}}' "$id"
                docker exec "$id" ray job list --address="http://localhost:$RAY_DASHBOARD_PORT" ||
                    echo "Ray 暂时无法查询，请检查启动日志。"
            fi
            ;;
        idle|check)
            running=$(docker ps --filter label=io.slime.coding=q38-auto --format '{{.Names}}')
            [[ -z $running ]] || { echo "$ip 上仍有训练容器 $running" >&2; exit 1; }
            if [[ $action == idle ]]; then exit 0; fi
            for path in /dev/kfd /dev/mkfd /dev/dri /dev/infiniband /opt/hyhal \
                "$HF_CHECKPOINT/config.json" "$SLIME_AGENT_CODEX_NATIVE_TARBALL" \
                "$SLIME_AGENT_CC_NATIVE_TARBALL" "$PROMPT_DATA" "$SUNABAKO_IMAGES"; do
                [[ -r $path ]] || { echo "$ip 无法读取 $path" >&2; exit 1; }
            done
            devices=(/dev/dri/renderD*)
            [[ ${#devices[@]} -eq $GPUS_PER_NODE ]] || { echo "$ip 设备数异常" >&2; exit 1; }
            /opt/hyhal/bin/hy-smi --showpids | grep -Fq 'No KFD PIDs currently running!' || {
                echo "$ip 有 HCU 进程或无法查询设备，请检查 hy-smi --showpids" >&2
                exit 1
            }
            for hca in ${NCCL_IB_HCA//,/ }; do
                grep -qw ACTIVE "/sys/class/infiniband/$hca/ports/1/state" || {
                    echo "$ip $hca 未就绪" >&2
                    exit 1
                }
            done
            ports=$(ss -H -ltn | awk '{print $4}')
            for port in "$RAY_PORT" "$RAY_DASHBOARD_PORT" "$RAY_DASHBOARD_AGENT_LISTEN_PORT" \
                        "$RAY_DASHBOARD_AGENT_GRPC_PORT"; do
                if grep -q ":$port$" <<<"$ports"; then
                    echo "$ip 的 $port 端口已被占用" >&2
                    exit 1
                fi
            done
            ;;
        verify)
            # Use a disposable container. Only the head publishes its sandbox-only SSH config.
            docker run --rm --pull never --network host \
                -v "$here:/ops:ro" -v "$SB_ROOT:$SB_ROOT:ro" -v "$DATA_ROOT:$DATA_ROOT:ro" \
                -v "$SSH_DIR:/verified-ssh" \
                -e RUN_ROOT -e DATA_ROOT -e GPU_IPS -e SANDBOX_IPS -e SANDBOX_PORT \
                -e SUNABAKO_MEMORY_MB -e HEAD_IP -e NODE_IP="$ip" -e HCU_ADAPTER_HOST=none \
                --entrypoint /bin/bash "$IMAGE" -ec '
                    umask 077
                    python3 /ops/sandbox_node.py verify "$NODE_IP"
                    if [[ "$NODE_IP" == "$HEAD_IP" ]]; then
                        install -m 600 /root/.ssh/{config,slime-hosts,slime-sandbox} /verified-ssh/
                    fi
                '
            ;;
        *) echo "Unknown HCU action $action" >&2; exit 2 ;;
    esac
}

stop_owned_node() {
    # The run-specific marker and label also protect unrelated Docker containers.
    if [[ ! -d $work ]]; then return 0; fi
    [[ ! -L $work && $(cat "$work/owner") == "$RUN_ROOT" ]] || return 1
    if docker container inspect "$name" &>/dev/null; then
        [[ $(docker inspect -f "{{index .Config.Labels \"$label\"}}" "$name") == "$id" ]] || return 1
        docker rm -f "$name" >/dev/null || return 1
    fi
    if systemctl is-active -q "$unit"; then
        [[ $(systemctl show "$unit" -p Description --value) == "$name" ]] || return 1
        systemctl stop "$unit" || return 1
    fi
    # Never remove an in-use state tree or a nested mount.
    docker info >/dev/null || return 1
    if docker container inspect "$name" &>/dev/null; then return 1; fi
    [[ $(realpath "$work") == "$disk/slime-sandbox-$id" ]] || return 1
    echo "[$ip] 正在并发清理沙箱目录 $work ..." >&2
    local workers sub
    workers=$(nproc 2>/dev/null || echo 8)
    (( workers > 16 )) && workers=16
    for sub in "$work/task/state" "$work/task/image-cache" "$work/task/rootfs" "$work/task/staging"; do
        if [[ -d $sub && ! -L $sub ]]; then
            find "$sub" -mindepth 1 -maxdepth 1 -xdev -print0 |
                xargs -0 -r -P "$workers" -n 1 rm -rf --one-file-system --
        fi
    done
    rm -rf --one-file-system -- "$work"
    echo "[$ip] 沙箱目录清理完成。" >&2
}

# Keep the sandbox launcher's cleanup trap and private file permissions local.
run_sandbox() (
    umask 077
    case "$action" in
        check|start|stop) ;;
        *) echo "Unknown sandbox action $action" >&2; exit 2 ;;
    esac
    port=$SANDBOX_PORT
    auth=$RUN_ROOT/sandbox-auth
    ip -o -4 addr show | awk -v ip="$ip" 'split($4,a,"/") && a[1]==ip {ok=1} END {exit !ok}'
    id=$(printf '%s' "$RUN_ROOT" | sha256sum | cut -c1-16)
    name=slime-sandbox-$id
    unit=$name.service
    : "${SANDBOX_DISK:?Set SANDBOX_DISK in the cluster configuration}"
    [[ -d $SANDBOX_DISK ]] || { echo "沙箱本地目录不存在: $SANDBOX_DISK" >&2; exit 1; }
    disk=$(realpath -- "$SANDBOX_DISK")
    [[ $disk != / ]]
    work=$disk/$name
    label=io.slime.sandbox

    if [[ $action == stop ]]; then stop_owned_node; exit; fi
    : "${DATA_ROOT:?}" "${TOOLS:?}" "${IMAGE:?}" "${GPU_IPS:?}"
    [[ $EUID == 0 && -f /sys/fs/cgroup/cgroup.controllers ]]
    if [[ -e $work ]]; then
        # A partially unpacked, stopped or foreign service must never be silently reused.
        if [[ ! -L $work && $(cat "$work/owner") == "$RUN_ROOT" &&
              $(docker inspect -f "{{index .Config.Labels \"$label\"}}" "$name") == "$id" &&
              $(docker inspect -f '{{.State.Running}}' "$name") == true &&
              $(docker inspect -f '{{.Image}}' "$name") == "$(docker image inspect -f '{{.Id}}' "$IMAGE")" ]] &&
           systemctl is-active -q "$unit" && [[ -s $auth/client && -s $RUN_ROOT/cluster.json ]] &&
           cmp -s "$work/server/client.pub" "$auth/client.pub" &&
           cmp -s "$work/task/ready" "$auth/$ip.pub" &&
           cmp -s "$work/server/sandbox_node.py" "$here/sandbox_node.py" &&
           sha256sum --status -c "$work/images.sha256"; then
            echo "$ip 复用已有沙箱服务 $name"
            exit 0
        fi
        echo "$ip 的 $name 未就绪或配置有变化。确认无任务后用 --stop-sandboxes 清理再重试。" >&2
        exit 1
    fi
    for controller in pids memory; do grep -qw "$controller" /sys/fs/cgroup/cgroup.controllers; done
    [[ $(cat /proc/sys/kernel/yama/ptrace_scope) -ge 1 ]]
    command -v systemd-run >/dev/null
    docker info >/dev/null
    if docker container inspect "$name" &>/dev/null || systemctl is-active -q "$unit"; then
        echo "$name already exists on $ip" >&2
        exit 1
    fi
    python3 "$here/sandbox_node.py" check "$ip"
    if [[ $action == check ]]; then exit; fi
    [[ -s $auth/client.pub && -s $RUN_ROOT/cluster.json ]]
    mkdir -m700 "$work"
    printf '%s\n' "$RUN_ROOT" > "$work/owner"
    trap 'stop_owned_node' EXIT
    sha256sum "$DATA_ROOT/images.json" > "$work/images.sha256"
    # The remapped PRoot UID needs to traverse both directories.
    mkdir -m711 "$work/server" "$work/task"
    install -m600 "$auth/client.pub" "$work/server/client.pub"
    install -m600 "$here/sandbox_node.py" "$work/server/sandbox_node.py"
    install -m755 "$TOOLS"/{proot,sunabako-native,umoci-0.6.0} "$work/server/"
    ln -sf umoci-0.6.0 "$work/server/umoci"
    install -m600 "$TOOLS/sunabako.json" "$work/server/seccomp.json"

    # Place the persistent unit process in its own leaf. Only its empty sibling
    # subtree is writable by the sandbox container. No host cgroup root bind.
    systemd-run --quiet --collect --unit="$unit" --description="$name" -p Type=exec \
        -p Delegate=yes -p MemoryMax=384G -p TasksMax=92160 /usr/bin/sleep infinity
    cg=/sys/fs/cgroup$(systemctl show "$unit" -p ControlGroup --value)
    pid=$(systemctl show "$unit" -p MainPID --value)
    [[ $cg == "/sys/fs/cgroup/system.slice/$unit" && $pid -gt 1 ]]
    mkdir "$cg/manager" "$cg/jobs"
    echo "$pid" > "$cg/manager/cgroup.procs"
    echo '+memory +pids' > "$cg/cgroup.subtree_control"

    docker run -d --name "$name" --label "$label=$id" --pull never --init \
        --memory 24g --memory-swap 24g --pids-limit 8192 --shm-size 1g --ulimit core=0 \
        --security-opt "seccomp=$work/server/seccomp.json" --cap-add SYS_PTRACE \
        --publish "$ip:$port:22" --cgroupns host -v "$cg/jobs:/sandbox-pool:rw" \
        -v "$work/server:/server:ro" -v "$work/task:/task" -v "$DATA_ROOT:/data:ro" \
        -e GPU_IPS="$GPU_IPS" -e SUNABAKO_MEMORY_MB="$SUNABAKO_MEMORY_MB" \
        -e SANDBOX_UNPACK_CONCURRENCY="${SANDBOX_UNPACK_CONCURRENCY:-}" -e HCU_ADAPTER_HOST=none \
        --entrypoint /opt/slime-venv/bin/python3 "$IMAGE" -IBu /server/sandbox_node.py serve
    # Each server unpacks the chosen images once. An idle timer catches a
    # stalled unpack without charging time spent on already completed images.
    last=0
    idle=0
    while ((idle < 600)); do
        if [[ $(docker inspect -f '{{.State.Running}}' "$name") != true ]]; then
            docker logs --tail 40 "$name" >&2
            exit 1
        fi
        if [[ -s $work/task/ready ]]; then
            cp "$work/task/ready" "$auth/$ip.pub"
            trap - EXIT
            echo "Sunabako ready on $ip:$port"
            exit
        fi
        count=$(find "$work/task/rootfs" -mindepth 1 -maxdepth 1 -type d 2>/dev/null | wc -l) || count=0
        if ((count > last)); then
            echo "[$ip] Preparing sandbox image $count"
            last=$count
            idle=0
        fi
        idle=$((idle + 1))
        sleep 2
    done
    echo "Timeout waiting for $name on $ip" >&2
    docker logs --tail 20 "$name" >&2
    exit 1
)

action=$1
ip=$2
export RUN_ROOT="$SB_ROOT"
if [[ $action == check || $action == start ]]; then
    local_image=$(docker image inspect --format '{{.Id}}' -- "$IMAGE") || {
        echo "$ip 无法读取本地镜像 $IMAGE，请检查镜像标签和 Docker 服务。" >&2
        exit 1
    }
    if [[ $action == check ]]; then
        # Only the resolved image goes to the coordinator on stdout.
        echo "$local_image"
        exec >&2
    fi
fi
if [[ " $SANDBOX_HOSTS " == *" $ip "* ]]; then
    run_sandbox
elif [[ " $GPU_HOSTS " == *" $ip "* ]]; then
    run_hcu "${3:-}"
else
    echo "$ip 不在当前集群配置中。" >&2
    exit 2
fi
