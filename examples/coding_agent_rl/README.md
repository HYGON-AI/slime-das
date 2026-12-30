# 在 HCU 集群上运行 Coding Agent RL

本示例演示如何在海光 HCU 集群上基于 Slime 对 **Qwen3.8-27B** 进行全异步 Coding Agent 强化学习（RL）训练：HCU 节点分为训练（Megatron）与推理（SGLang）两组，驱动 Codex 和 Claude Code 智能体在独立沙箱节点（Sunabako + PRoot）中真实修改代码、运行单元测试并获取奖励，默认支持 256K 长上下文。为控制首次下载与预检开销，本教程默认选用 [MiMo-V2.6-RL-oss](https://huggingface.co/datasets/XiaomiMiMo/MiMo-V2.6-RL-oss/tree/e8e81e4945270b6212204bad99de1e598f7fb077) 的 **128 题固定子集**（清单见 [mimo-128.txt](utils/mimo-128.txt)，每题各生成 1 条 Codex 和 Claude Code 记录共 256 行，对应 128 份 OCI 镜像约 72 GiB）；训练链路本身不写死题数，沙箱开启 XFS reflink 按需缓存后也可扩展至更大子集。

> **快速导航**
> - **首次从零部署**：[资源需求](#资源需求) → [0. 代码准备](#0-代码准备) → [1. 镜像与工具](#1-制作训练镜像和准备共享工具) → [2. 数据与任务镜像](#2-下载-mimo-数据集和任务镜像) → [3. 模型](#3-下载-qwen38-27b-模型) → [4. 配置与沙箱](#4-启动沙箱准备训练) → [5. 环境验证](#5-验证训练环境) → [6. 启动训练](#6-全异步训练)
> - **已有环境日常运行 / 调参**：[4.1 配置集群与实验参数](#41-配置集群与实验参数) → [6. 全异步训练](#6-全异步训练) → [7. 查看进度和清理](#7-查看进度和清理)

## 资源需求

**支持按需扩缩，常用配置为 6 至 10 台 HCU 节点加 1 至 2 台沙箱节点。** 第一个 HCU 节点兼任管理节点，在宿主机上执行 [run.sh](run.sh)，训练时在容器内运行 Ray Head，无需额外的管理节点。

| 配置 | HCU 节点 | 训练 | 推理（rollout） | 沙箱节点 | 总节点数 | 支持上下文 |
|---|---:|---:|---:|---:|---:|---|
| `site.env.example` 默认模板（256K 推荐） | 8 | 6 台，48 卡（`CP=4`） | 2 台，16 卡 | 2 | 10 | 256K（默认，无需修改 `train.env`） |
| 128K 低资源配置 | 6 | 3 台，24 卡（`CP=2`） | 3 台，24 卡 | 2 | 8 | 128K（需在 `train.env` 调低 `MAX_CONTEXT_LEN`） |

上表按每台 8 卡、默认并行参数（`TP=4`、`PP=3`）计算。沙箱节点至少 1 台，表中按 2 台计算。**脚本默认 `MAX_CONTEXT_LEN=262144`（256K），跑满 256K 上下文至少需要 8 台 HCU（6 台训练，`CP=4`）；使用 6 台 HCU（`CP=2`）时，请先在 `train.env` 中将 `MAX_CONTEXT_LEN` 设为 `131072`，否则训练期易触发 OOM。** 实际配置方法见[第 4.1 节](#41-配置集群与实验参数)。

| 检查对象 | 开始前需要具备的条件 |
|---|---|
| 全部节点 | Linux amd64、Bash、Python 3.10 或更高版本、Docker、`ip` 和 SSH。运行账号能直接执行 `docker info`。全部节点使用不同的 IPv4 地址 |
| HCU 节点 | 每台 8 卡、RDMA 网络，默认每台给 Ray 分配 64 个逻辑 CPU。宿主机能使用 `ss`、`/opt/hyhal/bin/hy-smi`，能访问 `/dev/kfd`、`/dev/mkfd`、`/dev/dri` 和 `/dev/infiniband` |
| 第一个 HCU 节点 | 需要 Git、`flock`、`ssh-keygen`，并能[免密登录所有其他节点](#配置并验证-ssh-免密)。本机操作直接执行，无需 SSH 登录自己 |
| 沙箱节点 | 用 root 登录，启用 cgroup v2 的 `memory` 和 `pids` 控制器，支持 `systemd-run` 和 `systemctl`，`kernel.yama.ptrace_scope` 至少为 1。**预检硬性要求每台至少 408 GiB 可用内存**（384 GiB 沙箱池 + 24 GiB 服务容器，无法仅靠 `train.env` 降低门槛）；默认单沙箱 8 GiB 可并发 48 个沙箱 |
| 沙箱本地盘 | 优先用支持 reflink 的 XFS 或 Btrfs，预检要求至少 256 GiB 可用，建议预留 1000 GiB（普通 ext4 也可按[第 4.2 节](#42-启动沙箱)无损挂载 XFS 镜像文件开启 reflink）。直接用 ext4 时，128 份镜像首次预检约需 297 GiB，解包和并发副本还需要额外空间 |
| 共享存储 | 各节点用相同的绝对路径访问完整仓库、配置、工具、数据和模型。模型约 52 GiB，任务镜像压缩层约 72 GiB。仓库和工作目录需可写，并为运行日志及检查点留出空间（每个 `torch_dist` 检查点约 51 GiB） |

**先确认网络能连通。** 管理节点通过 `SSH_PORT` 管理其他宿主机。所有 HCU 节点都要能访问每台沙箱的 `SANDBOX_PORT`，沙箱要能回连各 HCU 节点的动态 TCP 端口。HCU 节点间还需支持 Ray 和分布式训练通信。沙箱服务使用启动器生成的专用密钥，无需在每对 HCU 和沙箱之间手工配密钥。

首次部署按第 1 至 5 节操作。只有第 6 节会提交训练。已备好[训练镜像](#11-制作训练镜像)、[共享工具](#12-准备共享工具)、[数据和任务镜像](#2-下载-mimo-数据集和任务镜像)及[模型](#3-下载-qwen38-27b-模型)时，登录后从[第 4 节](#4-启动沙箱准备训练)开始。首次使用新集群也可以先完成[第 4.1 节](#41-配置集群与实验参数)的配置和免密检查，确认节点互通后再下载大文件。

## 0 代码准备

> **只需在下方两段 `export` 中填写一次实际值**（把 `<...>` 连同尖括号替换为真实 IP 或绝对路径，保留双引号）。后续第 1 至 7 节的所有命令都直接引用这些环境变量，无需再逐条替换占位符。另开终端执行第 7 节等命令时，重新粘贴第二段即可。

**1）在本地终端登录 `GPU_HOSTS` 排在首位的节点：**

```bash
export SSH_USER="root"
export SSH_PORT="22"
export HEAD_IP="<训练节点1的IP>"
ssh -p "$SSH_PORT" "$SSH_USER@$HEAD_IP"
```

**2）登录后，在第一个训练节点的宿主机 Bash 中一次性设置集群环境变量：**

除特别说明外，后续所有命令都在这台节点的宿主机 Bash 上执行。

```bash
export SSH_USER="root"
export SSH_PORT="22"
export OTHER_HOSTS="<其余HCU和沙箱节点IP，用空格分隔>"

export REPO_DIR="<共享仓库根目录>"
export BASE="<共享工作目录>"
export TOOLS="<共享工具目录>"
export DATA_ROOT="<共享数据目录>"
export HF_CHECKPOINT="<共享模型目录>"
export SANDBOX_DISK="<沙箱本地磁盘目录>"
export IMAGE="slime-coding-rl:dtk2610-torch2.13-sglang0.5.22"
export DOWNLOAD_VENV="/root/.venvs/coding-rl-download"
```

先将完整仓库 `git clone` 到共享盘上的 `$REPO_DIR`（保留主仓库的 `.git`，单独复制 `examples/coding_agent_rl/` 无法运行），再进入仓库根目录并初始化全部子模块：

```bash
cd "$REPO_DIR"
git submodule update --init --recursive
git submodule status
docker info >/dev/null
```

确认 `3rdparty/slime`、`3rdparty/Megatron-LM-das` 和 `3rdparty/Megatron-bridge-das` 的版本与主仓库一致。若行首有 `-`、`+` 或 `U`，先处理子模块未初始化、版本不符或合并冲突。启动训练时会自动应用仓库里的 HCU 修改。

## 1. 制作训练镜像和准备共享工具

### 1.1 制作训练镜像

首次构建请先[配置构建机](../../docs/docker_images/README.md#配置构建机)，填写 DTK 仓库和工具链地址。Linux amd64 构建机还需能访问 SourceFind 和 GitHub Releases。[构建脚本](../../scripts/build-docker-image.sh)会先构建基础 HCU 镜像，再构建 Coding RL 训练镜像。

```bash
bash scripts/build-docker-image.sh coding-rl
```

默认训练镜像为 `slime-coding-rl:dtk2610-torch2.13-sglang0.5.22`。第 4.1 节的模板已填好这个标签，无需复制构建输出中的镜像 ID。自定义构建参数见[构建说明](../../docs/docker_images/README.md#构建-coding-rl-专用镜像)。

构建命令只在当前节点生成镜像。所有 HCU 节点（含推理节点）和沙箱节点都要在本地备好同一份训练镜像。`run.sh` 不会自动拉取镜像，且预检会核对所有节点上该标签指向相同的镜像 ID。第 2 节下载的 128 份任务镜像另存到共享盘，用于运行每道题的代码和测试。

有内网镜像仓库时，建议推送到仓库后在各节点 `docker pull`；无镜像仓库时，可在已构建节点通过 SSH 直接分发到其余节点（单个镜像约 48 GiB；**使用下方 SSH 管道分发前，请先按[配置并验证 SSH 免密](#配置并验证-ssh-免密)配通免密登录**，避免管道卡在主机指纹确认或密码提示处），分发后可用 `docker image inspect` 核对各节点镜像 ID 一致：

```bash
for ip in $OTHER_HOSTS; do
    docker save "$IMAGE" | ssh -p "$SSH_PORT" "$SSH_USER@$ip" docker load
done
# 核对当前节点与远端镜像 ID 一致
docker image inspect --format '{{.Id}}' "$IMAGE"
```

### 1.2 准备共享工具

**首次部署要单独准备共享工具。** 镜像构建和数据下载都不会创建这个目录。启动器会校验已有文件，不会自动下载缺失的工具。

在有第 1.1 节镜像的 Linux amd64 节点上执行一次。需要 Python 3.10 或更高版本、Docker、`curl`，以及访问 npm、GitHub（含 Releases 和 Codeload）、`static.crates.io` 和 `archive.ubuntu.com` 的网络权限。**前面设置的 `$TOOLS` 必须是可写的共享目录，后面 `site.env` 的 `TOOLS` 必须填写同一个路径。**

```bash
python3 -B examples/coding_agent_rl/utils/prepare_toolchain.py "$TOOLS" --image "$IMAGE"
```

看到 `Tools verified` 表示准备完成。所有节点共用这份约 280 MiB 的工具，只需准备一次。重复执行会校验并复用已有文件。

从旧版动态链接工具升级时，先用原配置按[第 7 节](#7-查看进度和清理)停止旧沙箱，再删除原目录中需要重编的 4 个文件并原地重跑即可（自动复用已有的 `agent-a.tgz`、`claude.tgz`、`umoci-0.6.0`，无需修改 `site.env`）：

```bash
rm -f "${TOOLS:?请先设置 TOOLS}"/{SHA256SUMS,sunabako-native,proot,sunabako.json}
python3 -B examples/coding_agent_rl/utils/prepare_toolchain.py "$TOOLS" --image "$IMAGE"
```

[准备脚本](utils/prepare_toolchain.py)会核对下载文件的 SHA-256，在训练镜像的临时容器内离线编译并试运行两个程序，最后生成 `SHA256SUMS`。这个过程不使用 HCU，也不启动沙箱服务。请使用第 1.1 节的配套镜像，编译器版本变化可能导致产物校验失败。

| 产物 | 来源和用途 |
|---|---|
| `agent-a.tgz`、`claude.tgz` | 从 npm 下载 Codex 0.162.1 和 Claude Code 2.1.296 的 Linux x64 原生包，供任务离线安装 |
| `umoci-0.6.0` | 从 [umoci v0.6.0](https://github.com/opencontainers/umoci/releases/tag/v0.6.0) 下载，供沙箱节点解包 OCI 镜像 |
| `proot`、`sunabako-native` | 编译带 [PID 命名空间补丁](https://github.com/zhuzilin/sunabako/blob/v0.1.2/scripts/build-proot.sh)的 PRoot 和 [Sunabako 0.1.2](https://github.com/zhuzilin/sunabako/tree/v0.1.2)，两个程序都使用静态链接 |
| `sunabako.json` | 由[仓库中的 seccomp 配置](utils/sunabako.json)生成 |
| `src/` | 保存两套源码、补丁和依赖，供离线编译使用 |

> **为何必须在训练镜像内静态编译 `sunabako-native`**：上游 PyPI `sunabako==0.1.2` wheel 基于 `glibc 2.28` 构建，在海光 CPU（`HygonGenuine`）上会触发 `memcpy` 段错误；而若改为动态链接，又会在 Debian 11 等旧版题目镜像内报 glibc 版本不兼容。在 Ubuntu 22.04（`glibc 2.35`，原生识别海光 CPU）训练镜像内沿用上游 `+crt-static` 静态编译可同时规避这两类问题。

**集群不能直接联网时**，可以在联网环境中进入同一版本的仓库，用 Python 3.10 或更高版本和 `curl` 下载工具包的全部输入文件。此时无需 Docker。

```bash
TMP_TOOL_DIR="/tmp/coding-rl-toolchain-dl"
python3 -B examples/coding_agent_rl/utils/prepare_toolchain.py "$TMP_TOOL_DIR" --download-only
```

看到 `Downloads verified` 后，把 `$TMP_TOOL_DIR` 内的全部内容（含 `src/`）复制到集群的 `$TOOLS` 目录，确保 `agent-a.tgz` 直接位于该目录下。回到有训练镜像的节点，执行本节第一条命令完成离线编译。训练镜像、第 2 节的数据和第 3 节的模型也要分别准备。

如果集群允许使用 SSH 反向转发，且本机已有 HTTP 代理，也可从本地终端按本机代理端口修改 `LOCAL_PROXY_PORT` 后登录（复用开头的 `SSH_USER`、`SSH_PORT`、`HEAD_IP`），再通过代理执行准备命令：

```bash
LOCAL_PROXY_PORT="7890"
ssh -p "$SSH_PORT" -o ExitOnForwardFailure=yes \
    -R "127.0.0.1:17890:127.0.0.1:$LOCAL_PROXY_PORT" "$SSH_USER@$HEAD_IP"
```

```bash
cd "$REPO_DIR"
http_proxy=http://127.0.0.1:17890 https_proxy=http://127.0.0.1:17890 \
    python3 -B examples/coding_agent_rl/utils/prepare_toolchain.py "$TOOLS" --image "$IMAGE"
```

## 2. 下载 MiMo 数据集和任务镜像

### 2.1 下载题目和镜像映射

第 2、3 节不使用 HCU，只需在任意能访问 Hugging Face 和 Docker Hub、可读写共享盘且具备 Python 3.12（含 `venv`）与 `skopeo` 的 Linux 机器或容器上执行（若 HCU 宿主机默认只有 Python 3.10，可直接在有 Python 3.12 的管理/下载机上运行，或先安装 Python 3.12 与 `skopeo`）。Ubuntu 上缺少 `skopeo` 时可用 `sudo apt-get install -y skopeo`。当前配置使用 [MiMo-V2.6-RL-oss 的固定版本](https://huggingface.co/datasets/XiaomiMiMo/MiMo-V2.6-RL-oss/tree/e8e81e4945270b6212204bad99de1e598f7fb077) 和[选定的 128 个任务及镜像摘要](utils/mimo-128.txt)。

```bash
python3.12 -m venv "$DOWNLOAD_VENV"
source "$DOWNLOAD_VENV/bin/activate"
python -m pip install 'huggingface-hub>=0.34' 'pyarrow>=18' 'sunabako==0.1.2'
skopeo --version
hf download XiaomiMiMo/MiMo-V2.6-RL-oss code.parquet image-mapping.jsonl \
    --repo-type dataset --revision e8e81e4945270b6212204bad99de1e598f7fb077 \
    --local-dir "$DATA_ROOT/data"
```

### 2.2 下载 128 份 OCI 任务镜像

继续使用上一步的虚拟环境和 `$DATA_ROOT` 目录。当前子集的镜像压缩层约 72 GiB。Docker Hub 限流时可先执行 `skopeo login docker.io`，也可将 `--workers` 改为 `1`。

```bash
python examples/coding_agent_rl/utils/prepare_dataset.py --root "$DATA_ROOT" --workers 4
```

[准备工具](utils/prepare_dataset.py) 会核对任务镜像摘要、自动补齐缺失 `/usr/sbin` 的镜像 `PATH`（如部分 Go 镜像），并生成沙箱内的路径。下载中断后可重跑同一命令，复用已完成的镜像。成功时最后一行以 `Prepared 128 tasks, 256 rows, 128 OCI images` 开头。若提示 `Refusing to overwrite`，请换一个空的共享数据目录，从第 2.1 节重新下载数据。

| 产物 | 用途 |
|---|---|
| `data/code.parquet`、`data/image-mapping.jsonl` | 原始题目、测试信息和官方镜像名称映射 |
| `train-mixed.jsonl` | 每题各有一条 Codex 和 Claude Code 记录，共 256 行 |
| `images.json` | 将固定的镜像摘要映射到沙箱内的 `/task/rootfs/` 下对应任务的目录 |
| `oci/` | 128 份压缩环境，由沙箱节点在第 4 节解包 |

## 3. 下载 Qwen3.8-27B 模型

使用第 2.1 节安装的 `hf`。如果重新登录，先执行 `source "$DOWNLOAD_VENV/bin/activate"`。将 [Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B/tree/37561816e66b5b9153b1b64c10968c18c1e6f4a0) 的分词器、聊天模板、权重索引和分片直接下载到 `$HF_CHECKPOINT`。已有模型时跳过此节。

```bash
hf download Qwen/Qwen3.8-27B --revision 37561816e66b5b9153b1b64c10968c18c1e6f4a0 \
    --local-dir "$HF_CHECKPOINT"
```

在共享仓库根目录检查权重、分词器和数据。本文固定版本应输出 `18 model shards, 256 training rows`。

```bash
python3 -B examples/coding_agent_rl/utils/job.py check-data \
    "$HF_CHECKPOINT" "$DATA_ROOT/train-mixed.jsonl"
```

## 4. 启动沙箱准备训练

### 4.1 配置集群与实验参数

#### 填写必需的 site.env

在第一个 HCU 节点复制[集群配置模板](utils/site.env.example)。已有配置会保留。

```bash
config=examples/coding_agent_rl/utils/site.env
if [[ ! -e "$config" ]]; then install -m 600 "${config}.example" "$config"; fi
vi "$config"
```

每行写成 `KEY=值`，不加引号、`export` 或行尾注释，不使用 `~` 或 `$变量`（请填入开头环境变量对应的实际值）。共享路径要能从各节点用同一个绝对路径访问。配置文件按纯数据读取，**不要执行 `source site.env`**。

| 配置项 | 填写内容 |
|---|---|
| `GPU_HOSTS` | 所有 HCU 节点的 IPv4 地址，包含训练和推理节点，用空格分隔。将 `$HEAD_IP` 放在第一位。按实际节点数增删占位符（默认模板 8 个，可按需改 6 或 10 个） |
| `SANDBOX_HOSTS` | 所有沙箱节点的 IPv4 地址，至少 1 个。按实际数量增删占位符，不能与 `GPU_HOSTS` 重复 |
| `SOCKET_IFNAME`、`NCCL_IB_HCA` | 用 `ip -br addr` 和 `ls /sys/class/infiniband` 确认所有 HCU 节点使用相同的通信网卡名和 RDMA 设备名。多个 RDMA 设备用逗号分隔，不加空格 |
| `BASE` | 可写的共享工作目录实际路径（与开头 `$BASE` 一致），用于保存沙箱会话、训练日志和检查点 |
| `TOOLS` | 第 1.2 节生成 `SHA256SUMS` 的共享工具目录实际路径（与开头 `$TOOLS` 一致） |
| `DATA_ROOT`、`HF_CHECKPOINT` | 分别填写包含 `train-mixed.jsonl` 的 `$DATA_ROOT` 和包含 `config.json` 的 `$HF_CHECKPOINT` 实际路径 |
| `SANDBOX_DISK` | 沙箱本地磁盘目录实际路径（与开头 `$SANDBOX_DISK` 一致），目录必须已存在；各沙箱节点路径相同，底层磁盘独立 |
| `IMAGE` | 第 1.1 节的训练镜像标签（与开头 `$IMAGE` 一致），预检会比对各节点上同名标签对应的镜像 |
| `SSH_USER`、`SSH_PORT` | 连接所有远端宿主机的统一账号和端口（与开头 `$SSH_USER`、`$SSH_PORT` 一致），默认 `root` 和 `22`。沙箱节点脚本要求以 root 身份运行 |
| `SANDBOX_PORT`、`RAY_*` | 沙箱服务端口默认 `22459`，与宿主机 SSH 端口分开。各 HCU 节点的 Ray 端口应空闲 |

#### 配置并验证 SSH 免密

**只需从第一个 HCU 节点免密登录其余宿主机。** 例如按默认模板（8 台 HCU 加 2 台沙箱），共需免密登录 9 台。即使本地电脑已经能登录全部节点，也要在第一个 HCU 节点上用将来执行 `run.sh` 的账号做以下检查。

下面的命令使用[启动器的 SSH 设置](utils/site.sh)，逐台检查登录账号、共享配置和 Docker 权限。它不启动容器，HCU 正在使用时也能执行。整段复制到 Bash，检查会在第一个失败的节点停止。确认沙箱节点的账号是 `root`，全部显示 `OK` 后就可以跳过密钥配置。

```bash
bash <<'BASH'
set -eu
source examples/coding_agent_rl/utils/site.sh
load_coding_site
for ip in $GPU_HOSTS $SANDBOX_HOSTS; do
    echo "检查 $ip"
    run_on_node "$ip" id -un
    run_on_node "$ip" test -r "$CODING_RL_CONFIG" || { echo "无法读取 $CODING_RL_CONFIG"; exit 1; }
    run_on_node "$ip" docker info >/dev/null
    echo "$ip OK"
done
BASH
```

第一次连接远端节点时，启动器的 [SSH 非交互模式与严格主机校验](https://man.openbsd.org/ssh_config)可能会报错。按下表处理后，重跑上面的检查，直到列表中每台都显示 `OK`。

| 现象 | 处理方法 |
|---|---|
| `Host key verification failed` | 首次连接时按下方命令核对并登记主机指纹。若提示已保存的指纹发生变化，先向管理员核实 |
| `Permission denied (publickey)` 或仍需密码 | 确认远端账号、端口和公钥。新密钥的配置方法见下方 |
| `Connection timed out` 或 `Connection refused` | 检查从第一个 HCU 节点到目标节点的路由、`SSH_PORT` 和 SSH 服务 |
| 配置文件无法读取 | 确认共享盘挂载路径、目录访问权限和文件属主。启用 `train.env` 后也要保证各节点可读 |
| Docker 权限错误 | 确认相同账号在该宿主机上能直接执行 `docker info`，启动器不会代为执行 `sudo` |

**仅对需要配置的节点操作。** 以下命令复用开头的 `$SSH_USER` 和 `$SSH_PORT`（如有修改请与 `site.env` 保持一致）。先将 `TARGET_IP` 设为上面检查失败的节点 IP，手动连接并核对管理员提供的主机指纹，一致后再确认：

```bash
TARGET_IP="192.0.2.12"    # 改为需要配置免密的目标节点 IP
ssh -p "$SSH_PORT" "$SSH_USER@$TARGET_IP" id -un
```

若没有可用密钥，在第一个 HCU 节点上生成一次。已有密钥时跳过。

```bash
if [[ ! -e "$HOME/.ssh/id_ed25519" && ! -e "$HOME/.ssh/id_ed25519.pub" ]]; then
    ssh-keygen -t ed25519 -f "$HOME/.ssh/id_ed25519"
fi
```

在允许密码登录的集群，可用 [ssh-copy-id](https://manpages.ubuntu.com/manpages/jammy/man1/ssh-copy-id.1.html) 安装公钥，按提示输入目标账号的密码。禁用密码登录的集群请通过集群的公钥管理方式配置。只分发公钥。

```bash
ssh-copy-id -i "$HOME/.ssh/id_ed25519.pub" -p "$SSH_PORT" "$SSH_USER@$TARGET_IP"
```

- 私钥有口令时，在执行 `run.sh` 的终端用 `ssh-add "$HOME/.ssh/id_ed25519"` 解锁。若没有运行中的代理，先执行 `eval "$(ssh-agent -s)"`。
- 使用其他密钥文件时，调整上面的公钥、私钥路径，并用 `export SSH_KEY="$HOME/.ssh/your_key"` 指定启动器使用的私钥绝对路径。
- 为其余未配置的节点重复手动登录和公钥安装，再运行本节开头的检查。不要复制私钥到其他节点。

#### 按需填写 train.env

按默认模板（8 台 HCU）或更多节点跑默认 256K 10 步试跑时，无需创建 `train.env`。需要修改节点切分、并行度、上下文长度、批量、学习率或步数时，复制[实验配置模板](utils/train.env.example)。此文件与 `site.env` 均由 Git 忽略。

```bash
train_cfg=examples/coding_agent_rl/utils/train.env
if [[ ! -e "$train_cfg" ]]; then install -m 600 "${train_cfg}.example" "$train_cfg"; fi
vi "$train_cfg"
```

常用参数速查（优先级从高到低：**命令行环境变量 > `train.env` > 脚本默认值**）：

| 参数 | 默认值 / 自动推算 | 说明与调优建议 |
|---|---|---|
| `ACTOR_NUM_NODES` | `GPU_HOSTS >= 8` 时 `6`，否则 `3` | 训练节点数。默认 `TP=4`、`PP=3` 下至少需 4 台 HCU（3 训练 + 1 推理） |
| `ROLLOUT_NUM_GPUS` | `(HCU 总节点数 - ACTOR_NUM_NODES) × 8` | 推理总卡数，须能被 `ROLLOUT_GPUS_PER_ENGINE`（默认 `2`）整除 |
| `CP_SIZE` | `ACTOR_NUM_NODES >= 6` 时 `4`，否则 `2` | 上下文并行度。`ACTOR_NUM_NODES × GPUS_PER_NODE` 须能被 `TP_SIZE × 3 × CP_SIZE` 整除 |
| `MAX_CONTEXT_LEN` | `262144`（256K） | 最大上下文长度。6 台 HCU（`CP=2`）请调为 `131072`；8~10 台（`CP=4`）可直接跑 256K |
| `MAX_TOKENS_PER_GPU` | `16384` | 动态批打包单卡 token 上限（已开启 `--recompute-loss-function` 与分块 logprob） |
| `NUM_ROLLOUT` / `SAVE_INTERVAL` | `10` / `0`（不保存） | 总步数与检查点保存间隔；单份 `torch_dist` 检查点约 51 GiB |
| `SERVER_CONCURRENCY` | 推理 ≤ 16 卡时 `9`，否则 `6` | 单 SGLang 推理引擎并发上限 |
| `LR` | 留空（使用脚本默认） | 学习率覆盖，如 `1e-6` |
| `LOAD_CHECKPOINT` | 留空（从 `HF_CHECKPOINT` 加载） | 指定共享盘上已有检查点目录或 HF 权重目录的绝对路径 |
| `EXTRA_TRAIN_ARGS` | 留空 | 透传给 `train.py` 的额外参数，按空格分隔 |

> 沙箱资源配额请在共享实验配置中设置：`SUNABAKO_MEMORY_MB` 仅支持 `4096` 或 `8192`，`SUNABAKO_PIDS_MAX` 不要超过服务端上限 `1024`。

使用默认文件名时，直接进入第 4.2 节。管理多套配置时，可通过 `CODING_RL_CONFIG`、`CODING_RL_TRAIN_CONFIG` 指定文件，或把文件参数放在操作参数之前。以下示例只执行预检（按需替换文件路径；未使用实验配置时省略 `--train-config` 及其路径）：

```bash
bash examples/coding_agent_rl/run.sh \
    --config "$REPO_DIR/examples/coding_agent_rl/utils/site.env" \
    --train-config "$REPO_DIR/examples/coding_agent_rl/utils/train.env" --dry-run
```

### 4.2 启动沙箱

在第一个 HCU 节点上通过第 4.1 节的 `site.env` 一次性巡检**所有沙箱节点**的本地目录、cgroup v2 控制器、`ptrace_scope` 和 `systemd-run`。`SANDBOX_DISK` 目录必须已在各沙箱节点创建（直接复用现有本地盘时可先在各沙箱节点 `mkdir -p "$SANDBOX_DISK"`；若沙箱本地盘为 `ext4` 且准备无损开启 XFS reflink，可先执行下方可选的 XFS 挂载命令再巡检）：

```bash
bash <<'BASH'
set -eu
source examples/coding_agent_rl/utils/site.sh
load_coding_site
for ip in $SANDBOX_HOSTS; do
    echo "=== 沙箱节点 $ip ==="
    run_on_node "$ip" df -hT "$SANDBOX_DISK"
    run_on_node "$ip" cat /sys/fs/cgroup/cgroup.controllers /proc/sys/kernel/yama/ptrace_scope
    run_on_node "$ip" command -v systemd-run
done
BASH
```

确认每台沙箱节点的控制器列表包含 `memory` 和 `pids`，`ptrace_scope` 至少为 1，且最后一行能输出 `systemd-run` 路径。

**全部 HCU 空闲时**，首次建议在第一个 HCU 节点的仓库根目录先做预检，确认模型、数据、工具、镜像和节点符合要求。预检不启动任何服务。查看完整参数可用 `bash examples/coding_agent_rl/run.sh --help`。

```bash
bash examples/coding_agent_rl/run.sh --dry-run
```

看到 `预检通过` 后执行下面的命令，启动或复用沙箱并完成第 5 节的回连验证。验证通过后可停在这里，不会提交训练。

```bash
bash examples/coding_agent_rl/run.sh --prepare
```

**HCU 仍在使用时**，可以跳过上面两条命令，只运行下面这一条提前准备沙箱。等 HCU 空闲后再执行第 5 节。

```bash
bash examples/coding_agent_rl/run.sh --start-sandboxes
```

各沙箱节点会并行启动。启动器自动判断 `SANDBOX_DISK` 所在文件系统的能力，无需手动格式化磁盘。

- `native-oci-cache (reflink)` 表示支持写时复制。首次使用某道题时按需解包，缓存上限为 800 GiB，实际容量和预留空间会根据可用磁盘动态调整，沙箱启动仅需十余秒。
- `pre-unpack (no reflink)` 表示启动时并发解包全部任务镜像（128 题通常耗时 20~30 分钟）。看到 `Preparing sandbox image` 时请保持连接。磁盘压力大时可在启动命令前加 `SANDBOX_UNPACK_CONCURRENCY=4` 限制单节点并发。这个变量只通过命令行环境传入。

> **在 ext4 本地盘上无损开启 XFS reflink（推荐）**：如果沙箱节点本地盘是 `ext4`，先确认 `$SANDBOX_DISK` 的父目录已存在、对应分区有 **≥ 1000 GiB 实际剩余空间**（`truncate` 创建稀疏文件不会提前拦截空间不足），且沙箱节点已安装 `xfsprogs`（若报 `mkfs.xfs: command not found`，先在沙箱节点执行 `apt-get install -y xfsprogs`）。无需格式化整块硬盘，在第一个 HCU 节点上直接执行下面一段，即可在所有沙箱节点自动创建 `${SANDBOX_DISK}.img` 并挂载到 `site.env` 指定的 `SANDBOX_DISK` 以启用 `native-oci-cache`（节点重启后需重新执行 `mount -o loop` 或写入 `/etc/fstab`）：
>
> ```bash
> bash <<'BASH'
> set -eu
> source examples/coding_agent_rl/utils/site.sh
> load_coding_site
> for ip in $SANDBOX_HOSTS; do
>     echo "=== 在沙箱节点 $ip 上创建并挂载 XFS reflink ==="
>     run_on_node "$ip" bash -eu -c '
>         img="${1}.img"
>         truncate -s 1000G "$img"
>         mkfs.xfs -m reflink=1,crc=1 "$img"
>         mkdir -p "$1"
>         mount -o loop "$img" "$1"
>         df -hT "$1"
>     ' _ "$SANDBOX_DISK"
> done
> BASH
> ```

看到所有节点显示 `Sunabako ready` 或 `复用已有沙箱服务`，且最后提示沙箱服务已就绪，再执行第 5 节。若已通过 `--prepare` 验证，可跳过第 5 节。

启动日志在 `$BASE/sessions/q38-auto/start-*.log`。断线后先查看日志，不要重复提交仍在运行的任务。再次启动时会复用已就绪的服务。该目录还包含专用密钥，不要提交或分享。

## 5. 验证训练环境

等全部 HCU 节点（含推理节点）空闲，确认各节点本地已有第 1 节的训练镜像。在管理节点的共享仓库根目录执行下列命令。`--verify` 会在每个 HCU 节点上并行启动临时验证容器，连接已有的沙箱服务，不会启动 Ray 或提交训练。

```bash
bash examples/coding_agent_rl/run.sh --verify
```

| 检查项 | 通过标志 |
|---|---|
| 模型和数据 | 当前模型有 18 个权重分片，示例数据共 256 行，Codex 与 Claude Code 各 128 行，覆盖 128 份镜像映射 |
| 节点条件 | 全部 IP 各显示 `OK`，HCU、网卡、Ray 端口和训练镜像一致性检查通过 |
| 沙箱回连 | 每个 HCU 节点分别连接全部沙箱节点。在临时沙箱里检查 SSH、PRoot、cgroup 限额和反向 TCP 连接，合计 `HCU 节点数 × 沙箱节点数` 次（6 / 8 / 10 台 HCU 配 2 台沙箱分别为 12 / 16 / 20 次） |

**看到 `沙箱已就绪，未启动 Ray 或训练。` 即可停在这里。** 按默认模板（8 台 HCU 加 2 台沙箱）部署时，上一行应显示 `16 条连接验证通过`。沙箱服务会保留。验证只在临时沙箱中执行测试命令，不会调用模型生成答案或评分。

- 如果停在 `[1/3]`，根据终端报错定位节点。提示有 HCU 进程或无法查询设备时，在报错节点运行 `/opt/hyhal/bin/hy-smi --showpids`。若列出了进程，等节点空闲后重试。即使只占用少量显存，预检也会停止。若命令本身失败，先检查设备和驱动。此阶段还没有生成本次回连日志。
- 如果停在 `[2/3]`，查看 `$BASE/sessions/q38-auto/verify-*.log`。检查训练节点能否连接沙箱节点的 `SANDBOX_PORT`，以及沙箱节点能否回连训练节点的动态 TCP 端口。

## 6. 全异步训练

**下面每条命令都会提交一次训练，按需选一条。** 在第一个 HCU 节点的宿主机上执行。启动器会先启动或复用沙箱，再验证回连，最后在第一个 HCU 节点上启动 Ray Head，在其余 HCU 节点上启动 Worker。

> **重要**：单次训练通常持续数小时至数天，若在前台直接运行，SSH 断线（`SIGHUP`）会触发启动器清理容器并中止训练。**长时训练请务必使用 `nohup` 或 `tmux` 在后台运行**，并避免在同一终端重复触发命令。

首次试跑建议使用默认配置。按 `site.env.example` 默认 8 台 HCU 模板，未修改 `train.env` 且没有环境变量覆盖时，可直接以 256K 上下文训练 10 步，不保存检查点：

```bash
nohup bash examples/coding_agent_rl/run.sh > /tmp/coding-rl-driver.log 2>&1 &
```

默认每步为 8 道题各生成 8 条轨迹。看到 `Verified 10 updates (640 trajectories) from actor metrics` 表示步数和训练指标检查通过。修改参数后，期望轨迹总数为 `NUM_ROLLOUT × ROLLOUT_BATCH_SIZE × SAMPLES_PER_PROMPT`。

要跑 100 步并每 10 步保存一次，先确认共享盘配额（Qwen3.8-27B 单个 `torch_dist` 检查点约 **51 GiB**，保存 10 份约需 **510 GiB**），再后台提交：

```bash
nohup env NUM_ROLLOUT=100 SAVE_INTERVAL=10 bash examples/coding_agent_rl/run.sh \
    > /tmp/coding-rl-driver.log 2>&1 &
```

要使用单独的实验配置文件，建议先加 `--dry-run` 确认并行参数和实际训练命令，再后台提交（按需修改 `TRAIN_CFG`）：

```bash
TRAIN_CFG="$REPO_DIR/examples/coding_agent_rl/utils/train.env"
bash examples/coding_agent_rl/run.sh --train-config "$TRAIN_CFG" --dry-run
nohup bash examples/coding_agent_rl/run.sh --train-config "$TRAIN_CFG" \
    > /tmp/coding-rl-driver.log 2>&1 &
```

每次提交在 `$BASE/runs/` 下创建新目录。默认从 `HF_CHECKPOINT` 加载模型，启用保存时检查点写入本次目录的 `checkpoints/`（含 `iter_XXXXXXX` 权重目录）。需要加载已有检查点权重时，在 `train.env` 中将 `LOAD_CHECKPOINT` 设为共享盘上的检查点父目录（含 `latest_checkpointed_iteration.txt`）或 HF 权重目录的绝对路径。当前启动器从 rollout 0 开始，默认不保存优化器状态，复用沙箱或指定权重都不会自动续接上次训练步数。

## 7. 查看进度和清理

另开 SSH 窗口登录第一个 HCU 节点后，先重新粘贴开头[0. 代码准备](#0-代码准备)的环境变量段（若指定了自定义配置文件或 SSH 私钥，也请一并设置）。`--status` 只显示该 `BASE` 下由此入口最近提交的训练和 `launcher.log` 最后 25 行。仅准备过沙箱时请查看第 4、5 节的日志。

```bash
cd "$REPO_DIR"
bash examples/coding_agent_rl/run.sh --status
```

查看启动器外层输出（容器启动、预检、提交前阶段）：

```bash
tail -f /tmp/coding-rl-driver.log
```

训练进入 Ray 作业后，实时过滤查看 rollout 收集、训练步数、reward 和异常（`-n 2000` 可避免被高频 SGLang 推理日志淹没导致屏幕长时间无输出）：

```bash
RUN_DIR="$BASE/runs/$(cat "$BASE/sessions/q38-auto/latest")"
tail -n 2000 -F "$RUN_DIR/run.log" | grep -E --line-buffered \
    "fully-async rollout|actor train:|train/step|perf [0-9]+:|reward=|aborted:|successfully saved checkpoint|OutOfMemory|HIPCachingAllocator|Traceback"
```

| 训练目录内的文件 | 用途 |
|---|---|
| `site.env`、`train.env`、`effective-config.env` | 记录集群配置、使用的实验配置（如有）和实际生效的主要参数。包含内部地址及路径，分享日志时注意脱敏 |
| `launcher.log`、`run.log` | 启动和验收结果、训练过程和指标 |
| `traces/`、`sandboxes/` | 轨迹和评分产物 |
| `checkpoints/` | 启用 `SAVE_INTERVAL` 后保存的检查点目录 |
| `exit.code` | 为 0 表示训练和步数检查通过。文件尚未生成时，任务可能仍在运行或已中断 |

正常退出会清理训练容器，保留沙箱。若在前台启动，按 `Ctrl+C` 并等待清理即可；若在后台启动，或需从另一个终端强制停止，先用 `--status` 核对最近一次训练的目录，再执行以下命令：

```bash
bash examples/coding_agent_rl/run.sh --stop
```

不再使用沙箱，或准备更换节点、数据、训练镜像、工具、沙箱目录和服务端口时，先等训练退出，再用**原配置**执行清理。

```bash
bash examples/coding_agent_rl/run.sh --stop-sandboxes
```

脚本会先确认所有 HCU 节点上没有本示例的训练容器，再并行停止各沙箱服务，并发删除本地沙箱缓存和专用密钥。共享盘上的原始数据、训练日志和检查点会保留。

### 常见问题排查

| 现象 | 原因与处理方法 |
|---|---|
| 增减 `GPU_HOSTS` 后 `--verify` 或 rollout 连沙箱被拒 | 旧沙箱容器内的 `authorized_keys` IP 白名单仍为旧节点列表。先用原配置执行 `--stop-sandboxes`，更新 `site.env` 后再重新启动 |
| SGLang 启动日志出现 `post-warmup freeze_gc failed (Connection refused)` | SGLang 服务启动期的无害竞态提示，后续若出现 `The server is fired up and ready to roll!` 即可忽略，无需中断训练 |
| `hy-smi --showpids` 看到残留进程但 `kill -9` 杀不掉 | 检查目标进程是否因 `py-spy` 等调试工具停在 `ptrace_stop` 状态；先结束对应 tracer 进程，再清理残留 HCU 进程 |
| 提交时报 `已有准备或训练任务在运行` | 检查是否有另一进程正在执行 `run.sh`（锁文件位于 `$BASE/sessions/q38-auto/launch.lock`），确认无残留后再重试 |
| 沙箱节点重启后 `--start-sandboxes` 退回 `pre-unpack` 或找不到目录 | 若使用 ext4 上的 XFS loopback 镜像文件，重启后需在沙箱节点重新执行 `mount -o loop "${SANDBOX_DISK}.img" "$SANDBOX_DISK"` |

切换源码版本前，等所有任务退出，再在共享仓库根目录用当前版本的工具恢复 Slime 子模块。

```bash
python3 tools/prepare_slime.py restore
```
