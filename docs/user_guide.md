# slime-das HCU 用户指南

本文档说明如何配置和运行 slime-das 提供的 HCU 示例。

## 1. 环境准备

### 1.1 拉取 HCU 基础 Docker 镜像

请从[光源社区](https://developer.sourcefind.cn/servicelist/detail?post_id=1abf923f-5a33-11f1-9e57-0242ac150003)获取 HCU 基础 Docker 镜像的实际名称和标签，并拉取镜像：

```bash
docker pull REPOSITORY:TAG
```

将 `REPOSITORY:TAG` 替换为光源社区页面提供的镜像地址。

### 1.2 创建容器

以下命令仅供参考。请根据实际环境调整容器名称、工作目录、挂载目录和镜像名称：

```bash
docker run -it \
  --name slime-das \
  --shm-size=64G \
  --device=/dev/kfd \
  --device=/dev/mkfd \
  --device=/dev/dri \
  --cap-add=SYS_PTRACE \
  --security-opt seccomp=unconfined \
  --ulimit memlock=-1:-1 \
  --ipc=host \
  --network=host \
  --workdir=/workspace \
  --privileged \
  -v /opt/hyhal:/opt/hyhal:ro \
  -v <host-workspace>:/workspace \
  REPOSITORY:TAG \
  /bin/bash
```

### 1.3 获取代码

在容器中执行：

```bash
cd /workspace
git clone --branch v0.4.0 --recurse-submodules https://github.com/HYGON-AI/slime-das.git
cd slime-das
```

如果网络环境无法直接克隆仓库，可从已初始化子模块的机器同步完整工作目录。

### 1.4 安装项目依赖

使用示例前，请确认基础镜像已提供 HCU 驱动和运行时、HCU 版本 PyTorch、SGLang 和原生算子。Megatron 源码由递归子模块提供。

在仓库根目录安装项目 Python 依赖：

```bash
python -m pip install -r requirements.txt
```

这些示例运行的是 slime-das 的 HCU 适配版。按下文的单节点或多节点步骤启动 Ray，再提交训练。

`requirements.txt` 包含项目直接 Python 依赖，其中包括 `torch_memory_saver`。

使用固定子模块时，在各节点的仓库根目录运行：

```bash
export SLIME_ROOT="$(pwd)"
unset HCU_MEGATRON_ROOT HCU_MEGATRON_BRIDGE_ROOT MEGATRON_LM_ROOT MEGATRON_BRIDGE_ROOT SGLANG_ROOT
```

## 2. 支持模型和示例

[Coding Agent RL](../examples/coding_agent_rl/README.md) 使用 Codex 和 Claude Code 在 MiMo 编程任务上训练 Qwen3.8-27B，涵盖 Sunabako 沙箱启动、回连验证和全异步训练。

| 模型                                 | 实测范围           | 示例脚本                                                                       |
| ---------------------------------- | -------------- | -------------------------------------------------------------------------- |
| Qwen3-4B                           | 标准训练           | `examples/models/run_qwen3_4b.sh`                                                 |
| Qwen3-4B                           | 全异步 rollout 训练 | `examples/models/run_qwen3_4b_fully_async.sh`                                     |
| Qwen3.5-4B                         | 标准训练           | `examples/models/run_qwen3.5_4b.sh`                                               |
| Qwen3.8-27B                        | 标准训练           | `examples/models/run_qwen3.8_27b.sh`                                              |
| GLM-4.6（4 层）                       | 功能验证示例         | `examples/models/run_glm4.6_4layer.sh`                                            |
| GLM-5（4 层）                         | 功能验证示例         | `examples/models/run_glm5_4layer.sh`                                              |
| GLM-5.2（4 层、64 专家）                 | 功能验证示例         | `examples/models/run_glm52_4layer.sh`                                             |
| GLM-5.3 Flash                      | 功能验证示例         | `examples/models/run_glm53_flash_8gpu.sh`、`examples/models/run_glm53_flash_multinode.sh` |
| DeepSeek-R1（4 层）                   | 功能验证示例         | `examples/models/run_deepseek_r1_4layer.sh`                                       |
| DeepSeek-R1-Distill-Llama-70B（4 层） | 功能验证示例         | `examples/models/run_deepseek_r1_distill_llama_70b_4layer.sh`                     |

四层示例用于验证软件流程，不能作为完整模型的性能基准。

## 3. 配置模型、数据和输出路径

脚本通过环境变量接收本地路径，避免将固定路径写入仓库：

```bash
export MODEL_PATH=<path-to-huggingface-model>
export DATA_ROOT=<path-to-data-root>
export SAVE_ROOT=<path-to-checkpoint-output>
```

```text
<data-root>/dapo-math-17k/dapo-math-17k.jsonl
<data-root>/aime-2024/aime-2024.jsonl
```

## 4. 准备训练数据

Qwen3-4B 示例使用 DAPO-Math-17k 作为训练集、AIME 2024 作为评估集。脚本读取
JSONL 文件，且每条记录需要包含 `prompt` 和 `label` 字段。

- DAPO-Math-17k 官方来源：[BytedTsinghua-SIA/DAPO-Math-17k](https://huggingface.co/datasets/BytedTsinghua-SIA/DAPO-Math-17k)。官方发布文件为 Parquet 格式。
- 与本仓库示例目录结构兼容的 JSONL 下载源：[zhuzilin/dapo-math-17k](https://huggingface.co/datasets/zhuzilin/dapo-math-17k)。
- AIME 2024 JSONL 下载源：[zhuzilin/aime-2024](https://huggingface.co/datasets/zhuzilin/aime-2024)。

安装 Hugging Face 命令行工具后，可按以下方式下载。请在下载前自行审阅数据集卡片、许可证和适用条款；数据文件不应提交到本仓库。

```bash
python3 -m pip install -U huggingface_hub

# 示例：下载 GLM-Z1-9B 模型权重。其他模型请替换为对应的 Hugging Face 模型 ID。
hf download zai-org/GLM-Z1-9B-0414 \
  --local-dir /root/GLM-Z1-9B-0414

export DATA_ROOT=<path-to-data-root>
hf download --repo-type dataset zhuzilin/dapo-math-17k \
  --local-dir "${DATA_ROOT}/dapo-math-17k"
hf download --repo-type dataset zhuzilin/aime-2024 \
  --local-dir "${DATA_ROOT}/aime-2024"
```

可按需配置资源参数：

```bash
export NUM_GPUS=<gpus-per-node>
export ACTOR_NUM_NODES=<actor-node-count>
export ACTOR_NUM_GPUS_PER_NODE=<actor-gpus-per-node>
export ROLLOUT_NUM_GPUS=<rollout-gpu-count>
export ROLLOUT_NUM_GPUS_PER_ENGINE=<gpus-per-rollout-engine>
```

## 4. 单节点运行

在单节点的仓库根目录启动 Ray：

```bash
source examples/utils/common_env.sh

NUM_GPUS=<gpus-per-node> bash examples/utils/start_ray.sh <node-ip>
```

启动 Qwen3-4B 标准训练：

```bash
MODEL_PATH=<path-to-qwen3-4b> \
DATA_ROOT=<path-to-data-root> \
SAVE_ROOT=<path-to-checkpoint-output> \
NODE_IP=<node-ip> \
SUBMIT_MODE=direct \
bash examples/models/run_qwen3_4b.sh
```

全异步 rollout 训练使用：

```bash
bash examples/models/run_qwen3_4b_fully_async.sh
```

## 5. 多节点运行

以下示例使用一个 head 节点和一个 worker 节点。每个节点均需安装相同的 HCU 软件环境，并能访问相同的模型、数据和外部源码路径。

检查点由实际运行训练 actor 的节点写入。跨节点分片保存或恢复训练时，请将 `SAVE_ROOT` 指向各训练节点可写的同一共享目录。

使用 TileLang 时，在各节点启动 Ray 前将 `TMPDIR` 设置为可写且允许加载共享库的目录。容器内的 `/dev/shm` 若以 `noexec` 挂载，TileLang 无法加载在那里生成的 `.so`。

在所有容器内使用同一版本的 DAS 源码及其递归子模块，并挂载到相同的绝对路径。使用共享目录时，先启动 head，再启动 worker。使用只读镜像时，请在构建阶段准备好源码和 Git 元数据，并让所有节点使用相同的镜像 digest。只读工作目录需要将 `XDG_CACHE_HOME`、`RAY_TMPDIR`、训练日志和检查点输出配置到可写路径。

### 5.1 在 head 节点启动 Ray

在 head 节点执行：

```bash
cd <path-to-slime-das>

export SLIME_ROOT="$(pwd)"
unset HCU_MEGATRON_ROOT HCU_MEGATRON_BRIDGE_ROOT MEGATRON_LM_ROOT MEGATRON_BRIDGE_ROOT SGLANG_ROOT
source examples/utils/common_env.sh

NUM_GPUS=<gpus-per-node> bash examples/utils/start_ray.sh <head-node-ip>
```

### 5.2 在 worker 节点加入 Ray 集群

在每个 worker 节点执行：

```bash
cd <path-to-slime-das>

export SLIME_ROOT="$(pwd)"
unset HCU_MEGATRON_ROOT HCU_MEGATRON_BRIDGE_ROOT MEGATRON_LM_ROOT MEGATRON_BRIDGE_ROOT SGLANG_ROOT
source examples/utils/common_env.sh

NUM_GPUS=<gpus-per-node> \
bash examples/utils/start_ray_worker.sh <head-node-ip> <worker-node-ip>
```

### 5.3 在 head 节点确认集群资源

```bash
ray status --address=<head-node-ip>:63792
source examples/utils/common_env.sh
python3 examples/utils/check_ray_nodes.py --address <head-node-ip>:63792 --expect-nodes 2
```

先确认所有节点的 HCU 资源已注册。检查脚本会在每个在线节点执行一次 Python 探针，并比较覆盖文件指纹、Git 提交、PyTorch/HIP 版本以及 Slime、Megatron、Bridge、SGLang 的实际导入路径。节点环境一致后再提交训练任务。

### 5.4 在 head 节点提交训练

使用 `direct` 模式将训练进程直接连接到 Ray 集群：

```bash
cd <path-to-slime-das>
source examples/utils/common_env.sh

MODEL_PATH=<path-to-qwen3-4b> \
DATA_ROOT=<path-to-data-root> \
SAVE_ROOT=<path-to-checkpoint-output> \
RAY_HEAD_ADDRESS=<head-node-ip>:63792 \
ACTOR_NUM_NODES=<actor-node-count> \
ACTOR_NUM_GPUS_PER_NODE=<actor-gpus-per-node> \
ROLLOUT_NUM_GPUS=<rollout-gpu-count> \
ROLLOUT_NUM_GPUS_PER_ENGINE=<gpus-per-rollout-engine> \
SUBMIT_MODE=direct \
bash examples/models/run_qwen3_4b.sh --node-ip <head-node-ip>
```

## 6. Qwen3.5-4B 训练

先按单节点或多节点流程启动 Ray，再从仓库根目录执行以下命令。首次运行从 `MODEL_PATH` 直接加载 Hugging Face 权重。将 `SAVE_ROOT` 指向检查点输出目录。传入 `--resume` 时，脚本从 `SAVE_ROOT` 恢复训练，仍需提供 `MODEL_PATH`。

```bash
export NODE_IP=127.0.0.1

MODEL_PATH=/data/models/Qwen3.5-4B \
DATA_ROOT=/data/datasets \
SAVE_ROOT=/data/output/qwen3.5-4b \
SUBMIT_MODE=direct \
bash examples/models/run_qwen3.5_4b.sh --node-ip "$NODE_IP"
```

### Qwen3.8-27B 单机短测

在仓库根目录执行。此配置使用完整的 64 层模型，4 张卡运行 Megatron 训练（PP=4），另外 2 张卡运行 SGLang（TP=2）。将 `MODEL_PATH` 指向从 Hugging Face 下载的完整模型目录，训练和推理默认都从该目录加载权重。`PROMPT_DATA` 指向含 `prompt` 和 `label` 的 JSONL 文件。

Qwen3.8-27B 的 HF 配置声明 `model_type=qwen3_5`，示例复用固定 Slime 子模块中的 [27B Megatron 模型参数](../3rdparty/slime/scripts/models/qwen3.5-27B.sh)。

```bash
export NODE_IP=127.0.0.1
export SGLANG_USE_CAUSAL_CONV1D=0
unset NCCL_TOPO_FILE
NUM_GPUS=6 bash examples/utils/start_ray.sh "$NODE_IP"

MODEL_PATH=/data/models/Qwen3.8-27B \
PROMPT_DATA=/data/datasets/qwen38-smoke.jsonl \
SAVE_ROOT=/data/output/qwen38-smoke \
bash examples/models/run_qwen3.8_27b.sh
```

已有 Megatron 检查点时，可显式设置 `TORCH_DIST_PATH` 作为训练端的初始权重目录。该目录需要包含 `latest_checkpointed_iteration.txt`，推理端仍使用 `MODEL_PATH`。训练产物保存到 `SAVE_ROOT`，格式为 `torch_dist`。

HF 直读实测完成了三步训练和检查点保存。

## 7. GLM 和 DeepSeek 功能验证示例

GLM 和 DeepSeek 脚本采用相同模式。设置模型、数据和输出路径后，从仓库根目录执行对应脚本。

```bash
source examples/utils/common_env.sh

MODEL_PATH=<path-to-model> \
DATA_ROOT=<path-to-data-root> \
SAVE_ROOT=<path-to-checkpoint-output> \
bash examples/models/run_glm5_4layer.sh --node-ip <head-node-ip>
```

GLM-5 和 GLM-5.2 的训练端默认使用 `DSA_KERNEL_BACKEND=hip`，要求 `CP=1`，并且当前环境能执行 `from hip_dsa import DSA, sparse_attn_forward`。用 `DSA_KERNEL_BACKEND=tilelang bash examples/models/run_glm5_4layer.sh` 或 `DSA_KERNEL_BACKEND=tilelang bash examples/models/run_glm52_4layer.sh` 切换训练端 DSA。SGLang 的推理端参数由各示例脚本配置。

DeepSeek-R1 本体的四层切片在 SGLang 初始化时遇到 AITER MoE 配置错误，未进入训练。DeepSeek-R1-Distill-Llama-70B 的四层测试在训练命令中显式传入了模型配置的 `vocab_size`，完成了两步并保存检查点。当前 Distill 示例脚本尚未提供该参数的入口。

### GLM-5.3 Flash

在仓库根目录运行单机四层文本短测。准备 8 张 HCU、GLM‑5.3 Flash 四层权重和支持 `glm5_next` 的 SGLang。按第 1.4 节安装项目依赖，确认环境可以导入 `straw`（来自 `straw-queue`）。启动脚本会加载 `3rdparty/Megatron-bridge-das` 固定的 Bridge 和 Megatron-LM，并在需要时启动 Ray。

```bash
SMOKE_MODEL_PATH=/data/GLM-5.3-Flash-4layers \
SGLANG_MEM_FRACTION=0.25 \
bash examples/models/run_glm53_flash_8gpu.sh
```

四层文本短测已完成一次训练及训练前后的权重同步。45 层全量、多机和多模态尚未实测。

多机入口为 `examples/models/run_glm53_flash_multinode.sh`。在 head 容器中配置每行一个节点地址的 `HOSTFILE`（首行为 head）、`SSH_KEY`、`SSH_KNOWN_HOSTS` 和远端的 `DOCKER_CONTAINER`。各容器用相同路径挂载仓库、`MODEL_PATH` 和 `PROMPT_DATA`。脚本通过 SSH 启动 Ray worker，确认节点到齐后提交训练。

确定性 FP8 和在线 rollout 的启动命令见 [GLM-5.3 Flash FP8 示例](../examples/models/GLM53_FP8.md)。

## 8. 断点续训

支持断点续训的脚本可添加 `--resume`：

```bash
bash examples/models/run_qwen3_4b.sh --resume
```

确保 `SAVE_ROOT` 指向包含 `latest_checkpointed_iteration.txt` 的 checkpoint 目录。

## 9. 常见问题

| 问题 | 建议处理方式 |
| --- | --- |
| 缺少外部组件路径 | 执行 `git submodule update --init --recursive`，确认当前 HCU 环境可导入 `sglang`。 |
| Ray 无法连接 | 先启动 head 节点，确认地址和端口 `63792`，并检查节点间网络连通性。 |
| Ray 未发现 HCU 资源 | 确认 HCU 运行时可见，并在启动 Ray 前正确设置 `NUM_GPUS`。 |
| 模型或数据路径不存在 | 显式设置 `MODEL_PATH`、`DATA_ROOT`、`TORCH_DIST_PATH`（如需要）和 `SAVE_ROOT`。 |
| 设备内存不足 | 降低 rollout GPU 数量、batch size、响应长度或 `SGLANG_MEM_FRACTION_STATIC`。 |

使用 `bash <script> --help` 查看每个脚本的专用参数。
