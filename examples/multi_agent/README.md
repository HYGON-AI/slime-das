# HCU Multi-Agent RL 训练指南

`run.sh` 统一调用 `train.py`。`--model-config` 加载 Megatron 模型结构，卡数、并行方式、批量和长度由启动命令指定。请复制所选模型的完整命令。只有加上 `--colocate` 才会让训练和推理共用显卡。

## 1. 单机运行

### 1.1 准备源码、模型和数据

#### 源码和数据

在宿主机上执行以下命令，检出 `v0.4.0` 分支。

```bash
mkdir -p ~/slime-multi-agent/logs
cd ~/slime-multi-agent
git clone -b v0.4.0 --recurse-submodules https://github.com/HYGON-AI/slime-das.git
curl -fL --retry 3 -o dapo-math-17k.jsonl \
  https://hf-mirror.com/datasets/zhuzilin/dapo-math-17k/resolve/2e65612930298bde4c5d58fd97b3f23a483aaff9/dapo-math-17k.jsonl
```

#### 模型

在启动容器的宿主机终端设置 `MODEL_PATH`，将示例值替换为实际的 Qwen3-4B-Thinking-2507 权重目录。

```bash
MODEL_PATH="$HOME/slime-multi-agent/Qwen3-4B-Thinking-2507"
```

需要下载时，使用 `hf` 将权重保存到上面设置的目录。 [模型仓库](https://huggingface.co/Qwen/Qwen3-4B-Thinking-2507) · [Hugging Face CLI 安装](https://huggingface.co/docs/huggingface_hub/guides/cli)

```bash
hf download Qwen/Qwen3-4B-Thinking-2507 --local-dir "$MODEL_PATH"
```

也可以使用标准版 Qwen3-4B。已有权重时将 `MODEL_PATH` 设为实际目录，需要下载时执行下面的命令。此时将 1.3 的容器挂载目标和 1.5 的 `--model-path` 都改为 `/models/Qwen3-4B`，保留 `--model-config qwen3-4B`。

```bash
MODEL_PATH="$HOME/slime-multi-agent/Qwen3-4B"
hf download Qwen/Qwen3-4B --local-dir "$MODEL_PATH"
```

### 1.2 构建镜像

在一台有 8 张空闲 HCU 的主机上执行。下文使用的 DTK 镜像包含 PyTorch 2.13.0、SGLang 0.5.22 和 Multi-Agent RL 依赖。首次构建请先按 [HCU 镜像构建指南](../../docs/docker_images/README.md#配置构建机) 在 Linux x86_64 主机上配置 DTK 仓库和工具链地址，并确认能访问 SourceFind。脚本会自动拉取 DTK 基础镜像。

如需沿用设置了 `BASE_REPOSITORY` 的环境，请按[原有 SGLang 底座构建步骤](../../docs/docker_images/README.md#使用已有的-sglang-底座)操作，并将下文单机和双机启动命令中的镜像标签替换为 `slime-hcu:dtk2610-ubuntu22.04-torch2.11.0-py3.12`。

```bash
cd ~/slime-multi-agent/slime-das
unset BASE_REPOSITORY
bash scripts/build-docker-image.sh
```

显式指定 `hcu` 或 `multi-agent` 也会生成下面启动命令使用的镜像。

### 1.3 启动单机容器

从宿主机的 `~/slime-multi-agent` 启动容器。该目录挂载到默认工作目录 `/workspace`，源码位于 `/workspace/slime-das`。启动 Ray 时会应用 HCU 适配，因此源码目录需要可写。

```bash
cd ~/slime-multi-agent
test -r "$MODEL_PATH/config.json" &&
docker run --rm -it --name "slime-multi-agent" --init --pull=never --shm-size=128g \
  --device=/dev/kfd --device=/dev/mkfd --device=/dev/dri --group-add video \
  --security-opt seccomp=unconfined --cap-add SYS_PTRACE --ulimit memlock=-1:-1 \
  --ipc=host --network=host \
  -e USE_HCU_CUSTOM_ALLREDUCE=0 -e RAY_DEDUP_LOGS=0 \
  -v /opt/hyhal:/opt/hyhal:ro \
  -v "$PWD:/workspace" \
  -v "$MODEL_PATH:/models/Qwen3-4B-Thinking-2507:ro" \
  --entrypoint /bin/bash slime-hcu:dtk2610-ubuntu22.04-torch2.13.0-py3.12-sglang0.5.22
```

### 1.4 启动 Ray

以下命令在**容器内执行**。确认 PyTorch 能识别 8 张卡，并等待 `ray status` 显示 8 个 GPU 资源。Triton 和 TorchInductor 的编译缓存默认存放在容器本地的 `/tmp`。

```bash
cd /workspace/slime-das
source examples/utils/common_env.sh
python3 -c 'import torch; n = torch.cuda.device_count(); print(f"HCU: {n}"); assert n == 8'
bash examples/utils/start_ray.sh
```

### 1.5 训练 Qwen3-4B-Thinking-2507（5 步）

启动 Ray 后，在同一容器内运行以下命令。Megatron 训练使用 8 张卡（TP=4、DP=2），SGLang 启动一个 TP=8 的推理引擎，与训练共用这 8 张卡。脚本关闭训练端卸载，保留推理端卸载。在 DAPO-Math-17k 上训练 5 轮 rollout，每轮采样 2 道题，每题生成 2 条轨迹，执行一个训练步。请为最终检查点预留至少 55 GiB 磁盘空间。[Slime 子模块的 Qwen3-4B 配置](../../3rdparty/slime/scripts/models/qwen3-4B.sh)

脚本使用 [Slime 官方 Multi-Agent 实现](../../3rdparty/slime/examples/multi_agent/rollout_with_multi_agents.py)。本例每个 Agent 最多生成 **8192 token**，包含思考过程。Rollout 和 Megatron 的序列长度设为 16384，SGLang 上下文设为 32768。Rewriter 和 Selector 会把上游答案拼到提示词里，实际可生成长度取 8192 与 Rollout 上下文剩余空间中的较小值。

```bash
cd /workspace/slime-das
set -o pipefail
run_dir="/workspace/logs/qwen3-4b-$(date +%Y%m%d-%H%M%S)"
mkdir -p "$run_dir"
bash examples/multi_agent/run.sh \
  --model-path /models/Qwen3-4B-Thinking-2507 \
  --model-config qwen3-4B \
  --prompt-data /workspace/dapo-math-17k.jsonl \
  --save-root "$run_dir" --save-interval 2000 \
  --actor-num-nodes 1 --actor-num-gpus-per-node 8 --colocate \
  --rollout-num-gpus 8 --rollout-num-gpus-per-engine 8 \
  --tensor-model-parallel-size 4 --pipeline-model-parallel-size 1 --sequence-parallel \
  --context-parallel-size 1 --expert-model-parallel-size 1 --expert-tensor-parallel-size 1 \
  --num-rollout 5 --num-steps-per-rollout 1 --num-epoch 1 \
  --rollout-batch-size 2 --n-samples-per-prompt 2 --global-batch-size 4 \
  --rm-type deepscaler --balance-data --eps-clip-high 0.28 --use-rollout-logprobs \
  --rollout-max-response-len 8192 --rollout-max-context-len 16384 \
  --seq-length 16384 --max-position-embeddings 16384 \
  --max-tokens-per-gpu 8192 --log-probs-chunk-size 1024 --optimizer-offload-fraction 1.0 \
  --sglang-mem-fraction-static 0.6 --sglang-context-length 32768 \
  --sglang-max-total-tokens 65536 --sglang-disable-overlap-schedule \
  2>&1 | tee "$run_dir/train.log"
```

在同一终端检查每轮奖励、截断比例和梯度范数。完整运行应包含 `step 0` 到 `step 4` 和检查点保存成功记录。第 5 步结束时，检查点写入 `$run_dir/checkpoints/iter_0000004`。宿主机上的日志和检查点位于 `~/slime-multi-agent/logs/`。

```bash
grep -E 'rollout/rewards|rollout/truncated|train/grad_norm|successfully saved checkpoint' "$run_dir/train.log"
```

官方实现从 `</think>` 后提取答案。标准版 Qwen3-4B 即使开启思考模式，也可能在达到回复上限前没有给出可解析的答案。某条轨迹中所有求解或改写结果都无法解析时，会跳过后续角色。各角色的执行顺序见 [2.7 查看训练结果](#27-查看训练结果)。

## 2. 双机运行

两台机器各需 8 张空闲 HCU，一台运行 Megatron，另一台运行一个 TP=8 的 SGLang 引擎。下面两种模型任选一种，从 2.1 到 2.4 共用准备步骤，最后只执行所选模型的训练命令。

| 模型 | `--model-config` | 训练并行 | 每个 Agent 回复上限 | Rollout 上下文 |
|---|---|---|---:|---:|
| [Qwen3-30B-A3B](#25-训练-qwen3-30b-a3b) | `qwen3-30B-A3B` | TP=4、DP=2、EP=8、CP=1、PP=1 | 8192 | 16384 |
| [Qwen3.8-27B](#26-训练-qwen38-27b) | `qwen3.5-27B` | TP=1、PP=8 | 4096 | 8192 |

参考环境使用驱动 `6.4.2-V2.1.0`，每卡 64 GiB 显存。Ray 的实际训练和推理节点分配以日志为准。使用下文的短题数据各训练 5 步时，30B 和 27B 的训练容器主机内存采样峰值分别约为 466 GiB 和 407 GiB（含文件缓存），检查点分别约为 57 GiB 和 50 GiB。长题或更大的批次可能需要更多内存。

### 2.1 准备源码、模型和数据

确认两台机器的 `~/slime-multi-agent` 指向同一个共享目录。在任一宿主机上准备一次源码和数据即可。

#### 源码

已有 `v0.4.0` 分支且子模块完整的 Git 克隆时，可直接复用 `slime-das`。如果已有目录是从 Windows 上传的，且 `.git` 仍指向 Windows 路径，先将旧源码目录改名，再执行克隆。

```bash
mkdir -p ~/slime-multi-agent/logs
cd ~/slime-multi-agent
git clone -b v0.4.0 --recurse-submodules https://github.com/HYGON-AI/slime-das.git
```

#### 下载数据集

下载固定版本的 DAPO-Math-17k，按行号提取双机示例使用的 20 道短题。完整数据集仍保留在同一目录。

```bash
cd ~/slime-multi-agent
curl -fL --retry 3 -o dapo-math-17k.jsonl \
  https://hf-mirror.com/datasets/zhuzilin/dapo-math-17k/resolve/2e65612930298bde4c5d58fd97b3f23a483aaff9/dapo-math-17k.jsonl
sed -n '355p;1465p;1539p;1769p;2318p;3313p;3536p;3589p;4691p;5506p;8021p;8393p;8626p;8998p;9028p;9059p;9102p;9176p;9487p;10456p' \
  dapo-math-17k.jsonl > dapo-short.jsonl
echo '320b25ad3e86c134189b949a722a6206cbe2d02b7e1680a20413cb17643b2eca  dapo-short.jsonl' | sha256sum -c -
```

#### 准备模型

在**两台宿主机**的终端分别设置 `MODEL_PATH`，指向所选模型的完整 BF16 权重目录。已有权重时，只设置路径即可。需要下载时，在能访问 Hugging Face 的机器上执行对应的 `hf download` 命令，共享目录只需下载一次。[Hugging Face CLI 安装](https://huggingface.co/docs/huggingface_hub/guides/cli)

**Qwen3-30B-A3B**

```bash
MODEL_PATH="$HOME/slime-multi-agent/Qwen3-30B-A3B"
hf download Qwen/Qwen3-30B-A3B --local-dir "$MODEL_PATH"
```

**Qwen3.8-27B**

```bash
MODEL_PATH="$HOME/slime-multi-agent/Qwen3.8-27B"
hf download Qwen/Qwen3.8-27B --local-dir "$MODEL_PATH"
```

### 2.2 构建镜像

建议按 [1.2 构建镜像](#12-构建镜像) 在一台宿主机上构建一次，再用 `docker save` 和 `docker load` 将镜像分发到另一台宿主机。也可以在两台联网主机上分别执行以下命令。运行前确认两台主机使用相同的镜像。

```bash
cd ~/slime-multi-agent/slime-das
unset BASE_REPOSITORY
bash scripts/build-docker-image.sh
```

### 2.3 启动双机容器

在两台宿主机各执行一次。先确认当前终端已设置 `MODEL_PATH`。权重目录按原目录名只读挂载到 `/models` 下，若目录名不同，请同步修改训练命令的 `--model-path`。

```bash
cd ~/slime-multi-agent
test -r "$MODEL_PATH/config.json" &&
docker run --rm -it --name slime-multi-agent --init --pull=never --shm-size=128g \
  --device=/dev/kfd --device=/dev/mkfd --device=/dev/dri --group-add video \
  --security-opt seccomp=unconfined --cap-add SYS_PTRACE --ulimit memlock=-1:-1 \
  --ipc=host --network=host \
  -e USE_HCU_CUSTOM_ALLREDUCE=0 -e SGLANG_USE_CAUSAL_CONV1D=0 \
  -e TORCH_COMPILE_DISABLE=1 -e RAY_DEDUP_LOGS=0 \
  -e PYTHONDONTWRITEBYTECODE= -e PYTHONPYCACHEPREFIX=/tmp/slime-hcu-cache-0/pycache \
  -v /opt/hyhal:/opt/hyhal:ro \
  -v "$PWD:/workspace" \
  -v "$MODEL_PATH:/models/$(basename "$MODEL_PATH"):ro" \
  --entrypoint /bin/bash slime-hcu:dtk2610-ubuntu22.04-torch2.13.0-py3.12-sglang0.5.22
```

上述通信和缓存设置在 Ray 启动前生效。若节点无法互相解析主机名，在两个容器的 `docker run` 中都加上 `--add-host <主机名>:<内网IP>`，每台节点各一项。

### 2.4 启动 Ray

在两个容器内各执行一次，确认 PyTorch 能识别 8 张卡。用 `hostname -I` 查看内网 IP，选择两台机器能相互访问的地址。

```bash
cd /workspace/slime-das
source examples/utils/common_env.sh
python3 -c 'import torch; n = torch.cuda.device_count(); print(f"HCU: {n}"); assert n == 8'
hostname -I
```

先在**主节点容器**内执行，将占位符换成实际 IP。

```bash
cd /workspace/slime-das
unset NCCL_TOPO_FILE
bash examples/utils/start_ray.sh "<主节点内网 IP>"
```

再在**工作节点容器**内执行。两个容器都要保持运行。

```bash
cd /workspace/slime-das
unset NCCL_TOPO_FILE
bash examples/utils/start_ray_worker.sh "<主节点内网 IP>" "<工作节点内网 IP>"
```

回到**主节点容器**，确认 Ray 显示 **2 台节点、16 张 GPU**，并检查两边的运行环境。环境检查通过后，选择 2.5 或 2.6 运行一次。

```bash
cd /workspace/slime-das
source examples/utils/common_env.sh
ray_address="$(<"$RAY_TMPDIR/ray_current_cluster")"
ray status --address="$ray_address"
python3 examples/utils/check_ray_nodes.py --address "$ray_address" --expect-nodes 2 --timeout 300
```

### 2.5 训练 Qwen3-30B-A3B

在主节点容器内运行 5 步。MoE 使用 8 路专家并行、ETP=1、All-to-All 分发和分组矩阵乘法。优化器的 CPU 卸载比例为 40%。保留原生 Transformer Engine 和融合 RoPE，关闭 MoE 重排融合和 bias SwiGLU 融合。

`--no-moe-permute-fusion` 由 `run.sh` 处理，仅在本次启动时移除[模型结构脚本](../../scripts/models/qwen3-30B-A3B.sh)中启用的 `--moe-permute-fusion`。

```bash
cd /workspace/slime-das
set -o pipefail
unset NCCL_TOPO_FILE
run_dir="/workspace/logs/qwen3-30b-a3b-$(date +%Y%m%d-%H%M%S)"
mkdir -p "$run_dir/logs"
bash examples/multi_agent/run.sh \
  --model-path /models/Qwen3-30B-A3B \
  --model-config qwen3-30B-A3B \
  --prompt-data /workspace/dapo-short.jsonl \
  --save-root "$run_dir" --save-interval 2000 --no-save-optim --no-load-optim --no-load-rng \
  --actor-num-nodes 1 --actor-num-gpus-per-node 8 \
  --rollout-num-gpus 8 --rollout-num-gpus-per-engine 8 \
  --tensor-model-parallel-size 4 --pipeline-model-parallel-size 1 --sequence-parallel \
  --context-parallel-size 1 --expert-model-parallel-size 8 --expert-tensor-parallel-size 1 \
  --no-moe-permute-fusion --no-bias-swiglu-fusion \
  --train-env-vars '{"NVTE_USE_HIPBLASLT_GROUPEDGEMM":"1"}' \
  --num-rollout 5 --num-steps-per-rollout 1 \
  --rollout-batch-size 1 --n-samples-per-prompt 2 --global-batch-size 2 \
  --rm-type math --balance-data --eps-clip-high 0.28 --use-rollout-logprobs \
  --rollout-max-prompt-len 384 --rollout-max-response-len 8192 --rollout-max-context-len 16384 \
  --seq-length 16384 --max-position-embeddings 16384 --calculate-per-token-loss \
  --max-tokens-per-gpu 1536 --log-probs-chunk-size 1024 --optimizer-offload-fraction 0.40 \
  --sglang-mem-fraction-static 0.6 --sglang-context-length 16384 \
  --sglang-max-running-requests 4 --sglang-max-total-tokens 32768 --sglang-disable-overlap-schedule \
  2>&1 | tee "$run_dir/logs/train.log"
```

Rollout、SGLang 和 Megatron 的上下文均为 16384 token。每次回复最多 8192 token，实际还受当前提示词占用的上下文限制。训练的每卡动态分批预算为 1536 token，超出预算的单条样本会独占一个微批。如果日志仍在输出 `Decode batch` 且 token 数持续增长，说明推理仍在进行。

### 2.6 训练 Qwen3.8-27B

在主节点容器内运行 5 步。Qwen3.8-27B 使用仓库的 `qwen3.5-27B` 模型结构配置。每个 Agent 最多回复 4096 token，Rollout、SGLang 和 Megatron 的上下文均为 8192 token。

下面的命令将 64 层分给 8 个流水线阶段。首尾各 5 层，为词嵌入和输出层留出显存，中间 6 个阶段各 9 层。所有阶段统一使用 `--optimizer-offload-fraction 0.35`。调整流水线并行度或布局时，请同步调整或移除首尾层数参数。若权重挂载路径有变化，请同时更新 `--model-path` 和 `--ref-load`。

```bash
cd /workspace/slime-das
set -o pipefail
unset NCCL_TOPO_FILE
run_dir="/workspace/logs/qwen3.8-27b-$(date +%Y%m%d-%H%M%S)"
mkdir -p "$run_dir/logs"
bash examples/multi_agent/run.sh \
  --model-path /models/Qwen3.8-27B \
  --model-config qwen3.5-27B \
  --ref-load /models/Qwen3.8-27B \
  --prompt-data /workspace/dapo-short.jsonl \
  --save "$run_dir" --save-interval 99 --no-save-optim --no-load-optim --no-load-rng \
  --actor-num-nodes 1 --actor-num-gpus-per-node 8 \
  --rollout-num-gpus 8 --rollout-num-gpus-per-engine 8 \
  --tensor-model-parallel-size 1 --pipeline-model-parallel-size 8 \
  --decoder-first-pipeline-num-layers 5 --decoder-last-pipeline-num-layers 5 \
  --expert-model-parallel-size 1 \
  --num-rollout 5 --num-steps-per-rollout 1 \
  --rollout-batch-size 1 --n-samples-per-prompt 2 --global-batch-size 2 \
  --rm-type math --kl-coef 0 \
  --rollout-max-prompt-len 384 --rollout-max-response-len 4096 --rollout-max-context-len 8192 \
  --seq-length 8192 --max-position-embeddings 8192 --calculate-per-token-loss \
  --max-tokens-per-gpu 1536 --optimizer-offload-fraction 0.35 \
  --sglang-mem-fraction-static 0.82 --sglang-context-length 8192 --sglang-max-running-requests 4 \
  2>&1 | tee "$run_dir/logs/train.log"
```

### 2.7 查看训练结果

两个双机示例都使用 [Slime 官方 Multi-Agent 实现](../../3rdparty/slime/examples/multi_agent/agent_system.py)，开启思考模式，并通过 `--rollout-skip-special-tokens` 避免将上游回复中的结束标记拼入下一轮提示词。每轮采样 1 道题、2 条轨迹，执行 1 个训练步。每条完整轨迹包含 5 次 Solver 求解、5 次 Rewriter 改写和 1 次 Selector 选择。

官方实现从 `</think>` 后提取答案。如果求解或改写阶段没有可解析的答案，会跳过后续角色。`rollout/truncated` 表示回复被截断的比例。奖励和梯度反映整轮训练情况，仅凭这两项无法确认每条轨迹都执行了选择。

在同一终端检查每轮奖励、截断比例和梯度范数。完整运行会记录 `step 0` 到 `step 4`，最后保存检查点并同步权重。

```bash
grep -E 'rollout/rewards|rollout/truncated|train/grad_norm|successfully saved checkpoint' "$run_dir/logs/train.log"
```

30B 使用 `--save-root "$run_dir"`，检查点写入 `$run_dir/checkpoints/iter_0000004`。27B 使用 `--save "$run_dir"`，检查点写入 `$run_dir/iter_0000004`。两种配置都不保存优化器状态。需要使用完整数据集时，将 `--prompt-data` 改为 `/workspace/dapo-math-17k.jsonl`。

## 3. 接入其他模型

以 Qwen3.5-4B 为例。将 `MODEL_PATH` 设为宿主机上的 Qwen3.5-4B 权重目录，启动容器时使用下面的模型挂载行。

```bash
  -v "$MODEL_PATH:/models/Qwen3.5-4B:ro" \
```

在 Ray 已启动的容器内执行以下命令。本例使用 4 张训练卡和 4 张推理卡，每次回复最多 1024 token，Rollout 上下文为 8192 token。[Slime 子模块的 Qwen3.5-4B 配置](../../3rdparty/slime/scripts/models/qwen3.5-4B.sh)

切换模型时，必填的三项为 `--model-path`（容器内权重目录）、`--model-config`（Megatron 结构脚本名称或路径）和 `--prompt-data`（训练 JSONL）。按名称查找时，脚本优先使用 `scripts/models/`，再查找 `3rdparty/slime/scripts/models/`。权重的 `config.json` 仅用于向支持该设置的结构脚本提供 RoPE 基数。请按实际资源调整并行和长度参数，并用 `--save-root`、`SAVE_ROOT` 或 `--save` 指定输出位置。

```bash
cd /workspace/slime-das
set -o pipefail
run_dir="/workspace/logs/qwen3.5-4b-$(date +%Y%m%d-%H%M%S)"
mkdir -p "$run_dir"
bash examples/multi_agent/run.sh \
  --model-path /models/Qwen3.5-4B \
  --model-config qwen3.5-4B \
  --prompt-data /workspace/dapo-math-17k.jsonl \
  --save-root "$run_dir" --save-interval 2000 \
  --actor-num-nodes 1 --actor-num-gpus-per-node 4 \
  --rollout-num-gpus 4 --rollout-num-gpus-per-engine 4 \
  --tensor-model-parallel-size 4 --pipeline-model-parallel-size 1 --sequence-parallel \
  --context-parallel-size 1 --expert-model-parallel-size 1 --expert-tensor-parallel-size 1 \
  --num-rollout 5 --num-steps-per-rollout 1 --num-epoch 1 \
  --rollout-batch-size 2 --n-samples-per-prompt 2 --global-batch-size 4 \
  --rm-type deepscaler --balance-data --eps-clip-high 0.28 --use-rollout-logprobs \
  --rollout-max-response-len 1024 --rollout-max-context-len 8192 \
  --max-tokens-per-gpu 4096 --log-probs-chunk-size 1024 --optimizer-offload-fraction 1.0 \
  --sglang-mem-fraction-static 0.6 --sglang-max-running-requests 16 \
  2>&1 | tee "$run_dir/train.log"
```

仓库中其他模型的脚本和权重要求见 [HCU 用户指南](../../docs/user_guide.md#2-支持模型和示例)。
