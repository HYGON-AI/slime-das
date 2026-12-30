# slime-das

slime-das v0.4.0 基于固定提交的 [THUDM/slime](https://github.com/THUDM/slime)，用于在 HCU 平台上通过 Megatron-LM 和 SGLang 进行大规模强化学习训练。

## 特性

- 支持 HCU 平台训练和 rollout
- 支持 Ray 分布式资源调度
- 支持 SGLang rollout 服务
- 支持 Megatron-LM Actor 训练
- 支持通过 Megatron-Bridge 加载 HuggingFace 模型权重
- 提供 Qwen、GLM 和 DeepSeek 模型训练示例

## 目录结构

```text
slime-das/
├── examples/                # HCU 启动脚本、环境配置和其他训练示例
├── 3rdparty/slime/          # THUDM/slime 上游固定提交（7acc8813）
├── 3rdparty/Megatron-LM-das/     # 1be32909，训练使用 Core 0.19.2（4b4acac9）
├── 3rdparty/Megatron-bridge-das/ # beaa120c，Bridge（51885cf1）及其 Megatron-LM（cd4afffa）
├── hcu_slime/               # 海光适配和覆盖模块
├── requirements.txt         # 项目直接 Python 依赖
├── LICENSE                  # Apache License 2.0
└── README.md
```

## 环境要求

- Linux
- Python 3.10 或更高版本
- 已完成 HCU 驱动和运行时环境配置
- 已安装 HCU 版本的 PyTorch、SGLang 和所需原生算子

> HCU 设备运行时、PyTorch、SGLang 和原生算子由 HCU 基础镜像或软件栈提供，不包含在 `requirements.txt` 中。

默认 `hcu` 镜像使用 DTK 26.10、Python 3.12、PyTorch 2.13.0 和 SGLang 0.5.22，包含 [Multi-Agent RL](examples/multi_agent/README.md) 依赖。`multi-agent` 与 `hcu` 构建同一镜像。[Coding Agent RL](examples/coding_agent_rl/README.md) 使用额外安装了配套 Router 的 `coding-rl` 镜像。

已设置 `BASE_REPOSITORY` 的构建机仍可按[原有 SGLang 底座构建步骤](docs/docker_images/README.md#使用已有的-sglang-底座)构建 `hcu`、`multi-agent` 和 `coding-agent`。构建下文的 DTK 镜像前，请先运行 `unset BASE_REPOSITORY`。

## 安装

```bash
git clone --branch main --recurse-submodules https://github.com/HYGON-AI/slime-das.git
cd slime-das
```

首次构建请先[配置 DTK 仓库和工具链地址](docs/docker_images/README.md#配置构建机)。在仓库根目录运行 `bash scripts/build-docker-image.sh`，脚本从 DTK 26.10 SHCA 基础镜像构建默认 HCU 镜像。Coding RL 专用镜像见 [HCU 镜像构建指南](docs/docker_images/README.md)。启动容器时，将完整仓库以可写方式挂载到 `/workspace/slime-das`，使用镜像自带的 `/opt/slime-venv`。

自行配置 Python 环境时，在已安装 HCU 软件栈的环境中执行以下命令。

```bash
python -m pip install -r requirements.txt
```

## 维护 HCU 适配和上游依赖

日常开发在 `hcu_slime/` 维护适配代码，在 `examples/models/` 维护模型脚本。需要替换上游 Slime 模块时，在 `hcu_slime/overrides/` 按上游相对路径维护对应文件。不要把应用后的改动提交到 Slime 子模块。

从旧版主分支升级后，在仓库根目录初始化依赖并验证适配：

```bash
git submodule sync --recursive
git submodule update --init --recursive
python tools/prepare_slime.py apply
python tools/prepare_slime.py check
```

`apply` 会将覆盖文件写入本地 Slime 工作区，因此该子模块可能显示为已修改。切换分支或升级依赖前，先运行 `python tools/prepare_slime.py restore`。升级上游时，逐个核对新提交中被覆盖文件的变化，更新对应适配，提交新的子模块指针和配套修改。验证通过后再合入 `main`。

## 配置外部组件路径

默认使用仓库固定的 Megatron 子模块，并沿用环境中安装的 SGLang。在仓库根目录运行以下命令可清除环境中预设的源码路径：

```bash
export SLIME_ROOT="$(pwd)"
unset HCU_MEGATRON_ROOT HCU_MEGATRON_BRIDGE_ROOT MEGATRON_LM_ROOT MEGATRON_BRIDGE_ROOT SGLANG_ROOT
```

如需联调其他 checkout，可显式设置上述变量。

## 快速开始

以下示例在单台 8 卡 HCU 节点启动 Qwen3-4B 训练。在仓库根目录执行，将 `<head-node-ip>` 替换成 Ray head 节点的 IP。

```bash
NUM_GPUS=8 bash examples/utils/start_ray.sh "<head-node-ip>"
```

运行训练命令前，请将尖括号中的模型、数据和检查点输出路径替换成容器内的实际路径，并填入上一步使用的节点 IP。

```bash
MODEL_PATH="<path-to-model>" \
DATA_ROOT="<path-to-data-root>" \
SAVE_ROOT="<path-to-checkpoint-output>" \
SUBMIT_MODE=direct \
bash examples/models/run_qwen3_4b.sh --node-ip "<head-node-ip>"
```

完整的环境配置、单机和多节点流程请参阅 [HCU 用户指南](docs/user_guide.md)。其他示例见 [示例索引](examples/README.md)。

使用 Codex 和 Claude Code 在 MiMo 编程任务上训练 Qwen3.8-27B，见 [Coding Agent RL 示例](examples/coding_agent_rl/README.md)。

## 支持模型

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

## 依赖说明

`requirements.txt` 包含项目直接 Python 依赖，其中包括 `torch_memory_saver`。以下组件需要按 HCU 软件栈文档或基础镜像说明提前安装：

- HCU 驱动和运行时
- HCU 版本 PyTorch
- SGLang
- Megatron-LM
- Megatron-Bridge

## 上游项目与版权

slime-das 基于 [THUDM/slime](https://github.com/THUDM/slime) 进行 HCU 平台适配开发。

- 上游仓库：https://github.com/THUDM/slime
- 子模块固定提交：`7acc88139631af1678dddb2abf7430c29135d26e`
- 上游许可证：`Apache-2.0`

Modified by Hygon Information Technology Co., Ltd., 2026.

本仓库保留上游版权和许可证声明，详见 [LICENSE](LICENSE) 与 [NOTICE](NOTICE)。

HCU 平台适配、示例脚本、用户指南和 HCU 测试相关修改的版权归属：

```text
Copyright (c) 2026 Hygon Information Technology Co., Ltd.
```

第三方组件、固定版本、来源和许可证信息见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。

## 开源许可

本项目采用 [Apache License 2.0](LICENSE)。上游来源与版权归属说明见 [NOTICE](NOTICE)。
