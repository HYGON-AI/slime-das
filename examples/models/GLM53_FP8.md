# GLM-5.3 Flash FP8 实验入口

先按项目文档初始化子模块并执行 `python3 tools/prepare_slime.py apply`，在所有节点准备一致的 HCU PyTorch、Transformer Engine、`flash_train`、Megatron、SGLang、模型和数据。该入口需要支持 blockwise FP8 的环境。训练侧的 HIP DSA 前反向和 KDA 均使用 `flash_train.torch`。仅含 KDA 的 wheel 缺少 DSA 接口，请在各节点的训练环境中检查实际导入路径。

```bash
python3 - <<'PY'
import inspect
from flash_train.torch import DSA, chunk_kda, sparse_attn_forward
for op in (chunk_kda, sparse_attn_forward, DSA.sparse_attention_backward_wrapper):
    print(op.__name__, inspect.getfile(op))
PY
```

`run_glm53_flash_fp8_deterministic.sh` 默认设置 `SLIME_GLM53_KDA_BACKEND=flash_train` 和 `SLIME_GLM53_DSA_BACKEND=hip`。其他入口需将这两个变量传到训练 Actor。开启 `--deterministic-mode` 后，KDA 输出端按 Megatron 的顺序在 FP32 下计算 RMSNorm、权重缩放与 sigmoid 门控，最后转回输入类型。关闭该选项时仍使用 FLA 融合门控。此选项并不控制 SGLang 在线采样，需分别验证训练和推理复现性。

在 Ray head 容器中设置 `HOSTFILE`、`MODEL_PATH`、`PROMPT_DATA`，按实际环境设置节点卡数和并行度。例如已有 Ray 集群时：

```bash
HOSTFILE=/path/hosts MODEL_PATH=/path/model PROMPT_DATA=/path/prompts.jsonl \
USE_EXISTING_RAY=1 GPUS_PER_NODE=4 SMOKE_LAYERS=4 PP=2 EP=4 ROLLOUT_TP=8 \
bash examples/models/run_glm53_flash_fp8_deterministic.sh
```

单机和多节点启动器均显式关闭 SGLang 自定义 AllReduce。多节点启动器会将 `USE_HCU_CUSTOM_ALLREDUCE=0` 转发给 Ray worker。

默认使用 hybrid blockwise FP8、训练种子 1234、rollout 种子 42、HIP DSA records，并关闭 checkpoint 保存。可以通过 `FP8_FORMAT`、`FP8_RECIPE`、`TRAIN_SEED`、`ROLLOUT_SEED`、`HIP_DSA_DET_*` 覆盖；设置 `DISABLE_CHECKPOINT_SAVE=0` 启用保存。未设置 `USE_EXISTING_RAY=1` 时，基础脚本会通过 SSH 启动 Ray。

训练 actor 默认使用容器中已安装的依赖。如果需要旧实验的独立运行时，可以设置 `GLM53_RL_RUNTIME`，将其加入训练 actor 的 Python 和库搜索路径。该目录需要在所有节点以相同路径访问。使用已有 Ray 时，需先在各节点应用并检查 Slime 覆盖层。

按照 11 月 26 日报告准备在线 rollout，可使用 `run_glm53_online_fp8.sh`。设置 `HOSTFILE`、`MODEL_PATH`、`PROMPT_DATA`、`SGLANG_ROOT` 和不存在的 `RUN_DIR`，并确保 Ray 已启动：

```bash
bash examples/models/run_glm53_online_fp8.sh
```

第二次运行使用另一个新 `RUN_DIR`。脚本采用报告中的 30 轮、每轮 16 条在线样本、deepscaler、请求级种子、pytorch sampling 和关闭 EAGLE 的配置，并保存 rollout 与训练调试数据。不得添加 `--load-debug-rollout-data`，否则不再是在线实验。

在线启动器默认从当前 Python 环境定位 `torch_memory_saver` 的预加载库。库安装在其他位置时，请设置 `GLM53_TMS_PRELOAD`。

0.4.0 的覆盖层已接入请求级种子、rollout actor 环境和训练侧权重更新 session。在线入口会检查当前覆盖层，并启用 `--tensor-weight-update-session`。目标环境需要报告所用的定制 SGLang seeded sampling、fixed HCU adapter 和 begin/end 权重更新接口。配置中使用成功运行日志里的 DSA prefill `flashmla_sparse` 和 decode `fa3`。

默认从 `3rdparty/Megatron-LM-das/3rdparty/Megatron-LM` 加载训练用 Megatron-LM，从 `3rdparty/Megatron-bridge-das/3rdparty/Megatron-Bridge/src` 加载 Bridge。联调 dev Bridge 时，可将 `BRIDGE_ROOT` 指向包含 `src/megatron/bridge` 的 checkout，或用 `MEGATRON_BRIDGE_ROOT` 和 `GLM53_MEGATRON_LM_ROOT` 分别指定源码目录。显式选择的 `BRIDGE_ROOT` 可以使用其已初始化的 Megatron-LM 子模块。训练和在线 rollout actor 使用同一套路径解析，已有 Ray 集群也会收到这些路径。

默认仍加载 `hcu_megatron_bridge.megatron_adaptor`。已经按 dev Bridge 文档准备了 HCU 支持，且环境不提供这个 Python 适配包时，可以设置 `HCU_SLIME_MEGATRON_ADAPTER=none`。在线 FP8 仍需为 SGLang 提供兼容的 HCU adapter。默认固定的 Megatron-LM `4b4acac9` 会触发单机启动器的 CPU optimizer offload 安全检查。启用 CPU optimizer offload 时，请通过 `GLM53_MEGATRON_LM_ROOT` 指定已修复 FP32 副本刷新的 Megatron-LM，例如使用固定提交 `d6679f48` 的 dev Bridge 环境。

如果 Megatron-LM 也提供 `megatron.bridge`，启动脚本优先加载显式选定的 Bridge 源码。部署时应记录两台节点实际加载的 Megatron、SGLang、HCU adapter 和 HIP 运行时版本。目标 HCU 集群上的在线复现仍待验证。

多节点脚本只向 Ray 作业传递明确列出的运行参数。新增通信或算子开关时，请核对 `run_glm53_flash_multinode.sh` 中的变量清单。不要将访问令牌或密钥写入清单或 `GLM53_TRAIN_ENV_JSON`。

## 共置模式权重更新

若 SGLang 支持权重更新 session，可在多节点命令中增加以下选项：

```bash
UPDATE_WEIGHT_BUFFER_SIZE=1073741824 bash examples/models/run_glm53_flash_multinode.sh \
  --tensor-weight-update-session --weight-update-empty-cache-interval 8 --prefetch-weight-bucket
```

单机启动器的桶大小默认为 1 GiB，多节点为 512 MiB。缓存清理间隔默认为 `1`。增加间隔后，IPC 仍按桶回收，每次权重更新结束后仍会清理缓存。预取默认关闭，启用后在纯共置且无需独立专家传输时提前准备一个桶，并保留当前桶的 IPC 缓冲直到收到确认。增大桶和启用预取都会增加峰值显存。通信路径保留原有 3 GiB 清理阈值。

## 旧分支运行证据

旧目录的 `hcu_example/logs/glm53_flash_multinode_20261124_123354_332134.log` 和 `glm53_flash_multinode_20261124_124030_346339.log` 均显示任务成功，且包含第 0–29 步。逐步对比日志中的 `train/loss` 和 `train/grad_norm`，30 步的两个标量全部相同，梯度范数均非零。日志审计记录了 hybrid blockwise FP8、HIP DSA、flash_train KDA、PP=2、EP=4 和 PyTorch 确定性模式；旧实验脚本使用固定 rollout 数据回放。这是旧软件栈下的训练回放证据，不能证明模型全部状态一致或实时 rollout 确定。

11 月 26 日报告记录的两次在线任务（`20261126_140358_2356683`、`20261126_143117_2403135`）逐样本比较中，480 条 token、回答长度和 reward 均一致。log probability 有细微差异，30 步梯度均为零，不能证明非零梯度或有效权重更新确定。0.4.0 尚未在相同环境完成对应验证。
