# HCU 镜像构建

在 Linux amd64 主机的仓库根目录运行 [构建脚本](../../scripts/build-docker-image.sh)。默认 HCU 和 Coding RL 镜像共用 DTK 26.10、Python 3.12、PyTorch 2.13.0、SGLang 0.5.22 以及 vLLM 和 HiCache 修复。构建过程假设构建机可访问内网基础镜像仓库、SourceFind、工具链服务器及 GitHub Releases（用于拉取 Coding RL 配套 Router wheel）。

| 构建目标 | 输出标签 | 用途 |
| --- | --- | --- |
| `hcu`（默认）、`multi-agent` | `slime-hcu:dtk2610-ubuntu22.04-torch2.13.0-py3.12-sglang0.5.22` | 常规训练、推理和 [Multi-Agent RL](../../examples/multi_agent/README.md) |
| `coding-rl` | `slime-coding-rl:dtk2610-torch2.13-sglang0.5.22` | [Coding Agent RL](../../examples/coding_agent_rl/README.md)，包含 SGLang top-p 补丁与配套 Router |

如果构建机已设置 [旧版 SGLang 底座](#使用已有的-sglang-底座) 的 `BASE_REPOSITORY`，`hcu` 和 `multi-agent` 会沿用原构建流程和标签。要切换到本页的 DTK 构建流程，先运行 `unset BASE_REPOSITORY`。`coding-rl` 始终使用 DTK 构建流程。`coding-agent` 始终使用原有归档和参考镜像。

## 配置构建机

在构建机上为当前用户配置一次。将[模板](../../docker/docker-build.env.example)复制到仓库外，编辑两行地址。已有配置时直接编辑，保留原值。

```bash
mkdir -p ~/.config/slime-das
config=~/.config/slime-das/docker-build.env
test -e "$config" || install -m 600 docker/docker-build.env.example "$config"
vi "$config"
```

- `DTK_REPOSITORY` 填写托管下表所列镜像的 `<registry>/<namespace>/dtk`，不带协议、标签或摘要。脚本自动追加固定摘要。已有镜像时可直接导出 `DTK_IMAGE` 指定本地别名或 ID，脚本仍会核对镜像 ID。
- `AICC_RESOURCE_SERVER_URL` 填写工具链服务器根地址。服务器需提供 `/ai_cc/Nightly/`、`/Jenkins/CI_scripts/` 和 `/dtk-archived/nightly/`。脚本校验安装器摘要后，使用该地址获取 AICC 和 BLAS 包。

文件只接受上面两个键、空行及以 `#` 开头的注释。使用 `KEY=value`，不加引号或 `export`。可用 `SLIME_DOCKER_CONFIG` 指定其他路径。CI 可直接设置同名环境变量，环境变量优先。仓库认证使用构建机的 Docker 登录配置，不要把凭据写进地址或构建参数。

脚本把校验后的 DTK 本地镜像 ID 传给 Docker。在未配置 HTTP 代理且工具链地址使用 HTTP 和 IPv4 时，脚本通过 `--add-host` 将构建专用名称 `slime-toolchain.invalid` 指向该 IP，服务器需接受该主机名。使用 HTTPS 或代理时会保留配置的地址，请使用允许公开的域名或受控构建环境。

## 构建默认 HCU 镜像

完成配置后，在仓库根目录运行以下命令。

```bash
bash scripts/build-docker-image.sh hcu
```

脚本按固定摘要拉取 DTK 26.10 SHCA 基础镜像并核对本地镜像 ID。如本地已有同一镜像，可用 `DTK_IMAGE` 指定其本地别名。

| 基础镜像 | 固定值 |
| --- | --- |
| 来源标签 | `<registry>/<namespace>/dtk:26.10-ubuntu22.04-py3.12-sf_b075` |
| Manifest 摘要 | `sha256:b0003af37845a7a2c2380136e762e85ef010633f2e8b0299109e8efc8fb30733` |
| 本地镜像 ID | `sha256:80248e8cf48a56ec56c0cb790ecc52dbbb0a29621b10f83966d436c837740f5c` |

[Dockerfile.dtk](../../docker/Dockerfile.dtk) 创建 `/opt/slime-venv`，从 SourceFind 安装 HCU 原生组件，并用 uv 安装通用依赖。镜像包含 HCU 插件 `g376b99`、适配器和内核 `g16cfbe`。AICC 固定到 `2.0.0+dtk2610.2612211856.g563e1c`。BLAS 安装器默认选择 DTK 26.10 的最新归档，部分 Python 包也会在构建时解析版本。需要复用完全相同的环境时，请保存构建好的镜像。

构建时应用 Slime 基础补丁（`sglang-base.patch`），并直接从 SourceFind 按地址和 SHA-256 在线安装最后 19 个 wheel。两种镜像都内置 `straw-queue==0.1.5`，两个构建目标均检查 `Coordinator.yield_tasks`。训练默认使用 Ray `object-store`。

普通镜像默认进入 `/workspace`。将递归检出的仓库挂载到 `/workspace/slime-das`。自定义标签时可用 `bash scripts/build-docker-image.sh hcu <镜像标签>`。

默认使用 `https://pypi.sourcefind.cn`。使用镜像源时，`SOURCEFIND_WHEEL_ROOT` 指定固定 wheel 的根地址，`SOURCEFIND_INDEX_URL` 指定通用依赖的 Python 包索引。仅配置前者不会改变后者。

### 验证 vLLM 和 HiCache

锁定的 vLLM 0.33.0 HCU wheel（`g3e7a4f`）在 `_rocm_C.abi3.so` 中使用 Zstandard 压缩的 HIP 包。当前 DTK 解包会报 `Unbundle Objects Error` 和 `Z_DATA_ERROR`，Python 导入仍可能返回成功。[Dockerfile.dtk](../../docker/Dockerfile.dtk) 内嵌的重打包脚本只处理 SHA-256 匹配的原库，将 14 个包逐个转为 zlib，放入新的 ELF 只读段并更新引用。每个包的完整解压内容必须逐字节一致，DTK 必须同时列出主机条目、`gfx928`、`gfx92a`、`gfx936`、`gfx938`。任一检查失败都会中止构建。原始与最终摘要保存在 vLLM 包目录的 `hip-bundles.json`。

Dockerfile 内嵌的 HiCache 补丁在 `page_first_direct` 下按页内连续片段搬运 K/V、MTP 和 GDN 状态。构建时会执行 CPU 自检，并将设备检查脚本写入镜像。各机型的运行结果需在对应硬件上验证。

在已分配 HCU 并挂载驱动的容器中执行以下命令，检查本机架构、vLLM 导入日志、FP16 和 BF16 的 LLMM1 结果及 HiCache 读写。

```bash
HCU_ADAPTER_HOST=none python3 /opt/slime-coding-rl/check_vllm.py
HCU_ADAPTER_HOST=none python3 /opt/slime-coding-rl/hicache_direct.py --self-test --device cuda
```

## 构建 Coding RL 专用镜像

[Dockerfile.coding-rl](../../docker/coding-rl/Dockerfile.coding-rl) 继承默认 `hcu` 镜像，在其中应用 `sglang-top-p.patch`（exact top-p replay 补丁）、联网安装 Slime 配套的 `sglang-router` fork wheel（支持 `custom_params` 转发和 `consistent_hashing`），并用内嵌脚本验证 `custom_params` 转发。如需替换为内网镜像地址，可通过 `SGLANG_ROUTER_WHEEL_URL` 覆盖。

```bash
bash scripts/build-docker-image.sh coding-rl
image=slime-coding-rl:dtk2610-torch2.13-sglang0.5.22
docker run --rm --network none -e HCU_ADAPTER_HOST=none --entrypoint python3 \
  "$image" /opt/slime-coding-rl/check_router.py
```

脚本先构建或复用缓存中的默认 HCU 镜像，再验证 Router 的 `consistent_hashing`、候选概率回放和普通生成。直接启动推理时在该进程前指定 `HCU_ADAPTER_HOST=sglang`。Slime 会为本地引擎设置此变量。保持 `SGLANG_KV_LAYOUT_HCU_FA=0`，避免启用与打包 MTP 缓存不兼容的布局。分离式 prefill/decode、量化增量更新和大并发吞吐需要另行验证。

需要保留现有镜像时，同时指定两个临时标签，避免覆盖默认 HCU 标签。

```bash
HCU_IMAGE_TAG=slime-hcu:check bash scripts/build-docker-image.sh coding-rl slime-coding-rl:check
```

### 直接用 Docker 构建

直接执行 `docker build` 时请先在当前终端导出 `DTK_REPOSITORY` 和 `AICC_RESOURCE_SERVER_URL`。Docker 不读取上述配置文件，也不会执行脚本的镜像 ID 校验。仅构建普通镜像时执行第一条构建命令即可。

```bash
docker build -f docker/Dockerfile.dtk --target hcu -t slime-hcu:local \
    --build-arg "DTK_IMAGE=${DTK_REPOSITORY:?}@sha256:b0003af37845a7a2c2380136e762e85ef010633f2e8b0299109e8efc8fb30733" \
    --build-arg "AICC_RESOURCE_SERVER_URL=${AICC_RESOURCE_SERVER_URL:?}" .
docker build -f docker/coding-rl/Dockerfile.coding-rl --build-arg HCU_IMAGE=slime-hcu:local -t slime-coding-rl:local .
```

### 运行准备

按 [HCU 用户指南](../user_guide.md) 配置设备、驱动和共享存储。将递归检出的仓库以可写方式挂载到 `/workspace/slime-das`，供 `tools/prepare_slime.py apply` 使用。共享目录在各节点使用相同绝对路径。

按 [Coding RL 教程](../../examples/coding_agent_rl/README.md#2-下载-mimo-数据集和任务镜像) 使用 skopeo 下载任务镜像，准备模型和 CLI，启动沙箱后再[验证训练环境](../../examples/coding_agent_rl/README.md#5-验证训练环境)。

## 使用已有的 SGLang 底座

在能访问底座镜像仓库和 SourceFind 的 Linux amd64 主机上，从仓库根目录运行构建脚本。脚本使用 Docker 内置构建器。请将 BASE_REPOSITORY 设为托管指定 sf_b075 底座的镜像仓库路径，不含标签或摘要。构建脚本按摘要获取镜像并校验镜像 ID。

### 构建 HCU 镜像

```bash
export BASE_REPOSITORY="<registry>/<namespace>/sglang"
bash scripts/build-docker-image.sh
```

设置 `BASE_REPOSITORY` 后，脚本默认构建 [Dockerfile](../../Dockerfile) 的 `hcu` 目标，生成 `slime-hcu:dtk2610-ubuntu22.04-torch2.11.0-py3.12`。标签对应 DTK 26.10、Ubuntu 22.04、PyTorch 2.11.0 和 Python 3.12。镜像包含 Multi-Agent RL 所需的依赖，容器默认进入 `/workspace`，从其子目录 `/workspace/slime-das` 加载 Slime、DAS Megatron-LM 和 DAS Megatron-Bridge 源码。 [单机 8 卡运行流程](../../examples/multi_agent/README.md)

默认目标使用空 Docker 构建上下文，构建只需根目录的 `Dockerfile` 和 `scripts/build-docker-image.sh`。需要自定义标签时，运行 `bash scripts/build-docker-image.sh hcu <镜像标签>`。已有命令中的 `multi-agent` 也可作为 `hcu` 的兼容目标。

### 构建 Coding Agent 镜像

```bash
export BASE_REPOSITORY="<registry>/<namespace>/sglang"
export REFERENCE_IMAGE="<registry>/<namespace>/<coding-image>:<tag>"
bash scripts/build-docker-image.sh coding-agent slime-rebuilt:coding-agent
```

将留存的 `context.tar.gz` 归档放在 `image-rebuild/materials/` 下。脚本提取归档中的 `coding/` 作为构建输入，并在 `image-rebuild/SHA256SUMS` 存在时校验归档。Coding Agent 以默认 HCU 镜像的依赖层为基础，打包归档中的源码和固定参考镜像中的训练源码。参考镜像优先使用本地缓存，缺失时拉取，并校验 image ID。

### 底座与依赖

本节两个目标都使用锁定的 `sf_b075` 底座，并在构建时从 SourceFind 下载 48 份 Python 发行文件，逐个校验 SHA-256。底座按固定 manifest digest 获取。脚本优先检查本地 Docker 缓存。冷缓存时，若已安装 Skopeo，脚本会通过 HTTPS 下载并导入临时归档。未安装 Skopeo 时由 Docker 直接拉取。

需要禁用构建层缓存时，在构建命令前加 `REBUILD_NO_CACHE=1`。若构建机能访问 SourceFind 但域名解析失败，可在命令前加 `SOURCEFIND_IP=<可信 DNS 返回的 IP>`。证书仍按 SourceFind 域名校验。

## 记录构建结果

需要禁用构建层缓存时，在构建命令前加 `REBUILD_NO_CACHE=1`。脚本在构建结束时打印镜像 ID 和目标平台。把完整日志和复建记录保存在受控目录。构建参数、下载地址和底座历史可能包含内部信息。对外分发前检查日志、`docker image inspect`、`docker history --no-trunc` 以及导出镜像的各层内容。

当前固定的 DTK 底座历史包含内部服务地址，AICC 编译器的 `clang-22 --version` 也会显示其构建时使用的源码地址。构建日志仅打印 Clang 版本号。对外发布镜像前需更换经过脱敏的上游制品并重新验证。
