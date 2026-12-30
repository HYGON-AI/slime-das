# HCU 镜像构建

在能访问底座镜像仓库和 SourceFind 的 Linux amd64 主机上，从仓库根目录运行构建脚本。脚本使用 Docker 内置构建器。请将 BASE_REPOSITORY 设为托管指定 sf_b075 底座的镜像仓库路径，不含标签或摘要。构建脚本按摘要获取镜像并校验镜像 ID。

## 构建默认 HCU 镜像

```bash
export BASE_REPOSITORY="<registry>/<namespace>/sglang"
bash scripts/build-docker-image.sh
```

默认构建 [Dockerfile](../../Dockerfile) 的 `hcu` 目标，生成 `slime-hcu:dtk2610-ubuntu22.04-torch2.11.0-py3.12`。标签对应 DTK 26.10、Ubuntu 22.04、PyTorch 2.11.0 和 Python 3.12。镜像包含 Multi-Agent RL 所需的依赖，容器默认进入 `/workspace`，从其子目录 `/workspace/slime-das` 加载 Slime、DAS Megatron-LM 和 DAS Megatron-Bridge 源码。 [单机 8 卡运行流程](../../examples/multi_agent/README.md)

默认目标使用空 Docker 构建上下文，构建只需根目录的 `Dockerfile` 和 `scripts/build-docker-image.sh`。需要自定义标签时，运行 `bash scripts/build-docker-image.sh hcu <镜像标签>`。已有命令中的 `multi-agent` 也可作为 `hcu` 的兼容目标。

## 构建 Coding Agent 镜像

```bash
export REFERENCE_IMAGE="<registry>/<namespace>/<coding-image>:<tag>"
bash scripts/build-docker-image.sh coding-agent slime-rebuilt:coding-agent
```

将留存的 `context.tar.gz` 归档放在 `image-rebuild/materials/` 下。脚本提取归档中的 `coding/` 作为构建输入，并在 `image-rebuild/SHA256SUMS` 存在时校验归档。Coding Agent 以默认 HCU 镜像的依赖层为基础，打包归档中的源码和固定参考镜像中的训练源码。参考镜像优先使用本地缓存，缺失时拉取，并校验 image ID。

## 底座与依赖

两个目标都使用锁定的 `sf_b075` 底座，并在构建时从 SourceFind 下载 48 份 Python 发行文件，逐个校验 SHA-256。底座按固定 manifest digest 获取。脚本优先检查本地 Docker 缓存。冷缓存时，若已安装 Skopeo，脚本会通过 HTTPS 下载并导入临时归档。未安装 Skopeo 时由 Docker 直接拉取。

需要禁用构建层缓存时，在构建命令前加 `REBUILD_NO_CACHE=1`。若构建机能访问 SourceFind 但域名解析失败，可在命令前加 `SOURCEFIND_IP=<可信 DNS 返回的 IP>`。证书仍按 SourceFind 域名校验。

## 记录构建结果

脚本在构建结束时打印镜像 ID、仓库摘要和目标平台。复建时保存完整日志，并在本地 `构建材料清单.md` 中记录构建机器、完整命令、输入、底座来源、镜像 ID 和实际验收范围。
