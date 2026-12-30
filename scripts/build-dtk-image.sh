#!/usr/bin/env bash
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

repo_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
hcu_tag=${HCU_IMAGE_TAG:-slime-hcu:dtk2610-ubuntu22.04-torch2.13.0-py3.12-sglang0.5.22}
target=${1:-hcu}
context="$repo_root/docker/coding-rl"

case "$target" in
    hcu|multi-agent) default_tag=$hcu_tag ;;
    coding-rl) default_tag=slime-coding-rl:dtk2610-torch2.13-sglang0.5.22 ;;
    *) printf 'Unknown image target: %s\n' "$target" >&2; exit 2 ;;
esac
tag=${2:-$default_tag}
if [[ "$target" == coding-rl && "$tag" == "$hcu_tag" ]]; then
    echo 'Use separate HCU and Coding RL tags.' >&2
    exit 2
fi

recipe="$repo_root/docker/Dockerfile.dtk"
# Read only these two keys as data. Never execute a local configuration file.
config=${SLIME_DOCKER_CONFIG:-"$HOME/.config/slime-das/docker-build.env"}
if [[ -f "$config" ]]; then
    while IFS= read -r line || [[ -n "$line" ]]; do
        line=${line%$'\r'}
        case "$line" in
            ''|'#'*) continue ;;
            DTK_REPOSITORY=*) DTK_REPOSITORY=${DTK_REPOSITORY:-${line#*=}} ;;
            AICC_RESOURCE_SERVER_URL=*) AICC_RESOURCE_SERVER_URL=${AICC_RESOURCE_SERVER_URL:-${line#*=}} ;;
            *) echo 'Invalid docker-build.env entry. See docker/docker-build.env.example.' >&2; exit 2 ;;
        esac
    done < "$config"
elif [[ -n "${SLIME_DOCKER_CONFIG:-}" ]]; then
    echo 'SLIME_DOCKER_CONFIG must point to a readable file.' >&2
    exit 2
fi

# Pull the pinned DTK manifest once, or accept a local alias of that image.
digest=sha256:b0003af37845a7a2c2380136e762e85ef010633f2e8b0299109e8efc8fb30733
expected=sha256:80248e8cf48a56ec56c0cb790ecc52dbbb0a29621b10f83966d436c837740f5c
dtk=${DTK_IMAGE:-}
if [[ -z "$dtk" ]]; then
    if [[ ! ${DTK_REPOSITORY:-} =~ ^[a-z0-9._-]+(:[0-9]+)?(/[a-z0-9._-]+)+$ ]]; then
        echo 'Set DTK_REPOSITORY without tag or digest, or set DTK_IMAGE. See docker/docker-build.env.example.' >&2
        exit 2
    fi
    dtk="$DTK_REPOSITORY@$digest"
fi
if [[ ! ${AICC_RESOURCE_SERVER_URL:-} =~ ^https?://[a-zA-Z0-9._-]+(:[0-9]+)?(/[a-zA-Z0-9._/-]*)?$ ]]; then
    echo 'Set AICC_RESOURCE_SERVER_URL to the HTTP(S) toolchain root without credentials.' >&2
    exit 2
fi
if ! docker image inspect "$dtk" >/dev/null 2>&1; then
    if ! docker pull --platform linux/amd64 "$dtk" >/dev/null 2>&1; then
        echo 'DTK pull failed. Check the repository, registry access and Docker login.' >&2
        exit 1
    fi
fi
if [[ $(docker image inspect --format '{{.Id}}' "$dtk") != "$expected" ]]; then
    echo "Unexpected DTK image. Expected $expected." >&2
    exit 1
fi
if [[ "$tag" == "$dtk" || ( "$target" == coding-rl && "$hcu_tag" == "$dtk" ) ]]; then
    echo 'Choose an output tag distinct from the base image.' >&2
    exit 2
fi

staging=$(mktemp -d "${TMPDIR:-/tmp}/slime-docker.XXXXXXXX")
trap 'rm -rf -- "$staging"' EXIT
inputs="$staging/docker/coding-rl"
mkdir -p "$inputs"
cp "$context/sglang-base.patch" "$inputs/"

args=(--pull=false --platform linux/amd64)
if [[ "${REBUILD_NO_CACHE:-0}" == 1 ]]; then args+=(--no-cache); fi
if [[ -n "${DOCKER_BUILD_NETWORK:-}" ]]; then args+=(--network "$DOCKER_BUILD_NETWORK"); fi
for proxy_var in http_proxy https_proxy no_proxy HTTP_PROXY HTTPS_PROXY NO_PROXY; do
    if [[ -n "${!proxy_var:-}" ]]; then
        args+=(--build-arg "${proxy_var}=${!proxy_var}")
    fi
done

# Keep the registry out of FROM output. The legacy builder accepts a local image ID.
base_args=(--build-arg "DTK_IMAGE=$expected")
toolchain=${AICC_RESOURCE_SERVER_URL%/}
# For direct HTTP, keep numeric server addresses out of installer logs and image history.
# A forward proxy resolves the host itself. HTTPS must retain the certificate hostname.
if [[ -z "${http_proxy:-}${HTTP_PROXY:-}" && "$toolchain" =~ ^http://([0-9]+\.[0-9]+\.[0-9]+\.[0-9]+)([:/].*)?$ ]]; then
    base_args+=(--add-host "slime-toolchain.invalid:${BASH_REMATCH[1]}")
    toolchain="http://slime-toolchain.invalid${BASH_REMATCH[2]}"
fi
base_args+=(--build-arg "AICC_RESOURCE_SERVER_URL=$toolchain")
if [[ -n "${SOURCEFIND_WHEEL_ROOT:-}" ]]; then
    base_args+=(--build-arg "SOURCEFIND_WHEEL_ROOT=$SOURCEFIND_WHEEL_ROOT")
fi
if [[ -n "${SOURCEFIND_INDEX_URL:-}" ]]; then
    base_args+=(--build-arg "SOURCEFIND_INDEX_URL=$SOURCEFIND_INDEX_URL")
fi

base_target=$target
base_tag=$tag
if [[ "$target" == coding-rl ]]; then
    base_target=hcu
    base_tag=$hcu_tag
fi

DOCKER_BUILDKIT=0 docker build "${args[@]}" "${base_args[@]}" \
    --target "$base_target" --tag "$base_tag" --file "$recipe" "$staging"
docker image inspect --format 'ID={{.Id}} OS={{.Os}} Arch={{.Architecture}}' "$base_tag"
if [[ "$target" != coding-rl ]]; then exit 0; fi

coding_args=("${args[@]}" --build-arg "HCU_IMAGE=$base_tag")
if [[ -n "${SGLANG_ROUTER_WHEEL_URL:-}" ]]; then
    coding_args+=(--build-arg "SGLANG_ROUTER_WHEEL_URL=$SGLANG_ROUTER_WHEEL_URL")
fi
mkdir -p "$staging/coding/docker/coding-rl"
cp "$context/sglang-top-p.patch" "$staging/coding/docker/coding-rl/"
DOCKER_BUILDKIT=0 docker build "${coding_args[@]}" --tag "$tag" \
    --file "$context/Dockerfile.coding-rl" "$staging/coding"
docker image inspect --format 'ID={{.Id}} OS={{.Os}} Arch={{.Architecture}}' "$tag"
