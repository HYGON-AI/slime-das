#!/usr/bin/env bash
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
# Exercise the legacy Docker CLI contract without touching a daemon.
set -euo pipefail
cd "$(dirname "$0")/.."
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
export HOME=$work
unset DTK_IMAGE DTK_REPOSITORY AICC_RESOURCE_SERVER_URL SLIME_DOCKER_CONFIG HCU_IMAGE_TAG
unset SOURCEFIND_WHEEL_ROOT SOURCEFIND_INDEX_URL SGLANG_ROUTER_WHEEL_URL REBUILD_NO_CACHE DOCKER_BUILD_NETWORK
unset http_proxy https_proxy no_proxy HTTP_PROXY HTTPS_PROXY NO_PROXY
unset BASE_REPOSITORY REFERENCE_IMAGE SOURCEFIND_MODE SOURCEFIND_IP
unset actual cold pull_status build_status
id=sha256:80248e8cf48a56ec56c0cb790ecc52dbbb0a29621b10f83966d436c837740f5c
digest=sha256:b0003af37845a7a2c2380136e762e85ef010633f2e8b0299109e8efc8fb30733
hcu=slime-hcu:dtk2610-ubuntu22.04-torch2.13.0-py3.12-sglang0.5.22
coding=slime-coding-rl:dtk2610-torch2.13-sglang0.5.22

# This is the Docker CLI inherited by the build scripts in child Bash processes.
docker() {
    echo "$*" >> "$work/trace"
    case "$DOCKER_FIXTURE" in
        dtk) dtk_docker "$@" ;;
        legacy) legacy_docker "$@" ;;
        *) return 42 ;;
    esac
}

dtk_docker() {
    case "$1 $2" in
        'image inspect')
            if [[ $3 == --format ]]; then echo "${actual:-$id}"; else [[ -z ${cold:-} ]]; fi ;;
        'pull --platform') echo "$4" >&2; return "${pull_status:-0}" ;;
        build\ *)
            [[ $DOCKER_BUILDKIT == 0 ]] || return 41
            find "${!#}" -type f -printf 'input %f\n' >> "$work/trace"
            return "${build_status:-0}" ;;
        *) return 42 ;;
    esac
}
export -f docker dtk_docker
export work id DOCKER_FIXTURE=dtk

run() {
    local expected=$1 rc=0
    shift
    : > "$work/trace"
    # A new Bash process preserves the real script's errexit and EXIT trap.
    bash scripts/build-docker-image.sh "$@" > "$work/output" 2>&1 || rc=$?
    if [[ $rc != "$expected" ]]; then
        echo "Expected status $expected, got $rc" >&2
        cat "$work/output" >&2
        exit 1
    fi
    if grep -q 'private.example' "$work/output"; then echo 'Leaked registry in logs'; exit 1; fi
}

run 2 coding-rl
test ! -s "$work/trace"
config=$HOME/.config/slime-das/docker-build.env
mkdir -p "$(dirname "$config")"
echo 'DTK_REPOSITORY=private.example:5000/team/dtk' > "$config"
run 2 coding-rl
test ! -s "$work/trace"
echo "BAD=\$(exit 8)" >> "$config"
run 2 coding-rl
test ! -s "$work/trace"

printf '# build settings\r\nDTK_REPOSITORY=private.example:5000/team/dtk\r\nAICC_RESOURCE_SERVER_URL=http://192.0.2.8:8080/' > "$config"
cold=1 run 0 coding-rl
grep -Fq "pull --platform linux/amd64 private.example:5000/team/dtk@$digest" "$work/trace"
grep -Fq "DTK_IMAGE=$id" "$work/trace"
grep -Fq -- '--add-host slime-toolchain.invalid:192.0.2.8' "$work/trace"
grep -Fq 'AICC_RESOURCE_SERVER_URL=http://slime-toolchain.invalid:8080' "$work/trace"
grep -Fq -- "--target hcu --tag $hcu" "$work/trace"
grep -Fq "HCU_IMAGE=$hcu --tag $coding" "$work/trace"
test "$(grep -c '^build ' "$work/trace")" = 2
test "$(grep '^input ' "$work/trace")" = $'input sglang-base.patch\ninput sglang-top-p.patch'

for target in '' multi-agent; do
    DTK_IMAGE=local:alias run 0 ${target:+"$target"}
    grep -Fq 'image inspect local:alias' "$work/trace"
    grep -Fq -- "--target ${target:-hcu} --tag $hcu" "$work/trace"
    test "$(grep -c '^build ' "$work/trace")" = 1
    test "$(grep '^input ' "$work/trace")" = 'input sglang-base.patch'
    if grep -q '^pull ' "$work/trace"; then exit 1; fi
done

DTK_IMAGE=local:alias AICC_RESOURCE_SERVER_URL=https://tools.example HCU_IMAGE_TAG=hcu:test \
    SOURCEFIND_INDEX_URL=https://mirror.example/simple/ SOURCEFIND_WHEEL_ROOT=https://mirror.example \
    SGLANG_ROUTER_WHEEL_URL=https://mirror.example/router.whl REBUILD_NO_CACHE=1 DOCKER_BUILD_NETWORK=host \
    run 0 coding-rl coding:test
grep -Fq 'AICC_RESOURCE_SERVER_URL=https://tools.example' "$work/trace"
grep -Fq 'SOURCEFIND_INDEX_URL=https://mirror.example/simple/' "$work/trace"
grep -Fq 'SOURCEFIND_WHEEL_ROOT=https://mirror.example' "$work/trace"
grep -Fq 'SGLANG_ROUTER_WHEEL_URL=https://mirror.example/router.whl' "$work/trace"
grep -Fq 'HCU_IMAGE=hcu:test' "$work/trace"
grep -Fq -- '--tag coding:test' "$work/trace"
test "$(grep -c -- '--no-cache --network host' "$work/trace")" = 2
if grep 'Dockerfile.coding-rl' "$work/trace" | grep -Eq 'DTK_IMAGE|AICC_RESOURCE_SERVER_URL'; then exit 1; fi

run 2 coding-rl "$hcu"
test ! -s "$work/trace"
cold=1 pull_status=1 run 1 coding-rl
if grep -q '^build ' "$work/trace"; then exit 1; fi
actual=wrong run 1 coding-rl
if grep -q '^build ' "$work/trace"; then exit 1; fi
build_status=9 run 9 coding-rl
test "$(grep -c '^build ' "$work/trace")" = 1
# A shared builder may also have the original SGLang registry configured.
BASE_REPOSITORY=legacy.example/team/sglang run 0 coding-rl
grep -Fq '/docker/Dockerfile.dtk ' "$work/trace"
grep -Fq '/docker/coding-rl/Dockerfile.coding-rl ' "$work/trace"
test "$(grep -c '^build ' "$work/trace")" = 2

# Check the original entry point with its two-file HCU context and a small
# coding-agent archive. Avoid reading any real site config or image material.
legacy=$work/legacy
mkdir -p "$legacy/scripts" "$legacy/image-rebuild/materials" "$work/coding"
cp scripts/build-docker-image.sh "$legacy/scripts/"
cp Dockerfile "$legacy/"
touch "$work/coding/test-input"
tar -czf "$legacy/image-rebuild/materials/context.tar.gz" -C "$work" coding
cd "$legacy"
export BASE_REPOSITORY=legacy.example/team/sglang
export REFERENCE_IMAGE=legacy.example/team/coding:stable
export SLIME_DOCKER_CONFIG=$work/missing
legacy_docker() {
    case "$1 ${2:-}" in
        'version ') ;;
        'image inspect')
            if [[ $3 == --format ]]; then
                if [[ $5 == "$REFERENCE_IMAGE" ]]; then
                    echo sha256:48dd92b7fc64e173ae01a63dafd49905eed9d85e03782078f98134aec384f854
                else
                    echo sha256:6cb0df6543fd2863e6097b0bd0546026cd3e8d9bb66bd066ed82311d3af7be29
                fi
            fi ;;
        build\ *)
            [[ $DOCKER_BUILDKIT == 0 ]] || return 41
            if [[ ${!#} == - ]]; then
                cmp - Dockerfile
            else
                test -f "${!#}/coding/test-input"
            fi ;;
        *) return 42 ;;
    esac
}
export -f legacy_docker
export DOCKER_FIXTURE=legacy
for target in '' hcu multi-agent; do
    run 0 ${target:+"$target"}
    grep -Fq -- "--target ${target:-hcu} --tag slime-hcu:dtk2610-ubuntu22.04-torch2.11.0-py3.12 -" "$work/trace"
    grep -Fq "BASE_IMAGE=$BASE_REPOSITORY@sha256:" "$work/trace"
    test "$(grep -c '^build ' "$work/trace")" = 1
done
run 0 coding-agent custom:archive
grep -Fq -- "--target coding-agent --tag custom:archive" "$work/trace"
grep -Fq -- "--build-arg REFERENCE_IMAGE=$REFERENCE_IMAGE" "$work/trace"
REFERENCE_IMAGE='' run 1 coding-agent
test ! -s "$work/trace"
echo 'Docker build configuration checks passed.'
