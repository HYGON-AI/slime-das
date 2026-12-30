#!/usr/bin/env bash
set -euo pipefail

repo_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
target=${1:-hcu}
# Existing BASE_REPOSITORY users keep the SGLang image and its original tags.
# Coding RL always builds its own DTK runtime, even on a shared build host.
if [[ "$target" == coding-rl ]] ||
   [[ ( "$target" == hcu || "$target" == multi-agent ) && -z "${BASE_REPOSITORY:-}" ]]; then
    exec bash "$repo_root/scripts/build-dtk-image.sh" "$@"
fi

case "$target" in
    hcu|multi-agent) default_tag=slime-hcu:dtk2610-ubuntu22.04-torch2.11.0-py3.12 ;;
    coding-agent) default_tag=slime-rebuilt:coding-agent ;;
    *) printf 'Unknown image target: %s\n' "$target" >&2; exit 2 ;;
esac
tag=${2:-$default_tag}
if [[ "${SOURCEFIND_MODE:-online}" != online ]]; then
    printf 'This recipe downloads its locked inputs online.\n' >&2
    exit 2
fi
sourcefind_hosts=()
if [[ -n "${SOURCEFIND_IP:-}" ]]; then
    sourcefind_hosts+=(--add-host "pypi.sourcefind.cn:$SOURCEFIND_IP")
fi
dockerfile="$repo_root/Dockerfile"

base_repository=${BASE_REPOSITORY:?Set BASE_REPOSITORY to the pinned SGLang image repository without tag or digest}
base_digest="$base_repository@sha256:4f47b49c0717f131c5b2cdbeece626e1e043607d01f6e9862d8eaabd8579a1d6"
base=$base_digest
base_archive_tag="$base_repository:0.5.18-ubuntu22.04-dtk2610-py3.12-sf_b075-20261102-1700"
reference=${REFERENCE_IMAGE:-}
if [[ "$target" == coding-agent ]]; then
    : "${REFERENCE_IMAGE:?Set REFERENCE_IMAGE to the pinned coding image}"
fi
base_id=sha256:6cb0df6543fd2863e6097b0bd0546026cd3e8d9bb66bd066ed82311d3af7be29
reference_id=sha256:48dd92b7fc64e173ae01a63dafd49905eed9d85e03782078f98134aec384f854

verify_material() {
    local archive=$1
    if [[ ! -f "$archive" ]]; then
        printf 'Required archive is missing: %s\n' "$archive" >&2
        exit 1
    fi
    if [[ -f SHA256SUMS ]]; then
        awk -v archive="$archive" '$2 == archive' SHA256SUMS | sha256sum -c -
    fi
}

check_image() {
    local image=$1 expected=$2 actual
    actual=$(docker image inspect --format '{{.Id}}' "$image")
    if [[ "$actual" != "$expected" ]]; then
        printf 'Unexpected image ID for %s: %s (expected %s)\n' "$image" "$actual" "$expected" >&2
        exit 1
    fi
}

import_base_with_skopeo() (
    staging=$(mktemp -d "${TMPDIR:-/tmp}/slime-base.XXXXXXXX") || exit 1
    trap 'rm -rf -- "$staging"' EXIT
    # Use docker load so older Skopeo versions do not call Docker's API directly.
    skopeo --override-os linux --override-arch amd64 copy --src-tls-verify=true \
        "docker://$base_digest" "docker-archive:$staging/base.tar:$base_archive_tag" &&
        docker load -i "$staging/base.tar"
)

date -Is
hostname
docker version
if ! docker image inspect "$base" >/dev/null 2>&1; then
    base=$base_archive_tag
    if ! docker image inspect "$base" >/dev/null 2>&1; then
        if command -v skopeo >/dev/null 2>&1; then
            import_base_with_skopeo
        else
            docker pull --platform linux/amd64 "$base_digest"
            base=$base_digest
        fi
    fi
fi
check_image "$base" "$base_id"

build_args=(--pull=false --platform linux/amd64 --build-arg "BASE_IMAGE=$base"
    "${sourcefind_hosts[@]}" --target "$target" --tag "$tag")
if [[ "${REBUILD_NO_CACHE:-0}" == 1 ]]; then
    build_args+=(--no-cache)
fi

if [[ "$target" != coding-agent ]]; then
    set -x
    DOCKER_BUILDKIT=0 docker build "${build_args[@]}" - < "$dockerfile"
else
    cd -- "$repo_root/image-rebuild"
    verify_material materials/context.tar.gz
    if ! docker image inspect "$reference" >/dev/null 2>&1; then
        docker pull --platform linux/amd64 "$reference"
    fi
    check_image "$reference" "$reference_id"
    context=$(mktemp -d "${TMPDIR:-/tmp}/slime-coding-context.XXXXXXXX")
    trap 'rm -rf -- "$context"' EXIT
    tar -xzf materials/context.tar.gz -C "$context" coding
    set -x
    DOCKER_BUILDKIT=0 docker build "${build_args[@]}" --build-arg "REFERENCE_IMAGE=$reference" \
        --file "$dockerfile" "$context"
fi

docker image inspect --format 'ID={{.Id}} RepoDigests={{json .RepoDigests}} OS={{.Os}} Arch={{.Architecture}}' "$tag"
