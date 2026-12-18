#!/usr/bin/env bash
# Keep the Slime v0.4.0 launch command available on this branch.
set -euo pipefail
here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
export USE_EXISTING_RAY="${USE_EXISTING_RAY:-1}"
exec bash "${here}/../hcu_example/run_glm53_flash_multinode.sh" "$@"
