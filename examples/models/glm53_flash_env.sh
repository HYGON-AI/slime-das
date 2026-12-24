#!/usr/bin/env bash
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

GLM53_SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export SLIME_ROOT="${SLIME_ROOT:-$(cd -- "${GLM53_SCRIPT_DIR}/../.." && pwd)}"
export HCU_MEGATRON_BRIDGE_ROOT="${BRIDGE_ROOT:-${HCU_MEGATRON_BRIDGE_ROOT:-${SLIME_ROOT}/3rdparty/Megatron-bridge-das}}"
if [[ -d "${HCU_MEGATRON_BRIDGE_ROOT}/src/megatron/bridge" ]]; then
  bridge_default="${HCU_MEGATRON_BRIDGE_ROOT}"
else
  bridge_default="${HCU_MEGATRON_BRIDGE_ROOT}/3rdparty/Megatron-Bridge"
fi
export MEGATRON_BRIDGE_ROOT="${MEGATRON_BRIDGE_ROOT:-${bridge_default}}"
lm_default="${HCU_MEGATRON_ROOT:-${SLIME_ROOT}/3rdparty/Megatron-LM-das}/3rdparty/Megatron-LM"
if [[ -n "${BRIDGE_ROOT:-}" && -z "${HCU_MEGATRON_ROOT:-}" && -d "${MEGATRON_BRIDGE_ROOT}/3rdparty/Megatron-LM/megatron" ]]; then
  lm_default="${MEGATRON_BRIDGE_ROOT}/3rdparty/Megatron-LM"
fi
export MEGATRON_LM_ROOT="${GLM53_MEGATRON_LM_ROOT:-${MEGATRON_LM_ROOT:-${lm_default}}}"
[[ -d "${MEGATRON_BRIDGE_ROOT}/src/megatron/bridge" ]] || { echo "Invalid MEGATRON_BRIDGE_ROOT: ${MEGATRON_BRIDGE_ROOT}" >&2; return 2; }
[[ -d "${MEGATRON_LM_ROOT}/megatron" ]] || { echo "Invalid MEGATRON_LM_ROOT: ${MEGATRON_LM_ROOT}" >&2; return 2; }
export HCU_SLIME_MEGATRON_ADAPTER="${HCU_SLIME_MEGATRON_ADAPTER:-bridge}"
export TMPDIR="${TMPDIR:-${XDG_CACHE_HOME:-${SLIME_ROOT}/.cache}/tmp}"
source "${GLM53_SCRIPT_DIR}/../utils/common_env.sh" || return $?

# Some Megatron-LM checkouts also ship a megatron.bridge package.
export PYTHONPATH="${MEGATRON_BRIDGE_ROOT}/src:${MEGATRON_LM_ROOT}:${PYTHONPATH}"
