# shellcheck shell=bash
# Shared by the GLM-5.3 Flash driver and rollout actor environments.
BRIDGE_ROOT="${BRIDGE_ROOT:-$(dirname -- "${SLIME_ROOT}")/Megatron-bridge-das}"
if [[ -d "${BRIDGE_ROOT}/3rdparty/Megatron-LM/megatron" ]]; then
  bridge_default="${BRIDGE_ROOT}"
else
  bridge_default="${BRIDGE_ROOT}/3rdparty/Megatron-Bridge"
fi
MEGATRON_BRIDGE_ROOT="${MEGATRON_BRIDGE_ROOT:-${bridge_default}}"
MEGATRON_LM_ROOT="${GLM53_MEGATRON_LM_ROOT:-${MEGATRON_LM_ROOT:-${MEGATRON_BRIDGE_ROOT}/3rdparty/Megatron-LM}}"
[[ -d "${MEGATRON_LM_ROOT}/megatron" ]] || { echo "Invalid Megatron-LM checkout: ${MEGATRON_LM_ROOT}" >&2; exit 2; }
[[ -d "${MEGATRON_BRIDGE_ROOT}/src" ]] || { echo "Invalid Megatron-Bridge checkout: ${MEGATRON_BRIDGE_ROOT}" >&2; exit 2; }
export PYTHONPATH="${SLIME_ROOT}:${BRIDGE_ROOT}:${BRIDGE_ROOT}/hcu_megatron_bridge/src:${MEGATRON_BRIDGE_ROOT}/src:${MEGATRON_LM_ROOT}${SGLANG_ROOT:+:${SGLANG_ROOT}/python}${PYTHONPATH:+:${PYTHONPATH}}"
