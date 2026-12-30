# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Validate training inputs, prepare the Ray job, and verify optimizer progress."""

import argparse
import json
import math
import os
import re
import sys
from collections import Counter
from pathlib import Path

STEP = re.compile(r"\bstep (\d+):\s*\{")
FIELD = re.compile(r"""['"]train/(step|global_batch_size|grad_norm)['"]:\s*([^,}\s]+)""")
BATCH_SIZE = 64

# Forward HCU settings from common_env.sh explicitly. Do not pin workers to the
# submitting node's devices or copy unrelated credentials from its environment.
HCU_ENV = """
    PYTHONPATH SLIME_ROOT HCU_SLIME_MEGATRON_ADAPTER HCU_MEGATRON_ROOT
    HCU_MEGATRON_BRIDGE_ROOT MEGATRON_DIR MEGATRON_LM_ROOT MEGATRON_BRIDGE_ROOT
    RAY_EXPERIMENTAL_NOSET_HIP_VISIBLE_DEVICES USE_HCU_CUSTOM_ALLREDUCE
    HSA_FORCE_FINE_GRAIN_PCIE GPU_MAX_HW_QUEUES HIP_KERNEL_BATCH_CEILING
    HSA_KERNARG_POOL_SIZE ROC_AQL_QUEUE_SIZE GLIBC_TUNABLES HIP_H2D_DISABLE_COPY_BUFFER
    HIP_D2H_DISABLE_COPY_BUFFER HIP_H2D_DIRECT_COPY_THRESHOLD HIP_H2D_HSAAPI_COPY_THRESHOLD
    HIP_D2H_DIRECT_COPY_THRESHOLD HIP_D2H_HSAAPI_COPY_THRESHOLD NCCL_ALGO NCCL_TOPO_FILE
    NCCL_MAX_NCHANNELS NCCL_MIN_NCHANNELS RCCL_SDMA_COPY_ENABLE ALLREDUCE_STREAM_WITH_COMPUTE
    SGLANG_ROOT SGLANG_USE_CAUSAL_CONV1D SGLANG_ENABLE_JIT_DEEPGEMM SGLANG_KVALLOC_KERNEL
    SGLANG_PLUGINS SGLANG_SKIP_SGL_KERNEL_VERSION_CHECK SGLANG_KV_LAYOUT_HCU_FA
    SGLANG_CHUNKED_PREFIX_CACHE_THRESHOLD SGLANG_SET_CPU_AFFINITY SGLANG_ENABLE_SPEC_V2
    SGLANG_CREATE_EXTEND_AFTER_DECODE_SPEC_INFO SGLANG_ASSIGN_EXTEND_CACHE_LOCS
    SGLANG_ASSIGN_REQ_TO_TOKEN_POOL SGLANG_GET_LAST_LOC SGLANG_CREATE_FLASHMLA_KV_INDICES_TRITON
    SGLANG_CREATE_CHUNKED_PREFIX_CACHE_KV_INDICES SGLANG_DISABLE_TP_MEMORY_INBALANCE_CHECK
    SGLANG_ENABLE_TP_MEMORY_INBALANCE_CHECK
""".split()


def read_object(path):
    obj = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(obj, dict):
        raise ValueError(f"{path} must contain a JSON object")
    return obj


def check_data(checkpoint: Path, prompts: Path) -> None:
    """Check the model shards and the balanced Codex/Claude Code dataset used by run.sh."""
    index = read_object(checkpoint / "model.safetensors.index.json")
    shards = set(index["weight_map"].values())
    for name in [*shards, "config.json", "tokenizer.json", "tokenizer_config.json"]:
        if not (checkpoint / name).stat().st_size:
            raise ValueError(f"Empty model file: {name}")
    with prompts.open(encoding="utf-8") as stream:
        agents = Counter(json.loads(row)["metadata"]["agent"] for row in stream if row.strip())
    if not shards or set(agents.keys()) != {"codex", "claude_code"} or agents["codex"] <= 0 or agents["codex"] != agents["claude_code"]:
        raise ValueError(f"Unexpected model/data: {len(shards)} shards, {agents}")
    print(f"{len(shards)} model shards, {sum(agents.values())} training rows")


def check_inputs(checkpoint, prompts):
    read_object(checkpoint / "config.json")
    cluster = read_object(Path(os.environ["SUNABAKO_CLUSTER"]))
    nodes = cluster.get("nodes")
    if not isinstance(nodes, list) or not nodes or not all(isinstance(node, dict) for node in nodes):
        raise ValueError("SUNABAKO_CLUSTER must contain a nonempty list of node objects")
    images = read_object(Path(os.environ["SUNABAKO_IMAGES"]))
    used = set()
    with prompts.open(encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, 1):
            if not line.strip():
                continue
            metadata = json.loads(line)["metadata"]
            image = metadata["image"]
            info = images.get(image)
            if not isinstance(info, dict):
                raise ValueError(f"{prompts}:{line_no}: missing image {image!r} in SUNABAKO_IMAGES")
            # Only the sandbox machines need access to the extracted rootfs.
            if not Path(info.get("rootfs", "")).is_absolute():
                raise ValueError(f"{image}: rootfs must be an absolute path on the sandbox nodes")
            if metadata.get("workdir") and metadata["workdir"] != info.get("workdir", "/testbed"):
                raise ValueError(f"{image}: workdir differs between the dataset and SUNABAKO_IMAGES")
            used.add(image)
    if not used:
        raise ValueError(f"No tasks found in {prompts}")
    print(f"Checked {len(used)} image mappings for {len(nodes)} sandbox nodes.")


def prepare_job(runtime_env, checkpoint, prompts):
    check_inputs(checkpoint, prompts)
    job = read_object(runtime_env)
    job["env_vars"].update({key: os.environ[key] for key in HCU_ENV if key in os.environ})
    # Reuse the upstream private file and its cleanup trap.
    runtime_env.write_text(json.dumps(job), encoding="utf-8")


def check_updates(path: Path, steps: int, batch_size: int = BATCH_SIZE) -> None:
    completed = {}
    with path.open(encoding="utf-8", errors="replace") as stream:
        for line in stream:
            if "train/step" not in line or "train/grad_norm" not in line:
                continue
            match = STEP.search(line)
            if not match:
                continue
            step = int(match[1])
            fields = dict(FIELD.findall(line[match.end():]))
            try:
                logged_step = int(fields["step"])
                batch = int(fields["global_batch_size"])
                norm = float(fields["grad_norm"])
            except (KeyError, ValueError) as exc:
                raise ValueError(f"Incomplete actor metrics at step {step}") from exc
            if logged_step != step or batch != batch_size or not math.isfinite(norm):
                raise ValueError(f"Invalid optimizer metrics at step {step}: {fields}")
            if step in completed and completed[step] != norm:
                raise ValueError(f"Conflicting metrics for step {step}")
            completed[step] = norm

    expected = set(range(steps))
    if steps <= 0 or completed.keys() != expected:
        raise ValueError(
            f"Expected actor steps 0..{steps - 1}, missing {sorted(expected - completed.keys())}, "
            f"unexpected {sorted(completed.keys() - expected)}"
        )
    print(f"Verified {steps} updates ({steps * batch_size} trajectories) from actor metrics")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    data = commands.add_parser("check-data")
    prepare = commands.add_parser("prepare")
    prepare.add_argument("runtime_env", type=Path)
    for command in (data, prepare):
        command.add_argument("checkpoint", type=Path)
        command.add_argument("prompts", type=Path)
    updates = commands.add_parser("check-updates")
    updates.add_argument("log", type=Path)
    updates.add_argument("steps", type=int)
    updates.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    args = parser.parse_args()

    try:
        if args.command == "check-data":
            check_data(args.checkpoint, args.prompts)
        elif args.command == "prepare":
            prepare_job(args.runtime_env, args.checkpoint, args.prompts)
        else:
            check_updates(args.log, args.steps, args.batch_size)
    except (OSError, ValueError, KeyError, TypeError) as error:
        sys.exit(f"Coding Agent {args.command} failed: {error}")


if __name__ == "__main__":
    main()
