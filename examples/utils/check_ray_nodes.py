"""Verify the Slime-DAS source and Python dependencies on every live Ray node."""

import argparse
import importlib
import json
import os
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from runpy import run_path


def inspect_node(root):
    source = run_path(str(root / "tools/prepare_slime.py"))
    fingerprint = source["prepare"]("check")
    git = source["git"]
    components = {
        "slime": root / "3rdparty/slime",
        "slime_plugins": root / "3rdparty/slime",
        "hcu_slime": root,
        "megatron.core": Path(os.environ["MEGATRON_LM_ROOT"]),
        "megatron.bridge": Path(os.environ["MEGATRON_BRIDGE_ROOT"]) / "src",
        "hcu_megatron": Path(os.environ["HCU_MEGATRON_ROOT"]),
        "hcu_megatron_bridge": Path(os.environ["HCU_MEGATRON_BRIDGE_ROOT"]),
        "sglang": Path(os.environ["SGLANG_ROOT"]) / "python" if os.getenv("SGLANG_ROOT") else None,
    }
    modules = {}
    for name, directory in components.items():
        module = importlib.import_module(name)
        origin = getattr(module, "__file__", None)
        path = Path(origin or next(iter(module.__path__))).resolve()
        if directory and not path.is_relative_to(directory.resolve()):
            raise RuntimeError(f"{name} loaded from {path}; expected a module under {directory}")
        modules[name] = {"path": str(path), "version": getattr(module, "__version__", None)}
    if components["sglang"] is None:
        try:
            modules["sglang"]["version"] = version("sglang")
        except PackageNotFoundError:
            pass

    import torch

    checkouts = {"slime-das": git(root, "rev-parse", "HEAD").decode().strip()}
    for key in ("HCU_MEGATRON_ROOT", "MEGATRON_LM_ROOT", "HCU_MEGATRON_BRIDGE_ROOT", "MEGATRON_BRIDGE_ROOT", "SGLANG_ROOT"):
        if os.getenv(key) and (Path(os.environ[key]) / ".git").exists():
            directory = Path(os.environ[key]).resolve()
            # Mounted submodules may belong to the host user. Trust only this checkout for this read.
            checkouts[key] = git(directory, "-c", f"safe.directory={directory}", "rev-parse", "HEAD").decode().strip()
    return {
        "slime_overrides": fingerprint,
        "checkouts": checkouts,
        "modules": modules,
        "torch": str(torch.__version__),
        "hip": torch.version.hip,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--address", required=True, help="Ray head address, for example 192.0.2.1:63792")
    parser.add_argument("--expect-nodes", type=int, default=1, help="Minimum number of live Ray nodes")
    parser.add_argument("--timeout", type=float, default=120, help="Seconds to wait for the node probes")
    args = parser.parse_args()

    import ray
    from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy

    root = Path(os.environ["SLIME_ROOT"]).resolve()
    ray.init(address=args.address, logging_level="ERROR")
    try:
        nodes = [node for node in ray.nodes() if node["Alive"]]
        if len(nodes) < args.expect_nodes:
            parser.exit(1, f"Expected at least {args.expect_nodes} Ray nodes, found {len(nodes)}\n")
        probe = ray.remote(num_cpus=0)(inspect_node)
        reports = ray.get(
            [
                probe.options(scheduling_strategy=NodeAffinitySchedulingStrategy(node["NodeID"], soft=False)).remote(root)
                for node in nodes
            ],
            timeout=args.timeout,
        )
        for node, report in zip(nodes, reports):
            print(json.dumps({"node": node["NodeManagerAddress"], "gpu": node["Resources"].get("GPU", 0), **report}))
        if any(report != reports[0] for report in reports[1:]):
            parser.exit(1, "The Ray nodes loaded different Slime-DAS environments. Compare the node reports above.\n")
    finally:
        ray.shutdown()


if __name__ == "__main__":
    main()
