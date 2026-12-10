#!/usr/bin/env python3
"""Create a smaller GLM-5.3 Flash HF checkpoint for functional testing.

The first N original layers are retained; this is not a distilled model.
Safetensor shards are read and written one at a time on CPU.
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
from collections import defaultdict
from pathlib import Path

from safetensors import safe_open
from safetensors.torch import save_file

LAYER_NAME = re.compile(r"^(?:model\.)?(?:language_model\.)?(?:model\.)?layers\.(\d+)\.")
MTP_NAME = re.compile(r"(?:^|\.)mtp(?:\.|$)")
AUX_SUFFIXES = {".json", ".py", ".txt", ".model", ".tiktoken", ".jinja", ".jinja2"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path, help="Original HF checkpoint directory")
    parser.add_argument("--output", required=True, type=Path, help="New directory; must not already exist")
    parser.add_argument("--layers", type=int, default=4, help="Number of initial text layers to retain")
    args = parser.parse_args()

    source = args.source.resolve(strict=True)
    output = args.output.resolve()
    if not source.is_dir():
        raise SystemExit(f"Source is not a directory: {source}")
    if output.exists():
        raise SystemExit(f"Output already exists: {output}")
    if output == source or source in output.parents or output in source.parents:
        raise SystemExit("Source and output must be separate directories, neither inside the other.")
    if args.layers < 1:
        raise SystemExit("--layers must be positive")

    config_path = source / "config.json"
    index_path = source / "model.safetensors.index.json"
    if not config_path.is_file() or not index_path.is_file():
        raise SystemExit("Expected config.json and model.safetensors.index.json in source.")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if config.get("model_type") != "glm5_next":
        raise SystemExit(f"Expected model_type=glm5_next, got {config.get('model_type')!r}")
    text = config.get("text_config", config)
    old_layers = int(text["num_hidden_layers"])
    dense_layers = int(text["first_k_dense_replace"])
    if args.layers >= old_layers:
        raise SystemExit(f"--layers must be less than source layer count {old_layers}")
    if args.layers <= dense_layers:
        raise SystemExit(f"Choose more than {dense_layers} layers to include an MoE layer.")

    linear = text.get("linear_attn_config")
    if not isinstance(linear, dict):
        raise SystemExit("Missing linear_attn_config in the source config.")
    for key in ("kda_layers", "full_attn_layers"):
        if key not in linear or not isinstance(linear[key], list):
            raise SystemExit(f"Missing linear_attn_config.{key}")
    linear["kda_layers"] = [i for i in linear["kda_layers"] if 0 <= i < args.layers]
    linear["full_attn_layers"] = [i for i in linear["full_attn_layers"] if 0 <= i < args.layers]
    covered = sorted(linear["kda_layers"] + linear["full_attn_layers"])
    if covered != list(range(args.layers)):
        raise SystemExit("KDA and full-attention layer lists do not cover the selected layers exactly.")
    if not linear["kda_layers"] or not linear["full_attn_layers"]:
        raise SystemExit("Selected layers must include both KDA and sparse MLA for this smoke test.")

    for key in ("layer_types", "mlp_layer_types", "indexer_types"):
        if key in text:
            value = text[key]
            if not isinstance(value, list) or len(value) < old_layers:
                raise SystemExit(f"Unexpected source text_config.{key} length.")
            text[key] = value[: args.layers]
    text["num_hidden_layers"] = args.layers
    if "num_nextn_predict_layers" in text:
        text["num_nextn_predict_layers"] = 0

    # Preserve FP8 settings, but drop exclusions for removed text layers.
    # Generic exclusions and vision entries remain unchanged.
    for owner in (config, text):
        quant = owner.get("quantization_config")
        if not isinstance(quant, dict) or "modules_to_not_convert" not in quant:
            continue
        excluded = quant["modules_to_not_convert"]
        if not isinstance(excluded, list) or not all(isinstance(name, str) for name in excluded):
            raise SystemExit("Unexpected quantization_config.modules_to_not_convert.")
        quant["modules_to_not_convert"] = [
            name
            for name in excluded
            if not MTP_NAME.search(name)
            and not ((match := LAYER_NAME.match(name)) and int(match.group(1)) >= args.layers)
        ]


    index = json.loads(index_path.read_text(encoding="utf-8"))
    weight_map = index.get("weight_map")
    if not isinstance(weight_map, dict) or not weight_map:
        raise SystemExit("Invalid or empty safetensors weight_map.")
    keep_by_shard: dict[str, list[str]] = defaultdict(list)
    found_layers: set[int] = set()
    for name, shard in weight_map.items():
        match = LAYER_NAME.match(name)
        if match:
            layer = int(match.group(1))
            if layer >= args.layers:
                continue
            found_layers.add(layer)
        elif MTP_NAME.search(name):
            continue
        if not isinstance(shard, str) or Path(shard).name != shard:
            raise SystemExit(f"Unsupported shard path in index: {shard!r}")
        keep_by_shard[shard].append(name)
    if found_layers != set(range(args.layers)):
        raise SystemExit(f"Could not identify all requested text layers in checkpoint: {sorted(found_layers)}")

    missing = [name for name in keep_by_shard if not (source / name).is_file()]
    if missing:
        raise SystemExit(f"Missing source shards: {missing[:5]}")

    output.mkdir(parents=True, exist_ok=False)
    for item in source.iterdir():
        if item.is_file() and item.name not in {"config.json", "model.safetensors.index.json"}:
            if item.suffix.lower() in AUX_SUFFIXES:
                shutil.copy2(item, output / item.name)

    (output / "config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    result_map = {}
    total_size = 0
    total_parameters = 0
    for shard, names in sorted(keep_by_shard.items()):
        print(f"Writing {shard}: {len(names)} tensors", flush=True)
        with safe_open(source / shard, framework="pt", device="cpu") as opened:
            tensors = {name: opened.get_tensor(name) for name in names}
            total_size += sum(t.numel() * t.element_size() for t in tensors.values())
            total_parameters += sum(t.numel() for t in tensors.values())
            save_file(tensors, output / shard, metadata={"format": "pt"})
            del tensors
        result_map.update({name: shard for name in names})

    metadata = dict(index.get("metadata") or {})
    metadata["total_size"] = total_size
    if "total_parameters" in metadata:
        metadata["total_parameters"] = total_parameters
    (output / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": metadata, "weight_map": result_map}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"Done: {output} ({args.layers} layers; {total_size / 2**30:.2f} GiB tensor data)")
    print("This sliced checkpoint is for functional testing, not model quality evaluation.")


if __name__ == "__main__":
    main()
