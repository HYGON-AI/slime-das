# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Prepare the 128 MiMo tasks used by the HCU sandbox services."""

import argparse
import hashlib
import json
import runpy
import tempfile
from pathlib import Path

SLIME_EXAMPLE = Path(__file__).resolve().parents[3] / "3rdparty/slime/examples/coding_agent_rl"
TASKS = Path(__file__).with_name("mimo-128.txt")
# XiaomiMiMo/MiMo-V2.6-RL-oss, revision e8e81e4945270b6212204bad99de1e598f7fb077
INPUTS = {
    "code.parquet": "3a5310751054dad1ac58cbf407c9234c1bf7775af5f3cc9be57474b39bd2a93b",
    "image-mapping.jsonl": "661c3c51b02682b6ef77e9f3b27fa1b813f799bf345b6621a8a56d5581f45440",
}
DEFAULT_PATH = "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"


def ensure_default_path(path):
    """Keep the image's PATH precedence while appending missing standard system directories."""
    entries = [entry for entry in (path or "").split(":") if entry]
    for entry in DEFAULT_PATH.split(":"):
        if entry not in entries:
            entries.append(entry)
    return ":".join(entries)


def pin_images(rows, bundles, pins):
    """Resolve each upstream tag to a pinned manifest and the path inside the sandbox."""
    images = {}
    for row in rows:
        task, meta = row["label"], row["metadata"]
        tag = meta["image"]
        bundle = bundles[tag]
        layout = Path(bundle["rootfs"])
        index = json.loads((layout / "index.json").read_bytes())
        manifest, = index["manifests"]
        digest = pins[task]
        if layout.name != task or manifest["digest"] != digest or bundle["workdir"] != meta["workdir"]:
            raise ValueError(f"OCI bundle differs from the pinned task {task} at {layout}")
        pin = tag.rsplit(":", 1)[0] + "@" + digest
        env = {**bundle["env"], "CI": "true"}
        env["PATH"] = ensure_default_path(env.get("PATH"))
        images[task] = (pin, {
            "rootfs": f"/task/rootfs/{task}",
            "workdir": meta["workdir"],
            "env": env,
        })
        meta["image"] = pin
    if len(images) != len(pins) or len(rows) != 2 * len(pins):
        raise ValueError("Expected two agent rows and one distinct OCI image per task")
    # Keep the published mapping order independent of the Parquet rows and download order.
    return dict(images[task] for task in pins)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path, help="Contains data/code.parquet and data/image-mapping.jsonl")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    root = args.root.resolve()
    for name, expected in INPUTS.items():
        path = root / "data" / name
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise SystemExit(f"Wrong dataset revision or incomplete download: {path}")
    pins = dict(line.split() for line in TASKS.read_text().splitlines() if line)
    if len(pins) != 128 or len(set(pins.values())) != 128:
        raise SystemExit(f"Invalid task list: {TASKS}")

    convert = runpy.run_path(str(SLIME_EXAMPLE / "prepare_mimo.py"))["convert"]
    prepare = runpy.run_path(str(SLIME_EXAMPLE / "prepare_sunabako_images.py"))["prepare"]
    rows = convert(root / "data", list(pins), ["codex", "claude_code"])
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        stage = Path(tmp)
        tagged = stage / "tagged.jsonl"
        tagged.write_text("".join(json.dumps(row) + "\n" for row in rows))
        bundles = prepare(tagged, root / "oci", workers=args.workers, image_format="oci")
        images = pin_images(rows, bundles, pins)
        # Keep the reusable OCI cache on interruption. Never overwrite a different dataset.
        outputs = {
            "images.json": json.dumps(images, indent=2) + "\n",
            "train-mixed.jsonl": "".join(json.dumps(row) + "\n" for row in rows),
        }
        for name, content in outputs.items():
            if (root / name).exists() and (root / name).read_text() != content:
                raise SystemExit(f"Refusing to overwrite {root / name}. Choose a new --root.")
            (stage / name).write_text(content)
        for name in outputs:
            if not (root / name).exists():
                (root / name).hardlink_to(stage / name)
    print(f"Prepared {len(pins)} tasks, {len(rows)} rows, {len(images)} OCI images in {root}")


if __name__ == "__main__":
    main()
