# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Exercise both real launchers with a local Ray stand-in and no GPU dependencies."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

NUM_GPUS = 0
ROOT = Path(__file__).resolve().parents[1]
LAUNCHER = Path("examples/coding_agent_rl/run_qwen38_27b_fully_async.sh")
SLIME = Path("3rdparty/slime")

FAKE_RAY = """#!/usr/bin/env python
import json, os, sys
from pathlib import Path

args = sys.argv[1:]
assert args[:2] == ["job", "submit"]
runtime = Path(next(arg.split("=", 1)[1] for arg in args if arg.startswith("--runtime-env=")))
capture = {"driver": args[args.index("--") + 1:], "env": json.loads(runtime.read_text())["env_vars"]}
Path(os.environ["CAPTURE"]).write_text(json.dumps(capture))
sys.exit(int(os.environ.get("RAY_EXIT", 0)))
"""


@pytest.fixture
def launch(tmp_path):
    shutil.copytree(ROOT / LAUNCHER.parent, tmp_path / LAUNCHER.parent, ignore=shutil.ignore_patterns("site.env"))
    for rel in (SLIME / LAUNCHER, SLIME / "scripts/models/qwen3.5-27B.sh", Path("examples/utils/common_env.sh")):
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_text((ROOT / rel).read_text(), newline="\n")
    # common_env prepends system paths. Keep the fake ray ahead of any installed CLI.
    with (tmp_path / "examples/utils/common_env.sh").open("a", newline="\n") as f:
        f.write('\nexport PATH="$TEST_BIN:$PATH"\n')
    (tmp_path / "tools").mkdir()
    (tmp_path / "tools/prepare_slime.py").write_text("import sys\nassert sys.argv[1:] == ['check']\n")
    (tmp_path / "train.py").touch()
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for name in ("ray", "python", "python3"):
        body = FAKE_RAY if name == "ray" else '#!/usr/bin/env bash\nexec "$TEST_PYTHON" "$@"\n'
        (bin_dir / name).write_text(body, newline="\n")
        (bin_dir / name).chmod(0o755)

    (tmp_path / "config.json").write_text('{"architectures":["Qwen3_5ForConditionalGeneration"]}')
    node = dict(name="sandbox", host="localhost", state_dir="/state", binary="/bin/sunabako", port=22)
    (tmp_path / "cluster.json").write_text(json.dumps({"nodes": [node]}))
    image = "example/mimo:task"
    (tmp_path / "images.json").write_text(json.dumps({image: dict(rootfs=str(tmp_path), workdir="/repo")}))
    with (tmp_path / "train-mixed.jsonl").open("w") as f:
        for agent in ("codex", "claude_code"):
            meta = dict(image=image, workdir="/repo", agent=agent)
            f.write(json.dumps({"prompt": "Fix bug", "label": "task", "metadata": meta}) + "\n")

    def run(*args, upstream=False, script_rel=None, **overrides):
        out = tmp_path / ("official" if upstream else "hcu")
        env = dict(
            PATH=str(bin_dir) + os.pathsep + os.environ["PATH"],
            TEST_BIN=bin_dir.as_posix(),
            TEST_PYTHON=Path(sys.executable).as_posix(),
            CAPTURE=out / "capture.json",
            HF_CHECKPOINT=tmp_path,
            DATA_ROOT=tmp_path,
            RUN_ROOT=out,
            MEGATRON_DIR=tmp_path,
            SOCKET_IFNAME="lo",
            RAY_ADDRESS="localhost:6379",
            RAY_DASHBOARD_ADDRESS="http://localhost:8265",
            SUNABAKO_CLUSTER=tmp_path / "cluster.json",
            SLIME_AGENT_CC_NATIVE_TARBALL=tmp_path / "config.json",
            SLIME_AGENT_CODEX_NATIVE_TARBALL=tmp_path / "config.json",
            HCU_SLIME_MEGATRON_ADAPTER="bridge",
            HIP_VISIBLE_DEVICES="1",
            PRIVATE_VAR="secret",
            TMPDIR=tmp_path,
            TRITON_CACHE_DIR=tmp_path,
            TORCHINDUCTOR_CACHE_DIR=tmp_path,
            RAY_TMPDIR=tmp_path,
        )
        if os.name == "nt":
            env["SYSTEMROOT"] = os.environ["SYSTEMROOT"]
        env = {k: v.as_posix() if isinstance(v, Path) else v for k, v in env.items()}
        script = Path(script_rel) if script_rel else (SLIME / LAUNCHER if upstream else LAUNCHER)
        return subprocess.run(
            [shutil.which("bash"), script.as_posix(), *args],
            cwd=tmp_path,
            env={**env, **overrides},
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            timeout=30,
        )

    return run


def test_job_matches_official_launcher(tmp_path, launch):
    hcu_flags = (
        "--sglang-attention-backend",
        "fa3",
        "--sglang-page-size",
        "64",
        "--sglang-disable-custom-all-reduce",
        "--recompute-loss-function",
        "--log-probs-chunk-size",
        "256",
        "--no-pin-cpu-grads",
        "--no-pin-cpu-params",
    )
    extra = ("--wandb-name", "name with spaces")
    official = launch(
        *hcu_flags,
        *extra,
        upstream=True,
        ROLLOUT_DATA_TRANSPORT="object-store",
        SERVER_CONCURRENCY="6",
        GROUP_PREFETCH_FACTOR="1",
        MAX_TOKENS_PER_GPU="16384",
    )
    assert official.returncode == 0, official.stderr
    hcu = launch(*extra)
    assert hcu.returncode == 0, hcu.stderr
    expected = json.loads((tmp_path / "official/capture.json").read_text())
    actual = json.loads((tmp_path / "hcu/capture.json").read_text())
    assert actual["driver"][:2] == expected["driver"][:2]
    assert Path(actual["driver"][2]) == tmp_path / "train.py"
    assert actual["driver"][3:] == expected["driver"][3:]
    env = actual["env"]
    assert list(map(Path, env["PYTHONPATH"].split(os.pathsep)[:2])) == [tmp_path / SLIME, tmp_path]
    assert env["HSA_FORCE_FINE_GRAIN_PCIE"] == "1"
    assert env["USE_HCU_CUSTOM_ALLREDUCE"] == "0"
    assert env["HCU_SLIME_MEGATRON_ADAPTER"] == "bridge"
    assert env["SLIME_AGENT_CC_EXTRA_ENVS"] == expected["env"]["SLIME_AGENT_CC_EXTRA_ENVS"]
    assert not {"HIP_VISIBLE_DEVICES", "PRIVATE_VAR"} & env.keys()
    assert not list((tmp_path / "hcu").glob("runtime-env.*"))


def test_straw_launch_preserves_queue_and_batch_settings(tmp_path, launch):
    result = launch(ROLLOUT_DATA_TRANSPORT="straw", NUM_ROLLOUT="10", MAX_RUNNING_REQUESTS="8")
    assert result.returncode == 0, result.stderr
    job = json.loads((tmp_path / "hcu/capture.json").read_text())
    args = job["driver"]
    for flag, value in {
        "--rollout-data-transport": "straw",
        "--rollout-storage-profile": "local",
        "--num-rollout": "10",
        "--global-batch-size": "64",
        "--sglang-max-running-requests": "8",
        "--sglang-server-concurrency": "6",
        "--fully-async-group-prefetch-factor": "1",
    }.items():
        assert args[args.index(flag) + 1] == value
    assert Path(args[args.index("--rollout-data-dir") + 1]) == tmp_path / "hcu/rollout_data"
    assert "--rollout-queue-online-gc" in args
    assert not {"--save", "--save-interval"} & set(args)
    assert job["env"]["SUNABAKO_MEMORY_MB"] == "8192"


def test_ray_error_propagates_and_cleans_up(tmp_path, launch):
    result = launch(RAY_EXIT="42", RUN_ROOT="hcu")
    assert result.returncode == 42, result.stderr
    assert not list((tmp_path / "hcu").glob("runtime-env.*"))
    retry = launch()
    assert retry.returncode != 0
    assert "run.log already exists" in retry.stderr


def test_dry_run_validates_images_without_submitting(tmp_path, launch):
    result = launch("--dry-run")
    assert result.returncode == 0, result.stderr
    assert "--custom-generate-function-path examples.coding_agent_rl.generate.generate" in result.stdout
    assert "--sglang-server-concurrency 6 " in result.stdout
    assert "--fully-async-group-prefetch-factor 1 " in result.stdout
    assert "--max-tokens-per-gpu 16384 " in result.stdout
    assert "--sglang-attention-backend fa3 " in result.stdout
    assert "--sglang-page-size 64 " in result.stdout
    assert "--sglang-disable-custom-all-reduce " in result.stdout
    assert "--rollout-data-transport object-store " in result.stdout
    assert "--rollout-queue-online-gc" not in result.stdout
    (tmp_path / "images.json").write_text("{}")
    invalid = launch("--dry-run")
    assert invalid.returncode != 0
    assert "missing image" in invalid.stdout + invalid.stderr
    assert not (tmp_path / "hcu/capture.json").exists()
    assert not (tmp_path / "hcu/run.log").exists()


def test_preflight_stops_bad_workdir_before_submission(tmp_path, launch):
    images = tmp_path / "images.json"
    mapping = json.loads(images.read_text())
    mapping["example/mimo:task"]["workdir"] = "/wrong"
    images.write_text(json.dumps(mapping))
    invalid = launch()
    assert invalid.returncode != 0
    assert "workdir" in invalid.stdout + invalid.stderr
    assert not (tmp_path / "hcu/capture.json").exists()
    assert not list((tmp_path / "hcu").glob("runtime-env.*"))


def test_run_requires_a_site_profile_even_with_host_environment(tmp_path, launch):
    run_sh = "examples/coding_agent_rl/run.sh"
    help_text = launch("--help", script_rel=run_sh)
    assert help_text.returncode == 0, help_text.stderr
    assert "--config" in help_text.stdout
    assert "--manual" not in help_text.stdout and "HOSTFILE" not in help_text.stdout

    missing = launch("--dry-run", script_rel=run_sh, GPU_HOSTS="192.0.2.11", HOSTFILE="hosts.txt")
    assert missing.returncode == 2
    assert "site.env.example" in missing.stderr
    assert not (tmp_path / "hcu/capture.json").exists()
