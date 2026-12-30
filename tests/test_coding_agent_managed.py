# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Eight-node launcher tests. All nodes, Docker and Ray are replaced by local fixtures."""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

NUM_GPUS = 0
EXAMPLE = Path(__file__).resolve().parents[1] / "examples/coding_agent_rl"


@unittest.skipUnless(os.name == "posix" and shutil.which("flock"), "requires Linux shell tools")
class ManagedClusterTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = base = Path(tmp.name)
        repo = base / "any-checkout"
        example = repo / "examples/coding_agent_rl"
        shutil.copytree(EXAMPLE, example, ignore=shutil.ignore_patterns("site.env"))
        self.session = base / "sessions/q38-auto"
        self.script = example / "run.sh"
        self.config = example / "utils/site.env"
        self.template = (example / "utils/site.env.example").read_text()
        values = dict(
            GPU_HOSTS=" ".join(f"192.0.2.{i}" for i in range(11, 17)),
            SANDBOX_HOSTS="192.0.2.21 192.0.2.22", SOCKET_IFNAME="sim0", NCCL_IB_HCA="rdma0",
            BASE=base, HF_CHECKPOINT=base, DATA_ROOT=base, TOOLS=base / "toolchain",
            SANDBOX_DISK=base / "local",
        )
        lines = []
        for line in self.template.splitlines():
            key = line.split("=", 1)[0]
            lines.append(f"{key}={values[key]}" if key in values else line)
        self.config.write_text("\n".join(lines) + "\n")
        (base / "model.safetensors.index.json").write_text('{"weight_map": {"a": "weight"}}')
        for name in ("config.json", "tokenizer.json", "tokenizer_config.json", "weight", "images.json"):
            (base / name).write_text("{}")
        data = base / "train-mixed.jsonl"
        data.write_text(
            "".join(json.dumps({"metadata": {"agent": a}}) + "\n" for a in ("codex", "claude_code")) * 128
        )
        tools = base / "toolchain"
        tools.mkdir()
        (tools / "SHA256SUMS").write_text(subprocess.check_output(["sha256sum", str(data)], text=True))
        (repo / "tools").mkdir()
        (repo / "tools/prepare_slime.py").write_text("import sys\nassert sys.argv[1:] == ['check']\n")
        (example / "run_qwen38_27b_fully_async.sh").write_text(
            '[[ $* == "--dry-run --start-rollout-id 0 --sglang-cuda-graph-max-bs-decode "* '
            '&& -s "$SUNABAKO_CLUSTER" && $NUM_ROLLOUT -gt 0 ]] || exit 2\n'
            'sb_count=$(python3 -c "import json,os; print(len(json.load(open(os.environ[\'SUNABAKO_CLUSTER\']))[\'nodes\']))")\n'
            'echo "Checked 128 image mappings for $sb_count sandbox nodes."\n'
        )
        (base / "bin").mkdir()
        self.fake("ip", "echo '1: sim0 inet 192.0.2.11/24'")
        self.fake("ssh-keygen", 'echo test > "${!#}"\necho pub > "${!#}.pub"')
        self.fake("ssh", r"""
            [[ $* == *"BatchMode=yes"* && $* == *"ConnectTimeout=10"* && $* == *"StrictHostKeyChecking=yes"* ]]
            target=${@: -2:1}
            export REMOTE_IP=${target#*@}
            [[ $REMOTE_IP != "$HEAD_IP" ]]
            [[ -z ${EXPECTED_PROFILE:-} || $* == *"-p 2222"* ]]
            echo "$REMOTE_IP" >> "$HOME/ssh-targets"
            unset CODING_RL_CONFIG
            exec /bin/bash -c "${!#}"
        """)
        # Exercise both local and SSH argument handling with the same stub.
        node = example / "utils/node.sh"
        self.real_node = node.with_name("real-node.sh")
        node.rename(self.real_node)
        node.write_text(r"""
            set -eu
            action=$1
            ip=$2
            [[ $ip == "${REMOTE_IP:-$HEAD_IP}" ]]
            [[ -z ${EXPECTED_PROFILE:-} || $CODING_RL_CONFIG == "$EXPECTED_PROFILE" ]]
            if [[ $action == stop-training ]]; then
                echo "remove $3" >> "$EVENTS"
                exit 0
            fi
            echo "$action $ip" >> "$EVENTS"
            if [[ $action == check ]]; then
                if [[ $ip == "${DIFFERENT_IMAGE_ON:-}" ]]; then echo other-build; else echo same-build; fi
            elif [[ $action == verify ]]; then
                if [[ $ip == "$HEAD_IP" ]]; then
                    for f in config slime-hosts slime-sandbox; do echo stub > "$SSH_DIR/$f"; done
                fi
                read -ra sb_arr <<<"$SANDBOX_IPS"
                for ((i=0; i<${#sb_arr[@]}; i++)); do
                    [[ ${MISS:-} != "$ip/$i" ]] || continue
                    echo "$ip verified sandbox-$i SSH, PRoot, delegated limits and callback"
                done
            fi
        """)
        self.fake("docker", r"""
            host=${REMOTE_IP:-$HEAD_IP}
            if [[ "$1 $2" == "container inspect" ]]; then
                exit 1
            elif [[ $1 == run ]]; then
                echo "container $host" >> "$EVENTS"
            elif [[ $1 == rm ]]; then
                echo "cleanup $host" >> "$EVENTS"
            elif [[ $* == *"exec ray start"* ]]; then
                [[ $host != "${FAIL_WORKER:-}" ]]
                echo "ray $host" >> "$EVENTS"
            elif [[ $* == *run_qwen38_27b_fully_async.sh* ]]; then
                [[ -z ${REMOTE_IP:-} && $* == *"--start-rollout-id 0 --sglang-cuda-graph-max-bs-decode "* ]]
                echo "submit $RUN_ROOT" >> "$EVENTS"
                gbs=$((ROLLOUT_BATCH_SIZE * SAMPLES_PER_PROMPT))
                for ((s=0; s<${LOGGED_STEPS:-$NUM_ROLLOUT}; s++)); do
                    echo "step $s: {'train/step': $s, 'train/global_batch_size': $gbs, 'train/grad_norm': 1}"
                done > "$RUN_ROOT/run.log"
                exit "${SIMULATED_EXIT:-0}"
            fi
        """)

    def fake(self, name, body):
        path = self.base / "bin" / name
        path.write_text("#!/bin/bash\nset -eu\n" + body + "\n")
        path.chmod(0o755)

    def invoke(self, *args, expected=0, **env):
        events = self.base / "events"
        events.write_text("")
        result = subprocess.run(
            ["bash", str(self.script), *args],
            env=dict(PATH=f"{self.base}/bin:{os.environ['PATH']}", HOME=str(self.base), EVENTS=str(events), **env),
            text=True, capture_output=True, timeout=30,
        )
        self.assertEqual(result.returncode, expected, result.stdout + result.stderr)
        return events.read_text()

    def test_explicit_profile_is_forwarded_to_workers(self):
        other = self.base / "other profile.env"
        other.write_text(self.config.read_text().replace("SSH_PORT=22", "SSH_PORT=2222"))
        self.config.write_text(self.template)
        events = self.invoke("--config", str(other), "--dry-run", EXPECTED_PROFILE=str(other))
        self.assertEqual(events.count("check "), 8)
        self.assertEqual(self.invoke("--config", str(self.base / "missing"), "--dry-run", expected=2), "")

    def test_missing_toolchain_never_contacts_nodes(self):
        (self.base / "toolchain/SHA256SUMS").unlink()
        self.assertEqual(self.invoke("--start-sandboxes", expected=1), "")
        self.assertEqual(self.invoke("--dry-run", expected=1), "")

    def test_toolchain_refuses_corrupt_cache_without_network_or_overwrite(self):
        root = self.base / "inputs"
        root.mkdir()
        broken = root / "agent-a.tgz"
        broken.write_bytes(b"broken")
        self.fake("curl", "exit 99")
        result = subprocess.run(
            [sys.executable, "-B", str(EXAMPLE / "utils/prepare_toolchain.py"), str(root), "--download-only"],
            env=dict(os.environ, PATH=f"{self.base}/bin:{os.environ['PATH']}"),
            text=True, capture_output=True, timeout=10,
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("SHA256 mismatch", result.stderr)
        self.assertEqual(broken.read_bytes(), b"broken")
        self.assertFalse((root / "SHA256SUMS").exists())

    def test_first_training_host_runs_locally_and_connects_to_seven_peers(self):
        self.assertNotIn("COORDINATOR", self.template)
        events = self.invoke("--dry-run")
        self.assertEqual(events.count("check "), 8)
        self.assertIn("check 192.0.2.11", events)
        targets = (self.base / "ssh-targets").read_text().splitlines()
        self.assertEqual(targets, [f"192.0.2.{i}" for i in (12, 13, 14, 15, 16, 21, 22)])

    def test_wrong_node_is_rejected_even_with_old_profile(self):
        self.config.write_text("COORDINATOR=192.0.2.1\n" + self.config.read_text())
        self.fake("ip", "echo '1: sim0 inet 192.0.2.1/24'")
        self.assertEqual(self.invoke("--start-sandboxes", expected=1), "")
        self.assertFalse(self.session.exists())
        self.fake("ip", "echo '1: sim0 inet 192.0.2.11/24'")
        self.assertEqual(self.invoke("--dry-run").count("check "), 8)

    def test_invalid_cli_never_contacts_nodes(self):
        for args in (("--manual",), ("--manual", "--stop"), ("--config",), ("--config", "--dry-run"),
                     ("--train-config",), ("--train-config", "--dry-run"),
                     ("--dry-run", "--stop"), ("--start-rollout-id", "0")):
            with self.subTest(args=args):
                self.assertEqual(self.invoke(*args, expected=2), "")
        self.assertFalse(self.session.exists())

    def test_invalid_profile_never_contacts_nodes(self):
        valid = self.config.read_text()
        for bad in (self.template, valid.replace("192.0.2.21", "192.0.2.11"),
                    valid.replace("192.0.2.12", "192.0.2.11"), valid.replace("192.0.2.22", "192.0.2.21"),
                    valid.replace("IMAGE=slime-coding-rl:", "IMAGE="),
                    valid.replace("192.0.2.21", "invalid"),
                    valid.replace("192.0.2.11 192.0.2.12 192.0.2.13 192.0.2.14 192.0.2.15 192.0.2.16",
                                  "192.0.2.11 192.0.2.12 192.0.2.13")):
            self.config.write_text(bad)
            self.assertEqual(self.invoke("--start-sandboxes", expected=2), "")
        self.assertFalse(self.session.exists())

    def test_two_layer_train_config_flexible_nodes_and_archiving(self):
        # 10 GPU hosts (6 train + 4 rollout) and 1 sandbox host with explicit train.env + CLI override.
        lines = []
        for line in self.config.read_text().splitlines():
            if line.startswith("GPU_HOSTS="):
                lines.append("GPU_HOSTS=" + " ".join(f"192.0.2.{i}" for i in range(11, 21)))
            elif line.startswith("SANDBOX_HOSTS="):
                lines.append("SANDBOX_HOSTS=192.0.2.21")
            else:
                lines.append(line)
        self.config.write_text("\n".join(lines) + "\n")

        train_cfg = self.base / "exp.env"
        train_cfg.write_text(
            "ACTOR_NUM_NODES=6\n"
            "CP_SIZE=4\n"
            "NUM_ROLLOUT=5\n"
            "ROLLOUT_BATCH_SIZE=4\n"
            "SAMPLES_PER_PROMPT=8\n"
            "LR=2e-6\n"
            "EXTRA_TRAIN_ARGS=--kl-loss-coef 0.01\n"
        )
        # CLI NUM_ROLLOUT=2 overrides train.env NUM_ROLLOUT=5.
        events = self.invoke("--train-config", str(train_cfg), NUM_ROLLOUT="2")
        self.assertEqual(events.count("check "), 21)  # 11 in [1/3] + 10 GPU rechecks before launch
        self.assertEqual(events.count("verify "), 10)
        self.assertEqual(events.count("container "), 10)
        name = (self.session / "latest").read_text().strip()
        run_dir = self.base / "runs" / name
        self.assertEqual((run_dir / "exit.code").read_text().strip(), "0")
        self.assertTrue((run_dir / "site.env").is_file())
        self.assertTrue((run_dir / "train.env").is_file())
        effective = (run_dir / "effective-config.env").read_text()
        self.assertIn("ACTOR_NUM_NODES=6\n", effective)
        self.assertIn("ROLLOUT_NUM_GPUS=32\n", effective)
        self.assertIn("NUM_ROLLOUT=2\n", effective)
        self.assertIn("LR=2e-6\n", effective)
        self.assertIn("EXTRA_TRAIN_ARGS=--kl-loss-coef 0.01\n", effective)

        # Invalid TP*PP*CP divisibility is rejected before touching any node.
        bad_cfg = self.base / "bad.env"
        bad_cfg.write_text("ACTOR_NUM_NODES=4\nCP_SIZE=4\n")
        self.assertEqual(self.invoke("--train-config", str(bad_cfg), "--dry-run", expected=2), "")

    def test_node_resolves_custom_tag_and_rejects_missing_image(self):
        tag = "registry.example:5000/team/trainer:v2"
        lines = [f"IMAGE={tag}" if line.startswith("IMAGE=") else line
                 for line in self.config.read_text().splitlines()]
        self.config.write_text("\n".join(lines) + "\nIMAGE_ID=obsolete\n")
        self.fake("docker", r"""
            [[ $1 == image && $2 == inspect && ${!#} == "$EXPECTED_TAG" ]]
            echo resolved-build
        """)
        self.fake("ip", "echo '1: sim0 inet 192.0.2.21/24'")
        cmd = ["bash", str(self.real_node), "check", "192.0.2.21"]
        env = dict(PATH=f"{self.base}/bin:{os.environ['PATH']}", EXPECTED_TAG=tag)
        # The image resolves before the node discovers its missing sandbox disk.
        result = subprocess.run(cmd, env=env, text=True, capture_output=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(result.stdout.strip(), "resolved-build")
        self.assertIn(str(self.base / "local"), result.stderr)
        env["EXPECTED_TAG"] = "other:v1"
        result = subprocess.run(cmd, env=env, text=True, capture_output=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn(tag, result.stderr)
        self.assertNotIn(str(self.base / "local"), result.stderr)

    def test_node_routes_verification_and_sandbox_stop(self):
        self.fake("ip", "echo '1: sim0 inet 192.0.2.11/24'; echo '2: sim1 inet 192.0.2.21/24'")
        self.fake("docker", r"""
            [[ $1 == run && ${!#} == *"python3 /ops/sandbox_node.py verify"* ]]
            echo verify
        """)
        (self.base / "local").mkdir()
        cmd = ["bash", str(self.real_node)]
        env = dict(PATH=f"{self.base}/bin:{os.environ['PATH']}")
        verify = subprocess.check_output([*cmd, "verify", "192.0.2.11"], env=env, text=True)
        self.assertEqual(verify.strip(), "verify")
        self.assertEqual(subprocess.check_output([*cmd, "stop", "192.0.2.21"], env=env), b"")

    def test_invalid_inputs_and_incomplete_actor_log_fail_the_job(self):
        inputs = self.base / "train-mixed.jsonl"
        original = inputs.read_text()
        inputs.write_text(original.splitlines()[0] + "\n")
        self.assertEqual(self.invoke("--dry-run", expected=1), "")
        inputs.write_text(original)
        events = self.invoke(NUM_ROLLOUT="2", LOGGED_STEPS="1", expected=1)
        self.assertIn("submit ", events)
        name = (self.session / "latest").read_text().strip()
        self.assertIn("missing [1]", (self.base / "runs" / name / "launcher.log").read_text())

    def test_inconsistent_tags_stop_before_sandbox_start_or_submission(self):
        for mode, host in (("--start-sandboxes", "192.0.2.22"), ("start", "192.0.2.16")):
            events = self.invoke(mode, DIFFERENT_IMAGE_ON=host, expected=1)
            self.assertIn(f"check {host}", events)
            self.assertNotIn("start ", events)
            self.assertNotIn("submit ", events)

    def test_preview_and_partial_verification_do_not_submit(self):
        self.assertNotIn("start ", self.invoke("--dry-run"))
        self.assertFalse(self.session.exists())
        events = self.invoke(expected=1, MISS="192.0.2.16/1")
        self.assertNotIn("submit ", events)
        self.assertFalse((self.session / "latest").exists())

    def test_sandbox_start_and_verify_are_separate(self):
        self.assertEqual(self.invoke("--verify", expected=1), "")
        events = self.invoke("--start-sandboxes")
        lines = events.splitlines()
        self.assertEqual(lines[:2], ["check 192.0.2.21", "check 192.0.2.22"])
        self.assertCountEqual(lines[2:], ["start 192.0.2.21", "start 192.0.2.22"])
        events = self.invoke("--verify")
        self.assertEqual(events.count("verify "), 6)
        self.assertNotIn("start ", events)
        self.assertNotIn("submit ", events)
        self.assertFalse((self.session / "latest").exists())

    def test_worker_failure_cleans_all_hosts_without_submitting(self):
        events = self.invoke(FAIL_WORKER="192.0.2.12", expected=1)
        self.assertNotIn("submit ", events)
        self.assertEqual(events.count("cleanup"), 6)

    def test_prepare_reuse_run_and_stop(self):
        events = self.invoke("--prepare")
        self.assertNotIn("submit ", events)
        self.assertEqual(events.count("verify "), 6)
        key = self.session / "sandbox-auth/client"
        modified = key.stat().st_mtime_ns
        events = self.invoke(NUM_ROLLOUT="2")
        self.assertEqual(events.count("container "), 6)
        self.assertEqual(events.count("ray "), 6)
        self.assertIn("ray 192.0.2.11", events)
        self.assertIn("cleanup 192.0.2.11", events)
        self.assertEqual(modified, key.stat().st_mtime_ns)
        self.assertLess(events.index("verify 192.0.2.16"), events.index("submit "))
        first = (self.session / "latest").read_text().strip()
        self.assertEqual((self.base / "runs" / first / "exit.code").read_text().strip(), "0")
        self.invoke("--status")
        self.assertEqual(self.invoke("--stop").count(f"remove slime-{first}"), 6)
        self.invoke(expected=42, SIMULATED_EXIT="42")
        second = (self.session / "latest").read_text().strip()
        self.assertNotEqual(first, second)
        self.assertEqual((self.base / "runs" / second / "exit.code").read_text().strip(), "42")
        self.assertEqual(self.invoke("--stop-sandboxes").count("stop "), 2)
        self.assertFalse(key.exists())
        self.assertTrue((self.base / "runs" / first / "run.log").is_file())


class SandboxUnpackConcurrencyTest(unittest.TestCase):
    def setUp(self):
        import importlib.util

        spec = importlib.util.spec_from_file_location("sandbox_node", EXAMPLE / "utils/sandbox_node.py")
        self.mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.mod)

    def test_unpack_concurrency_defaults_to_available_cpus_and_respects_override(self):
        old = os.environ.pop("SANDBOX_UNPACK_CONCURRENCY", None)
        try:
            expected_cpus = (
                len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
            )
            self.assertEqual(self.mod.unpack_concurrency(1000), expected_cpus)
            self.assertEqual(self.mod.unpack_concurrency(2), min(2, expected_cpus))
            os.environ["SANDBOX_UNPACK_CONCURRENCY"] = "3"
            self.assertEqual(self.mod.unpack_concurrency(10), 3)
            self.assertEqual(self.mod.unpack_concurrency(2), 2)
            os.environ["SANDBOX_UNPACK_CONCURRENCY"] = "0"
            with self.assertRaises(SystemExit):
                self.mod.unpack_concurrency(4)
        finally:
            if old is None:
                os.environ.pop("SANDBOX_UNPACK_CONCURRENCY", None)
            else:
                os.environ["SANDBOX_UNPACK_CONCURRENCY"] = old

    def test_unpack_all_runs_in_parallel_and_publishes_atomically(self):
        import hashlib
        import threading
        from unittest import mock

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = root / "data"
            images = {}
            for i in range(4):
                name = f"task-{i}"
                layout = data / "oci" / name
                blobs = layout / "blobs/sha256"
                blobs.mkdir(parents=True)
                manifest = f'{{"id": {i}}}'.encode()
                digest = hashlib.sha256(manifest).hexdigest()
                (blobs / digest).write_bytes(manifest)
                (layout / "index.json").write_text(json.dumps({
                    "manifests": [{
                        "digest": f"sha256:{digest}",
                        "annotations": {"org.opencontainers.image.ref.name": "latest"},
                    }]
                }))
                images[f"img/{name}@sha256:{digest}"] = {"rootfs": f"/task/rootfs/{name}"}
            (data / "images.json").write_text(json.dumps(images))

            rootfs_dir = root / "task/rootfs"
            staging_dir = root / "task/staging"
            rootfs_dir.parent.mkdir()
            active = 0
            peak = 0
            gomaxprocs = set()
            lock = threading.Lock()
            barrier = threading.Barrier(2, timeout=5)

            def fake_run(cmd, *, check, env):
                nonlocal active, peak
                self.assertTrue(check)
                with lock:
                    active += 1
                    peak = max(peak, active)
                    gomaxprocs.add(env.get("GOMAXPROCS"))
                try:
                    barrier.wait()
                    staged = Path(cmd[-1])
                    staged.mkdir(parents=True)
                    (staged / "marker").write_text("ok")
                finally:
                    with lock:
                        active -= 1

            fake_usage = shutil._ntuple_diskusage(10 << 40, 1 << 40, 9 << 40)
            with mock.patch.dict(os.environ, {"SANDBOX_UNPACK_CONCURRENCY": "2"}), \
                 mock.patch.object(self.mod.subprocess, "run", side_effect=fake_run), \
                 mock.patch.object(self.mod.subprocess, "check_output", return_value=b"1024\t/staged\n"), \
                 mock.patch.object(self.mod.shutil, "disk_usage", return_value=fake_usage):
                self.mod.unpack_all(data, rootfs_dir=rootfs_dir, staging_dir=staging_dir, disk_check_dir=root)

            self.assertGreaterEqual(peak, 2)
            self.assertEqual(gomaxprocs, {"2"})
            self.assertFalse(staging_dir.exists())
            self.assertEqual(sorted(p.name for p in rootfs_dir.iterdir()), [f"task-{i}" for i in range(4)])
            for i in range(4):
                self.assertEqual((rootfs_dir / f"task-{i}/marker").read_text(), "ok")


if __name__ == "__main__":
    unittest.main()
