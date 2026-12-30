# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Per-run Sunabako SSH endpoints for the HCU Coding RL example."""

import hashlib
import ipaddress
import json
import os
import re
import secrets
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

GIB = 1 << 30
MEMORY_MB = int(os.environ.get("SUNABAKO_MEMORY_MB", "8192"))
if MEMORY_MB not in (4096, 8192):
    raise SystemExit("Expected SUNABAKO_MEMORY_MB=4096 or 8192")
SLOTS = min(86, (384 * 1024) // MEMORY_MB)
PIDS = 1024
STATE = "/task/state"
BINARY = "/server/sunabako-native"
DEFAULT_GUEST_PATH = "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
TOOLS = {
    "sunabako-native": "4a0b1036e3ca593e4dda3bc40b6504564c6fd2235709fbfea3c88001310a759c",
    "proot": "91300b3c26ad3952cb3b6ae056bdba5ccffd3ab07cc51de191456fd3fd03abd3",
    "umoci-0.6.0": "b51c267ec394499e42c6fde47f240b7b7dba57ea49df0b5acd304378b82a3b71",
    "sunabako.json": "12d687715d68078d39a87e61b28a105b816a26631b1d11bdf382b24b72f070cf",
}


def require(condition, message):
    if not condition:
        raise SystemExit(message)


def ips(variable):
    return [str(ipaddress.IPv4Address(addr)) for addr in os.environ[variable].split()]


def run(*args):
    subprocess.run(args, check=True)


def inputs(data):
    images = json.loads((data / "images.json").read_text())
    require(images, "Empty image map")
    for image, item in images.items():
        root = Path(item["rootfs"])
        require(root.parent == Path("/task/rootfs") and re.fullmatch(r"[\w.-]+", root.name)
                and root.name not in (".", ".."), f"Expected /task/rootfs/<task-id>, got {root}")
        require(item.get("memory_mb", MEMORY_MB) <= MEMORY_MB and item.get("pids_max", PIDS) <= PIDS,
                f"Resource override exceeds sandbox reservations for {image}")
        layout = data / "oci" / root.name
        index = json.loads((layout / "index.json").read_text())
        digest = image.rsplit("@", 1)[-1]
        matches = [m for m in index["manifests"] if m["digest"] == digest]
        require(len(matches) == 1 and re.fullmatch(r"sha256:[0-9a-f]{64}", digest),
                f"Invalid or missing pinned OCI manifest for {image}")
        manifest = layout / "blobs" / "sha256" / digest[7:]
        require(hashlib.sha256(manifest.read_bytes()).hexdigest() == digest[7:], f"Invalid {manifest}")
        ref = matches[0]["annotations"]["org.opencontainers.image.ref.name"]
        yield root, f"{layout}:{ref}"


def supports_reflink(directory):
    directory = Path(directory)
    probe_src = directory / f".reflink-src-{os.getpid()}-{secrets.token_hex(4)}"
    probe_dst = directory / f".reflink-dst-{os.getpid()}-{secrets.token_hex(4)}"
    try:
        probe_src.write_bytes(b"x")
        res = subprocess.run(
            ["cp", "--reflink=always", str(probe_src), str(probe_dst)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        return res.returncode == 0
    except OSError:
        return False
    finally:
        probe_src.unlink(missing_ok=True)
        probe_dst.unlink(missing_ok=True)


def check(ip, port):
    require(len(set(ips("GPU_IPS"))) >= 2, "Set GPU_IPS to at least 2 distinct Ray node IPv4 addresses")
    with socket.socket() as sock:
        sock.bind((ip, port))
    tools = Path(os.environ["TOOLS"])
    hashes = {name: hashlib.sha256((tools / name).read_bytes()).hexdigest() for name in TOOLS}
    require(
        hashes == TOOLS,
        f"Unexpected or outdated sandbox tool versions in {tools}. Rebuild with prepare_toolchain.py.",
    )
    roots = dict(inputs(Path(os.environ["DATA_ROOT"])))
    compressed = sum(
        path.stat().st_size
        for root in roots
        for path in (Path(os.environ["DATA_ROOT"]) / "oci" / root.name / "blobs/sha256").iterdir()
    )
    avail = int(re.search(r"MemAvailable:\s+(\d+)", Path("/proc/meminfo").read_text())[1]) // 1024**2
    # The service container has its own 24 GiB limit outside the job cgroup.
    require(avail >= 384 + 24, f"{ip} has {avail} GiB available, need 408 GiB for sandboxes and service")
    disk = Path(os.environ["SANDBOX_DISK"])
    free = shutil.disk_usage(disk).free // GIB
    reflink = supports_reflink(disk)
    if reflink:
        require(free >= 256, f"Insufficient reflink cache space on {ip}: {free} GiB free, need >= 256 GiB")
    else:
        require(free >= 32 + 4 * SLOTS + compressed / GIB,
                f"Insufficient space to stage all images on {ip}. Select a smaller MiMo subset.")
    mode = "native-oci-cache (reflink)" if reflink else "pre-unpack (no reflink)"
    print(f"Sandbox node {ip} available RAM={avail} GiB, local disk={free} GiB ({mode}), {len(roots)} rootfs images, {SLOTS} slots")


def prepare(root, auth, port, *, preview=False):
    hosts = ips("SANDBOX_IPS")
    require(len(set(hosts)) == len(hosts) >= 1, "Set SANDBOX_IPS to one or more distinct IPv4 addresses")
    require(1024 <= port <= 65535, "Invalid sandbox SSH port")
    nodes = [
        dict(name=f"sandbox-{i}", host=f"slime-sandbox-{i}", port=port, state_dir=STATE, binary=BINARY)
        for i, _ in enumerate(hosts)
    ]
    config = root / "cluster.json"
    if not preview:
        if auth.exists() or config.exists():
            require(config.is_file() and json.loads(config.read_text()) == {"nodes": nodes}
                    and all((auth / key).is_file() for key in ("client", "client.pub")),
                    "Incomplete sandbox session. Run --stop-sandboxes before rebuilding.")
            return
        auth.mkdir(mode=0o700)
        run("ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-f", auth / "client")
    with config.open("x") as stream:
        json.dump({"nodes": nodes}, stream, indent=2)


def unpack_concurrency(task_count):
    raw = os.environ.get("SANDBOX_UNPACK_CONCURRENCY", "").strip()
    if raw:
        require(raw.isdecimal() and int(raw) >= 1,
                f"Expected SANDBOX_UNPACK_CONCURRENCY to be a positive integer, got {raw!r}")
        limit = int(raw)
    else:
        limit = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
    return max(1, min(limit, task_count))


def unpack_all(data_dir, rootfs_dir=Path("/task/rootfs"), staging_dir=Path("/task/staging"),
               umoci_binary="/server/umoci-0.6.0", disk_check_dir="/task"):
    rootfs_dir = Path(rootfs_dir)
    staging_dir = Path(staging_dir)
    rootfs_dir.mkdir(exist_ok=True)
    staging_dir.mkdir(exist_ok=True)
    tasks = list(inputs(Path(data_dir)))
    workers = unpack_concurrency(len(tasks))
    print(f"Unpacking {len(tasks)} images with {workers} workers", flush=True)
    unpack_env = os.environ.copy()
    if workers > 1:
        # Cap Go's per-process scheduler threads so high process concurrency stays within pids/memory limits.
        unpack_env["GOMAXPROCS"] = "2"

    abort = threading.Event()

    def unpack_one(root, image):
        if abort.is_set():
            return None
        staged = staging_dir / root.name
        subprocess.run([umoci_binary, "raw", "unpack", "--rootless", "--image", image, str(staged)],
                       check=True, env=unpack_env)
        used = int(subprocess.check_output(["du", "-s", "-B1", str(staged)]).split()[0])
        return staged, rootfs_dir / root.name, image, used

    # Keep capacity for independent mutable clones on non-reflink filesystems.
    max_clone = 4 * GIB
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(unpack_one, root, image) for root, image in tasks]
        try:
            for future in as_completed(futures):
                result = future.result()
                if result is None:
                    continue
                staged, target, image, used = result
                staged.rename(target)
                max_clone = max(max_clone, used + GIB)
                require(shutil.disk_usage(disk_check_dir).free >= SLOTS * max_clone + 32 * GIB,
                        f"Not enough local disk for concurrent copies after {image}. Select a smaller subset.")
                print("Unpacked", image, flush=True)
        except BaseException:
            abort.set()
            for pending in futures:
                pending.cancel()
            raise
    staging_dir.rmdir()


def serve():
    from sunabako import Node

    task_dir = Path("/task")
    use_oci_cache = supports_reflink(task_dir)
    node = Node(binary=BINARY, state_dir=STATE)
    if use_oci_cache:
        # Validate manifests up front, then let Sunabako's native OCI cache
        # unpack on demand with reflink CoW clones and bounded LRU eviction.
        tasks = list(inputs(Path("/data")))
        cache_dir = task_dir / "image-cache"
        cache_dir.mkdir(mode=0o711, exist_ok=True)
        free = shutil.disk_usage(task_dir).free
        min_free = min(128 * GIB, free // 5)
        max_bytes = max(64 * GIB, min(800 * GIB, free - min_free))
        print(
            f"Using native Sunabako OCI on-demand cache for {len(tasks)} images "
            f"(max={max_bytes // GIB} GiB, min_free={min_free // GIB} GiB)",
            flush=True,
        )
        node.configure(
            memory_capacity_bytes=384 * GIB, memory_overcommit=1.0, max_sandboxes=SLOTS,
            uid_start=67000, uid_range_size=1, monitor_interval_ms=50, cgroup_parent="/sandbox-pool",
            allow_unbounded_memory_for_tests=False, proot_binary="/server/proot",
            image_cache_dir=str(cache_dir), image_cache_max_bytes=max_bytes,
            image_cache_min_free_bytes=min_free, image_cache_import_concurrency=8,
            rootfs_clone_concurrency=16,
        )
        (task_dir / "oci-cache-mode").write_text("1\n")
    else:
        # ext4 cannot satisfy the native OCI cache's mandatory reflink clones.
        # Unpack once per node and feed the normal directory backend to Sunabako.
        unpack_all(Path("/data"))
        node.configure(
            memory_capacity_bytes=384 * GIB, memory_overcommit=1.0, max_sandboxes=SLOTS,
            uid_start=67000, uid_range_size=1, monitor_interval_ms=50, cgroup_parent="/sandbox-pool",
            allow_unbounded_memory_for_tests=False, proot_binary="/server/proot", rootfs_clone_concurrency=4,
        )
    require(node.call("capacity")["hard_aggregate_memory_limit"], "Missing delegated cgroup limits")
    Path("/run/sshd").mkdir(mode=0o755, exist_ok=True)
    auth = Path("/run/slime")
    auth.mkdir(mode=0o700)
    run("ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-f", auth / "host")
    key = Path("/server/client.pub").read_text().strip()
    (auth / "authorized_keys").write_text(f'restrict,from="{",".join(ips("GPU_IPS"))}" {key}\n')
    # Unlock only the disposable container account for public-key SSH.
    run("usermod", "-p", "*", "root")
    # The forced command is invoked by sshd with a clean environment.
    # Pass the server's admission limit explicitly, never a client-supplied value.
    (auth / "config").write_text(f"""SetEnv SUNABAKO_MEMORY_MB={MEMORY_MB}
HostKey /run/slime/host
AuthorizedKeysFile /run/slime/authorized_keys
PermitRootLogin prohibit-password
AuthenticationMethods publickey
PasswordAuthentication no
KbdInteractiveAuthentication no
UsePAM no
DisableForwarding yes
PermitTTY no
PermitUserRC no
MaxSessions 256
MaxStartups 128:30:256
ForceCommand /opt/slime-venv/bin/python3 -ISB /server/sandbox_node.py dispatch
""")
    cmd = ["/usr/sbin/sshd", "-f", str(auth / "config")]
    run(*cmd, "-t")
    Path("/task/ready").write_text((auth / "host.pub").read_text())
    os.execv(cmd[0], [*cmd, "-D", "-e"])


def ensure_guest_path(env):
    env = dict(env or {})
    entries = [entry for entry in env.get("PATH", "").split(":") if entry]
    for entry in DEFAULT_GUEST_PATH.split(":"):
        if entry not in entries:
            entries.append(entry)
    env["PATH"] = ":".join(entries)
    return env


def dispatch():
    # Only the operations used by the pinned 0.1.2 Python client. Never
    # evaluate the SSH command in a shell. Only known task rootfs are usable.
    os.environ["PATH"] = "/server:" + os.environ.get("PATH", DEFAULT_GUEST_PATH)
    prefix = f"{BINARY} --state {STATE} "
    cmd = os.environ.get("SSH_ORIGINAL_COMMAND", "")
    require(cmd.startswith(prefix), "Expected a Sunabako RPC")
    rpc = cmd[len(prefix):]
    sid, token = r"s-[0-9a-f]{32}", r"[0-9a-f]{32}"
    if re.fullmatch(f"create - --token {token}", rpc):
        payload = sys.stdin.buffer.read(1 << 20)
        spec = json.loads(payload)
        roots = {i["rootfs"] for i in json.loads(Path("/data/images.json").read_text()).values()}
        require(spec["rootfs"] in roots and spec["runtime"] == "proot" and spec["network"] == "host"
                and spec["memory_mode"] == "cgroup" and spec["memory_bytes"] <= MEMORY_MB << 20
                and spec["pids_max"] <= PIDS and not spec["mounts"] and not spec["gpus"]
                and re.fullmatch(sid, spec["id"]), "Unexpected sandbox create request")
        if Path("/task/oci-cache-mode").is_file() and spec["rootfs"].startswith("/task/rootfs/"):
            spec["rootfs"] = f"/data/oci/{Path(spec['rootfs']).name}"
        spec["env"] = ensure_guest_path(spec.get("env"))
        payload = json.dumps(spec).encode()
        with tempfile.TemporaryFile() as stream:
            stream.write(payload)
            stream.seek(0)
            os.dup2(stream.fileno(), 0)
    else:
        allowed = f"capacity|list|inspect {sid}|rpc {sid} -|stop {sid}|delete {sid}(?: --defer)?|cancel-create {sid} {token}"
        require(re.fullmatch(allowed, rpc), "Unsupported sandbox operation")
    os.execv(BINARY, cmd.split())


def verify(root, auth, ip):
    require(os.geteuid() == 0 and Path("/.dockerenv").is_file(), "Run verify inside the Ray container")
    from sunabako import Cluster, Sandbox

    require(ip in ips("GPU_IPS"), "Pass the local GPU node IPv4 address")
    cluster = Cluster.from_file(root / "cluster.json")
    ssh = Path("/root/.ssh")
    ssh.mkdir(mode=0o700, exist_ok=True)
    config = []
    hosts = []
    for host, node in zip(ips("SANDBOX_IPS"), cluster.nodes, strict=True):
        pub = (auth / f"{host}.pub").read_text().strip()
        hosts.append(f"[{host}]:{node.port} {pub}\n")
        config.append(f"""Host {node.host}
    HostName {host}
    User root
    IdentityFile ~/.ssh/slime-sandbox
    IdentitiesOnly yes
    UserKnownHostsFile ~/.ssh/slime-hosts
    StrictHostKeyChecking yes
    ControlMaster auto
    ControlPath ~/.ssh/slime-%C
    ControlPersist 600
""")
    cfg = ssh / "config"
    text = "".join(config)
    require(not cfg.exists() or cfg.read_text() in ("", text), "Expected a fresh GPU container SSH config")
    key = ssh / "slime-sandbox"
    shutil.copyfile(auth / "client", key)
    key.chmod(0o600)
    (ssh / "slime-hosts").write_text("".join(hosts))
    cfg.write_text(text)
    template = next(iter(json.loads((Path(os.environ["DATA_ROOT"]) / "images.json").read_text()).values()))
    for node in cluster.nodes:
        require(node.call("capacity")["hard_aggregate_memory_limit"], "Missing remote cgroup limits")
        with Sandbox.create(template["rootfs"], node=node, network="host", memory_mode="cgroup",
                            memory_mb=MEMORY_MB, pids_max=PIDS, runtime="proot", envs=template["env"]) as box:
            with socket.socket() as listener:
                listener.bind((ip, 0))
                listener.listen(1)
                listener.settimeout(15)
                nonce = secrets.token_hex(16)
                box.commands.run(["/bin/bash", "-c", f"echo {nonce} >/dev/tcp/{ip}/{listener.getsockname()[1]}"],
                                 timeout=15)
                with listener.accept()[0] as conn:
                    conn.settimeout(5)
                    require(conn.makefile().readline(64).strip() == nonce, "Invalid sandbox callback")
        print(f"{ip} verified {node.name} SSH, PRoot, delegated limits and callback")


if __name__ == "__main__":
    action = sys.argv[1]
    if action == "dispatch":
        dispatch()
    elif action == "serve":
        serve()
    else:
        root = Path(os.environ["RUN_ROOT"])
        auth = root / "sandbox-auth"
        port = int(os.environ.get("SANDBOX_PORT", "22459"))
        if action in ("prepare", "preview"):
            prepare(root, auth, port, preview=action == "preview")
        elif action == "finish":
            for key in ["client", "client.pub", *(f"{ip}.pub" for ip in ips("SANDBOX_IPS"))]:
                (auth / key).unlink(missing_ok=True)
            (root / "cluster.json").unlink(missing_ok=True)
            if auth.exists():
                auth.rmdir()
        elif action == "check":
            check(sys.argv[2], port)
        elif action == "verify":
            verify(root, auth, sys.argv[2])
        else:
            raise SystemExit(f"Unknown action {action}")
