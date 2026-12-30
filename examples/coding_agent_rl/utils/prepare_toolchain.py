# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Prepare the shared Coding Agent RL tools. Only the download step needs a network."""

import argparse
import hashlib
import json
import os
import re
import subprocess
import tarfile
import tempfile
from pathlib import Path

from sandbox_node import TOOLS

HERE = Path(__file__).resolve().parent
ARTIFACTS = {
    "agent-a.tgz": (
        "https://registry.npmjs.org/@openai/codex/-/codex-0.162.1-linux-x64.tgz",
        "7417711678b464eee70664126e39e88bb3c84c2928da0e71f14b56e04ff5c09f",
    ),
    "claude.tgz": (
        "https://registry.npmjs.org/@anthropic-ai/claude-code-linux-x64/-/claude-code-linux-x64-2.1.296.tgz",
        "eef5a2e2b09a5e7d2ce784d1b3ba335ae7fc6c7f6256c802a0ebf2c21e4fd0e1",
    ),
    "umoci-0.6.0": (
        "https://github.com/opencontainers/umoci/releases/download/v0.6.0/umoci.linux.amd64",
        TOOLS["umoci-0.6.0"],
    ),
    # Sunabako v0.1.2 scripts/build-proot.sh pins PRoot, its uthash submodule and the PID namespace patch.
    "src/proot.tar.gz": (
        "https://codeload.github.com/proot-me/proot/tar.gz/25dc6a3134891f98a79f57ce1c2c1b23ff15cad1",
        "6adb0d808dad47d66f503d6d5a699b455ac1a0a519b905378be4ffc0af92f40e",
    ),
    "src/uthash.tar.gz": (
        "https://codeload.github.com/proot-me/uthash/tar.gz/e493aa90a2833b4655927598f169c31cfcdf7861",
        "2ddb6665e82ffd7e87a27b97081bddf8f09520b7a2cfd6ab011541e7cde991fa",
    ),
    "src/sunabako.tar.gz": (
        "https://codeload.github.com/zhuzilin/sunabako/tar.gz/17811c6174f87da7726e903c6de9188fbf0bbbcd",
        "6eb3ac9a7de48afa0489c8db832c4434169c302413aa833856a5df4241f98a72",
    ),
    "src/talloc.deb": (
        "https://archive.ubuntu.com/ubuntu/pool/main/t/talloc/libtalloc-dev_2.3.3-2build1_amd64.deb",
        "3039c0fe4bb956ee66d156efe4f0faed5ab3baa20b061c4f1100590ddfc4dac2",
    ),
}
AGENTS = {name: digest for name, (_, digest) in ARTIFACTS.items() if name.endswith(".tgz")}

# Use fixed build paths so that the pinned training image produces reproducible executables.
BUILD = r"""
set -euo pipefail
export PATH=/usr/bin:/bin LC_ALL=C SOURCE_DATE_EPOCH=0
mkdir -p /tmp/sunabako/vendor
cd /tmp/sunabako
tar -xzf /inputs/sunabako.tar.gz --strip-components=1
# Cargo 1.75 reads the same pinned checksums in lockfile format 3.
sed -i 's/^version = 4$/version = 3/' Cargo.lock
for dep in /inputs/crates/*.crate; do
    tar -xf "$dep" -C vendor
    name=$(basename "$dep" .crate)
    printf '{"files":{},"package":"%s"}\n' "$(sha256sum "$dep" | cut -d' ' -f1)" > "vendor/$name/.cargo-checksum.json"
done
# PyPI's manylinux_2_28 wheel links glibc 2.28, which lacks HygonGenuine CPUID cache detection.
# Keep upstream .cargo/config.toml (+crt-static) with Ubuntu 22.04's glibc 2.35 so the binary
# works on Hygon nodes and across older guest images (e.g. Debian 11) with no runtime libc dependency.
export CARGO_HOME=/tmp/cargo
cat >>.cargo/config.toml <<'TOML'

[source.crates-io]
replace-with = "vendored"
[source.vendored]
directory = "vendor"
TOML
cargo build --release --frozen -j 4
install -m755 target/x86_64-unknown-linux-gnu/release/sunabako /out/sunabako-native
/out/sunabako-native --help >/dev/null

mkdir /tmp/build
cd /tmp/build
tar -xzf /inputs/proot.tar.gz --strip-components=1
tar -xzf /inputs/uthash.tar.gz -C lib/uthash --strip-components=1
git apply /tmp/sunabako/patches/proot-pidns.patch
dpkg-deb -x /inputs/talloc.deb /tmp/talloc
export PKG_CONFIG_LIBDIR=/tmp/talloc/usr/lib/x86_64-linux-gnu/pkgconfig
export CPATH=/tmp/talloc/usr/include
make -C src -j4 WITHOUT_PYTHON=1 LDFLAGS="-static -L/tmp/talloc/usr/lib/x86_64-linux-gnu -ltalloc" >&2
strip src/proot
install -m755 src/proot /out/proot
/out/proot --version >/dev/null
"""


def verify(path, expected):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != expected:
        raise SystemExit(f"SHA256 mismatch: {path} (got {digest.hexdigest()}). Check versions and use a clean directory.")


def inputs(root):
    for name, (url, digest) in ARTIFACTS.items():
        yield name, url, digest

    # Read the already verified v0.1.2 lockfile without requiring tomllib on Python 3.10.
    with tarfile.open(root / "src/sunabako.tar.gz") as archive:
        lock = next(item for item in archive if item.name.endswith("/Cargo.lock"))
        content = archive.extractfile(lock).read().decode()
    crates = re.findall(
        r'name = "([\w-]+)"\nversion = "([\w.-]+)"\nsource = "registry\+[^"]+"\nchecksum = "([a-f0-9]{64})"',
        content,
    )
    if not crates or len(crates) != content.count("checksum = "):
        raise SystemExit("Unexpected Sunabako Cargo.lock")
    expected = {f"{name}-{version}.crate" for name, version, _ in crates}
    if any(path.name not in expected for path in (root / "src/crates").glob("*.crate")):
        raise SystemExit("Unexpected crate in src/crates. Use a clean directory.")
    for name, version, digest in crates:
        filename = f"{name}-{version}.crate"
        yield f"src/crates/{filename}", f"https://static.crates.io/crates/{name}/{filename}", digest


def download(root):
    for name, url, digest in inputs(root):
        path = root / name
        if path.exists():
            verify(path, digest)
            continue
        print(f"Downloading {name}", flush=True)
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
            part = Path(tmp) / path.name
            curl = ["curl", "--proto", "=https", "-fSL", "--retry", "4", "--connect-timeout", "30"]
            subprocess.run([*curl, "--output", str(part), url], check=True)
            verify(part, digest)
            part.replace(path)


def checksums(tools):
    return "".join(f"{digest}  {name}\n" for name, digest in {**AGENTS, **tools}.items())


def prepare(root, image, download_only=False):
    manifest = root / "SHA256SUMS"
    if manifest.exists():
        entries = sorted(manifest.read_text().splitlines())
        if entries == sorted(checksums(TOOLS).splitlines()):
            for name, digest in {**AGENTS, **TOOLS}.items():
                verify(root / name, digest)
            print(f"Tools verified: {root}")
            return
        raise SystemExit(
            f"Outdated or unexpected {manifest}. Remove old generated files "
            "(SHA256SUMS, sunabako-native, proot, sunabako.json) to rebuild in place, or use a new directory."
        )

    download(root)
    if download_only:
        print(f"Downloads verified in {root}. Copy the whole directory and rerun without --download-only.")
        return

    with tempfile.TemporaryDirectory(dir=root) as tmp:
        stage = Path(tmp)
        docker = ["docker", "run", "--rm", "--pull", "never", "--network", "none", "--read-only"]
        docker += ["--cap-drop", "ALL", "--user", f"{os.getuid()}:{os.getgid()}", "--tmpfs", "/tmp:exec,size=2g"]
        docker += ["-v", f"{root / 'src'}:/inputs:ro", "-v", f"{stage}:/out", "--entrypoint", "/bin/bash"]
        subprocess.run([*docker, image, "-c", BUILD], check=True)
        policy = json.loads((HERE / "sunabako.json").read_bytes())
        (stage / "sunabako.json").write_bytes(json.dumps(policy).encode())
        generated = ("proot", "sunabako-native", "sunabako.json")
        for name in generated:
            digest = TOOLS[name]
            verify(stage / name, digest)
            if (root / name).exists():
                verify(root / name, digest)
        for name in generated:
            if not (root / name).exists():
                (stage / name).replace(root / name)
        (stage / "SHA256SUMS").write_text(checksums(TOOLS))
        (stage / "SHA256SUMS").replace(manifest)
    print(f"Tools verified: {root}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="Shared TOOLS directory from site.env")
    parser.add_argument("--download-only", action="store_true", help="Stage inputs for an offline cluster")
    template = (HERE / "site.env.example").read_text(encoding="utf-8")
    parser.add_argument("--image", default=next(line[6:] for line in template.splitlines() if line.startswith("IMAGE=")))
    args = parser.parse_args()
    prepare(args.directory.resolve(), args.image, args.download_only)


if __name__ == "__main__":
    main()
