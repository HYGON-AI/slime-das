# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Check tracked text without echoing a sensitive line into CI logs."""

import ipaddress
import os
import re
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
IPV4 = re.compile(r"(?<![\w.])(?:[0-9]{1,3}\.){3}[0-9]{1,3}(?!\w|\.\w)", re.ASCII)
# Loopback, wildcard binds and documentation networks used by examples/tests.
EXAMPLES = ("127.", "192.0.2.", "198.51.100.", "203.0.113.")
MARKERS = re.compile(
    r"#\s*nhb|jenkins[/]model_test_env"
    r"|/(?:public[0-9]*/home|[\w-]+admin)/"
    r"|/home/(?!(?:Download|profile|agent)\b)[\w.-]+/"
    r"|[\w.-]+/slime-(?:hcu|coding-rl)[:@]"
)


def forbidden(line: str) -> bool:
    if MARKERS.search(line):
        return True
    # Include escaped dots in shell and CI regexes.
    for address in IPV4.findall(line.replace(r"\.", ".")):
        if address == "0.0.0.0" or address.startswith(EXAMPLES):
            continue
        try:
            ipaddress.IPv4Address(address)
        except ipaddress.AddressValueError:
            continue
        return True
    return False


def main() -> int:
    failed = False
    tracked = subprocess.check_output(["git", "ls-files", "-z"], cwd=ROOT)
    for name in os.fsdecode(tracked).split("\0"):
        path = ROOT / name
        if path.is_symlink() or not path.is_file():
            continue
        data = path.read_bytes()
        if b"\0" in data:
            continue
        for number, line in enumerate(data.decode("utf-8", errors="replace").splitlines(), 1):
            # Upstream patch context includes a synthetic bootstrap host.
            if name == "docker/coding-rl/sglang-top-p.patch" and re.fullmatch(
                r' FAKE_BOOTSTRAP_HOST = "2[.]2[.]2[.]2"', line
            ):
                continue
            if forbidden(line):
                print(f"{name}:{number}")
                failed = True
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
