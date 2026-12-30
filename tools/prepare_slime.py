"""Install or verify the HCU modules in the pinned upstream Slime checkout."""

import argparse
import hashlib
import os
import stat
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SUBMODULE = "3rdparty/slime"
UPSTREAM = ROOT / SUBMODULE
OVERRIDES = ROOT / "hcu_slime" / "overrides"
PACKAGES = ("slime", "slime_plugins")
IFBENCH_REQUIREMENTS = Path("examples/eval_multi_task/requirements_ifbench.txt")


def override_files():
    files = {
        path.relative_to(OVERRIDES): path.read_bytes()
        for path in sorted(OVERRIDES.rglob("*.py"))
        if "__pycache__" not in path.parts
    }
    if not files or any(path.parts[0] not in PACKAGES for path in files):
        raise RuntimeError(f"Invalid or missing Slime overrides in {OVERRIDES}")
    return files


def git(directory, *args):
    result = subprocess.run(["git", "-C", str(directory), *args], capture_output=True)
    if result.returncode:
        raise RuntimeError(result.stderr.decode(errors="replace").strip())
    return result.stdout


def check_checkout(files):
    if not (UPSTREAM / ".git").exists():
        raise RuntimeError(f"Initialize the Slime submodule with git submodule update --init {SUBMODULE}")
    entry = git(ROOT, "ls-tree", "HEAD", "--", SUBMODULE).split()
    commit = git(UPSTREAM, "rev-parse", "HEAD").strip()
    if len(entry) != 4 or entry[0] != b"160000" or entry[2] != commit:
        raise RuntimeError(f"{UPSTREAM} is at {commit.decode()}; use the Slime commit pinned by Slime-DAS")

    if git(UPSTREAM, "diff", "--cached", "--name-only", "HEAD", "--", *PACKAGES):
        raise RuntimeError("The Slime submodule contains staged source changes")

    for args in (
        ("diff", "--no-ext-diff", "--name-only", "-z", "HEAD", "--", *PACKAGES),
        ("ls-files", "--others", "--exclude-standard", "-z", "--", *PACKAGES),
    ):
        paths = git(UPSTREAM, *args).decode().split("\0")
        unexpected = sorted(path for path in paths if path and Path(path) not in files)
        if unexpected:
            raise RuntimeError("Unexpected source changes in the Slime submodule: " + ", ".join(unexpected))
    return commit


def normalized(contents):
    return contents.replace(b"\r\n", b"\n")


def replace_file(destination, contents):
    mode = stat.S_IMODE(destination.stat().st_mode)
    temp = tempfile.NamedTemporaryFile(dir=UPSTREAM, delete=False)
    temp_path = Path(temp.name)
    try:
        with temp:
            temp.write(contents)
        temp_path.chmod(mode)
        os.replace(temp_path, destination)
    finally:
        temp_path.unlink(missing_ok=True)


def prepare(action):
    files = override_files()
    commit = check_checkout(files)
    digest = hashlib.sha256(commit)
    changes = {}
    for path, replacement in files.items():
        destination = UPSTREAM / path
        if not destination.is_file() or destination.is_symlink():
            raise RuntimeError(f"Missing or invalid upstream module: {destination}")
        current = destination.read_bytes()
        contents = normalized(current)
        replacement = normalized(replacement)
        digest.update(path.as_posix().encode() + b"\0" + hashlib.sha256(replacement).digest())
        if action == "check":
            if contents != replacement:
                raise RuntimeError(
                    f"HCU module is missing or out of date: {destination}. "
                    "Run python3 tools/prepare_slime.py apply before starting Ray."
                )
            continue
        upstream = git(UPSTREAM, "cat-file", "--filters", f"{commit.decode()}:{path.as_posix()}")
        if contents not in (normalized(upstream), replacement):
            raise RuntimeError(f"Refusing to overwrite local changes: {destination}")
        if action == "apply" and contents != replacement:
            changes[destination] = replacement.replace(b"\n", b"\r\n") if b"\r\n" in upstream else replacement
        if action == "restore" and current != upstream:
            changes[destination] = upstream

    # Validate all files before replacing any, and make each replacement atomic.
    for destination, contents in changes.items():
        replace_file(destination, contents)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("apply", "check", "restore"))
    args = parser.parse_args()
    try:
        digest = prepare(args.action)
    except (OSError, RuntimeError) as error:
        parser.exit(1, f"Slime preparation failed: {error}\n")
    if args.action != "restore":
        print(digest)


if __name__ == "__main__":
    main()
