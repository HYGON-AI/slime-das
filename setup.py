# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
# Modified by Hygon Information Technology Co., Ltd., 2026.

from pathlib import Path
from runpy import run_path

from setuptools import find_namespace_packages, find_packages, setup
from setuptools.command.build_py import build_py


def _fetch_requirements(path):
    with open(path) as fd:
        return [r.strip() for r in fd.readlines() if r.strip() and not r.startswith("#")]


root = Path(__file__).resolve().parent
source = run_path(str(root / "tools/prepare_slime.py"))
upstream = source["UPSTREAM"]
upstream_dir = source["SUBMODULE"]
overrides = source["override_files"]()
if (upstream / ".git").exists() or not (root / "PKG-INFO").is_file():
    source["prepare"]("validate")
upstream_packages = find_namespace_packages(
    where=upstream_dir,
    include=["slime", "slime.*", "slime_plugins", "slime_plugins.*"],
    exclude=["*.__pycache__*"],
)


class BuildHcuSlime(build_py):
    def run(self):
        super().run()
        if self.dry_run:
            return
        build_dir = Path(self.build_lib)
        for path, contents in overrides.items():
            destination = build_dir / path
            if not (upstream / path).is_file() or not destination.is_file():
                raise RuntimeError(f"Slime override has no packaged upstream module: {path}")
            destination.write_bytes(contents)
        requirements = upstream / source["IFBENCH_REQUIREMENTS"]
        (build_dir / "slime" / "rollout" / "rm_hub" / requirements.name).write_bytes(requirements.read_bytes())

    def get_outputs(self, include_bytecode=1):
        data = Path(self.build_lib) / "slime/rollout/rm_hub" / source["IFBENCH_REQUIREMENTS"].name
        return [*super().get_outputs(include_bytecode), str(data)]


setup(
    cmdclass={"build_py": BuildHcuSlime},
    author="HYGON Information Technology Co., Ltd.",
    name="slime-das",
    version="0.4.0",
    packages=upstream_packages + find_packages(include=["hcu_slime", "hcu_slime.*"]),
    package_dir={name: f"{upstream_dir}/{name}" for name in source["PACKAGES"]},
    package_data={"slime": ["**/*.cu", "**/*.cuh"]},
    install_requires=_fetch_requirements("requirements.txt"),
    extras_require={},
    python_requires=">=3.10",
    classifiers=[
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Programming Language :: Python :: 3.12",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: System :: Distributed Computing",
    ],
)
