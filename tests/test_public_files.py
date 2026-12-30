# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Keep CI findings useful without printing the matching values."""

import subprocess
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

from tools import check_public_files as check


class PublicFilesTest(unittest.TestCase):
    def test_public_examples_and_versions(self):
        for text in ("127.0.0.1:1234", "0.0.0.0", "192.0.2.1", "partial_json_parser==0.2.1.1.post7"):
            self.assertFalse(check.forbidden(text))

    def test_tracked_files_only_and_no_matched_text(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            subprocess.run(["git", "init", "-q"], cwd=root, check=True)
            ip = ".".join(["10", "22", "33", "44"])
            files = {
                "Dockerfile": f"ARG DTK_IMAGE={ip}:5000/example/dtk",
                "scripts/build.sh": f"base=http://{ip}",
                ".github/workflows/check.yml": ip.replace(".", r"\."),
                "examples/site.env.example": "IMAGE=personal/" + "slime-hcu:test",
                "docs/build.md": "目录 /public2/" + "home/developer/",
            }
            for name, value in files.items():
                path = root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(f"# comment\n{value}\n", encoding="utf-8")
            subprocess.run(["git", "add", "."], cwd=root, check=True)
            (root / "docker-build.env").write_text(ip)
            output = StringIO()
            with patch.object(check, "ROOT", root), redirect_stdout(output):
                self.assertEqual(check.main(), 1)
            self.assertEqual(sorted(output.getvalue().splitlines()), sorted(f"{name}:2" for name in files))
