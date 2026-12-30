# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

import os
import subprocess
import sys
from pathlib import Path

import pytest

NUM_GPUS = 0


@pytest.mark.parametrize("regular_package", [True, False])
def test_bridge_can_import_its_extensions_alongside_megatron_lm_das(tmp_path, regular_package):
    # Reproduce the separate PYTHONPATH entries in examples/utils/common_env.sh.
    lm = tmp_path / "lm" / "hcu_megatron"
    bridge = tmp_path / "bridge" / "hcu_megatron_bridge"
    extensions = bridge / "src" / "hcu_megatron" / "bridge"
    lm.mkdir(parents=True)
    extensions.mkdir(parents=True)
    if regular_package:
        (lm / "__init__.py").touch()
    (lm / "megatron_adaptor.py").write_text("raise AssertionError('unexpected training adaptor')\n")
    (extensions / "__init__.py").write_text("source = 'bridge'\n")
    (bridge / "megatron_adaptor.py").write_text(
        "from hcu_megatron.bridge import source\nassert source == 'bridge'\n"
    )

    paths = [Path(__file__).resolve().parents[1], lm.parent, bridge.parent, bridge / "src"]
    subprocess.run(
        [sys.executable, "-S", "-c", "from hcu_slime.adaptor import load_megatron_adaptor; load_megatron_adaptor()"],
        cwd=tmp_path,
        env={**os.environ, "PYTHONPATH": os.pathsep.join(map(str, paths)), "HCU_SLIME_MEGATRON_ADAPTER": "bridge"},
        check=True,
    )
