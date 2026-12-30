# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Exercise the two SGLang startup paths without importing Ray or torch."""

import os
import runpy
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from hcu_slime.sglang_plugin import configure_engine_env, run_server

NUM_GPUS = 0
ROOT = Path(__file__).resolve().parents[1]


def test_adapter_host_is_engine_only(monkeypatch):
    forwarded = runpy.run_path(str(ROOT / "examples/coding_agent_rl/utils/job.py"))["HCU_ENV"]
    assert {"SGLANG_PLUGINS", "SGLANG_SKIP_SGL_KERNEL_VERSION_CHECK", "SGLANG_KV_LAYOUT_HCU_FA"} <= set(forwarded)
    assert "HCU_ADAPTER_HOST" not in forwarded
    monkeypatch.delenv("HCU_ADAPTER_HOST", raising=False)
    monkeypatch.setenv("SGLANG_PLUGINS", "other, hcu")
    engine = {}
    configure_engine_env(engine)
    assert engine == {"SGLANG_PLUGINS": "other, hcu", "HCU_ADAPTER_HOST": "sglang"}
    assert "HCU_ADAPTER_HOST" not in os.environ


def test_engine_override_wins_over_job(monkeypatch):
    monkeypatch.setenv("SGLANG_PLUGINS", "hcu")
    engine = {"SGLANG_PLUGINS": "none"}
    configure_engine_env(engine)
    assert engine == {"SGLANG_PLUGINS": "none"}


def test_hcu_plugins_load_before_server_args_resolution(monkeypatch):
    monkeypatch.setenv("SGLANG_PLUGINS", "hcu")
    monkeypatch.setenv("_HCU_ADAPTER_ACTIVE_HOST", "sglang")
    calls = []
    args = object()
    monkeypatch.setitem(sys.modules, "sglang.srt.plugins", SimpleNamespace(load_plugins=lambda: calls.append("load")))
    monkeypatch.setitem(sys.modules, "sglang.launch_server", SimpleNamespace(run_server=calls.append))
    run_server(args)
    assert calls == ["load", args]


def test_hcu_adapter_must_have_run_at_startup(monkeypatch):
    monkeypatch.setenv("SGLANG_PLUGINS", "hcu")
    monkeypatch.delenv("_HCU_ADAPTER_ACTIVE_HOST", raising=False)
    with pytest.raises(RuntimeError, match="HCU_ADAPTER_HOST=sglang"):
        run_server(object())


def test_fork_keeps_legacy_http_entrypoint(monkeypatch):
    monkeypatch.delenv("SGLANG_PLUGINS", raising=False)
    engine = {}
    configure_engine_env(engine)
    assert engine == {}
    calls = []
    args = object()
    monkeypatch.setitem(sys.modules, "sglang.srt.entrypoints.http_server", SimpleNamespace(launch_server=calls.append))
    run_server(args)
    assert calls == [args]
